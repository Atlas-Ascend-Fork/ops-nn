# aclnnLstmBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:41:05.594Z pushedAt=2026-11-25T07:56:35.673Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Computes the gradients of the input, initial state hx, and parameter params corresponding to the [LSTM forward](../../dynamic_rnn/docs/aclnnLSTM.md). This API does not return a new forward output.
- dy, dh, and dc are the upstream gradients of the forward output sequence output, the final hidden state hy of each layer, and the final cell state cy of each layer, respectively. They are provided by the caller.
- For a fixed upstream gradient, this is equivalent to differentiating the scalar
  $S=\langle output,dy\rangle+\langle hy,dh\rangle+\langle cy,dc\rangle$
  and returning $(\partial S/\partial input,\partial S/\partial h_0,\partial S/\partial c_0,\partial S/\partial params)$. Here the inner product denotes the sum of products of corresponding elements.
- The seven save lists come from the same train=True forward. The correspondence is as follows. The tensors in the lists always use the time-first [time_step, batch_size, hidden_size] layout, which does not change with batchFirst.

| Forward output list | Input list of this API | Content |
| --- | --- | --- |
| iOut | i | Input gate activation value |
| jOut | g | Candidate cell state activation value |
| fOut | f | Forget gate activation value |
| oOut | o | Output gate activation value |
| hOut | h | Hidden state of each time step |
| cOut | c | Cell state of each time step |
| tanhCOut | tanhc | tanh(cell) of each time step |

Multi-layer backward propagates from the last layer to the first layer. Each layer simultaneously receives its final dh/dc. The single-layer recurrence formula is given below. For the internal operator description, see [SingleLayerLstmGrad](../README_en.md#function).

<details>
<summary>Single-layer LSTM backward propagation formula</summary>

The scalar $L$ below denotes the $S$ above. Concatenate the input weight and recurrent weight of the same gate by column as $\mathbf{W}_*$, and add the two biases as $\mathbf{b}_*$.

**Forward propagation formula**

| Component | Formula |
|------|------|
| Input concatenation | $\mathbf{z}_t = \begin{bmatrix} \mathbf{x}_t \\ \mathbf{h}_{t-1} \end{bmatrix}$ |
| Forget gate | $\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{z}_t + \mathbf{b}_f)$ |
| Input gate | $\mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{z}_t + \mathbf{b}_i)$ |
| Candidate state | $\mathbf{g}_t = \tanh(\mathbf{W}_g \mathbf{z}_t + \mathbf{b}_g)$ |
| Output gate | $\mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{z}_t + \mathbf{b}_o)$ |
| Cell state | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$ |
| Hidden state | $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$ |

Where:

- $\sigma$ is the sigmoid function
- $\odot$ denotes element-wise multiplication (Hadamard product)
- $W_*$ is a learnable weight matrix
- $b_*$ is a learnable bias term

**Backward propagation variable definition**

- Total loss: scalar $L$. The caller provides the upstream gradients `dy`, `dh`, and `dc` of the output sequence, the final hidden state, and the final cell state, respectively.
- Hidden state gradient: $\delta\mathbf{h}_t = \frac{\partial L}{\partial \mathbf{h}_t}$
- Cell state gradient: $\delta\mathbf{c}_t = \frac{\partial L}{\partial \mathbf{c}_t}$

**Backward propagation algorithm (time step $t \rightarrow t-1$)**

**Initialization**

$$
\delta\mathbf{h}_{\text{next}} = \mathrm{dh}, \quad \delta\mathbf{c}_{\text{next}} = \mathrm{dc}
$$

The following uses a single batch sample of a single-layer unidirectional LSTM as an example. Vectors are column vectors, and time steps are numbered from 0. `h_0/c_0` in `hx` provides the state before step 0. `I` is the input feature count, and `H` is the hidden state feature count. In the formula, `dh/dc` omits the first dimension of shape 1. The weight and bias gradients accumulate from zero and are summed over all batch samples.

In the order of $t = T - 1, T - 2, \ldots, 0$, execute the following steps for each time step:

1. **Current hidden state gradient**

   $$
   \delta\mathbf{h}_t = \mathrm{dy}_t + \delta\mathbf{h}_{\text{next}}
   $$

2. **Current cell state gradient**

   $$
   \delta\mathbf{c}_t = \delta\mathbf{h}_t \odot \mathbf{o}_t \odot (1 - \tanh^2(\mathbf{c}_t)) + \delta\mathbf{c}_{\text{next}}
   $$

3. **Gate gradient computation**

   $$
   \delta\mathbf{o}_t = \delta\mathbf{h}_t \odot \tanh(\mathbf{c}_t) \odot \mathbf{o}_t \odot (1 - \mathbf{o}_t)
   $$

   $$
   \delta\mathbf{g}_t = \delta\mathbf{c}_t \odot \mathbf{i}_t \odot (1 - \mathbf{g}_t^2)
   $$

   $$
   \delta\mathbf{i}_t = \delta\mathbf{c}_t \odot \mathbf{g}_t \odot \mathbf{i}_t \odot (1 - \mathbf{i}_t)
   $$

   $$
   \delta\mathbf{f}_t = \delta\mathbf{c}_t \odot \mathbf{c}_{t-1} \odot \mathbf{f}_t \odot (1 - \mathbf{f}_t)
   $$

4. **Parameter gradient accumulation**

   $$
   \frac{\partial L}{\partial \mathbf{W}_f} \mathrel{+}= \delta\mathbf{f}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_f} \mathrel{+}= \delta\mathbf{f}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_i} \mathrel{+}= \delta\mathbf{i}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_i} \mathrel{+}= \delta\mathbf{i}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_g} \mathrel{+}= \delta\mathbf{g}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_g} \mathrel{+}= \delta\mathbf{g}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_o} \mathrel{+}= \delta\mathbf{o}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_o} \mathrel{+}= \delta\mathbf{o}_t
   $$

5. **Propagate to the previous time step**

   $$
   \delta\mathbf{z}_t = \mathbf{W}_f^\top \delta\mathbf{f}_t + \mathbf{W}_i^\top \delta\mathbf{i}_t + \mathbf{W}_g^\top \delta\mathbf{g}_t + \mathbf{W}_o^\top \delta\mathbf{o}_t
   $$

   $$
   \delta\mathbf{x}_t = \delta\mathbf{z}_t[0:I], \quad
   \delta\mathbf{h}_{\text{prev}} = \delta\mathbf{z}_t[I:I+H]
   $$

   $$
   \delta\mathbf{c}_{\text{prev}} = \delta\mathbf{c}_t \odot \mathbf{f}_t
   $$

6. **Update propagation variables**

   $$
   \delta\mathbf{h}_{\text{next}} \leftarrow \delta\mathbf{h}_{\text{prev}}
   $$

   $$
   \delta\mathbf{c}_{\text{next}} \leftarrow \delta\mathbf{c}_{\text{prev}}
   $$

**Gradient Computation Principle**

**Cell State Gradient Derivation**

For $0 \le t < T-1$, the cell state gradient of the next time step is expanded as:

$$
\delta\mathbf{c}_t = \delta\mathbf{h}_t \odot \mathbf{o}_t \odot (1 - \tanh^2(\mathbf{c}_t)) + \delta\mathbf{c}_{t+1} \odot \mathbf{f}_{t+1}
$$

where, when the remaining computation graph inputs are fixed, the two directly connected local Jacobians are:

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{c}_t} = \operatorname{diag}\bigl(\mathbf{o}_t \odot (1 - \tanh^2(\mathbf{c}_t))\bigr)
$$

$$
\frac{\partial \mathbf{c}_{t+1}}{\partial \mathbf{c}_t} = \operatorname{diag}(\mathbf{f}_{t+1})
$$

**Forget Gate Gradient Derivation**

$$
\delta\mathbf{f}_t = \frac{\partial L}{\partial \mathbf{a}_f^t} = \delta\mathbf{c}_t \odot \mathbf{c}_{t-1} \odot \mathbf{f}_t \odot (1 - \mathbf{f}_t)
$$

**Parameter Gradient Derivation**

$$
\frac{\partial L}{\partial \mathbf{W}_f} = \sum_{t=0}^{T-1} \delta\mathbf{f}_t \mathbf{z}_t^\top
$$

**LSTM Gradient Flow Characteristics**
**Gradient of the Directly Connected Cell State (Fixed Gate Values, Excluding Other Paths Through Hidden State Feedback)**

$$
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_s} = \prod_{k=s+1}^{t} \operatorname{diag}(\mathbf{f}_k), \quad 0 \le s < t < T
$$

The gate gradients $\delta\mathbf{i}_t$, $\delta\mathbf{f}_t$, $\delta\mathbf{g}_t$, and $\delta\mathbf{o}_t$ all indicate the gradient of the input of the corresponding activation function. After the recurrence ends, $\delta\mathbf{h}_{\text{next}}$ and $\delta\mathbf{c}_{\text{next}}$ correspond to the initial state gradients respectively. The fused weight gradient is split back into two parameter gradients by the input and recurrent parts. The gradients of the two original biases are both equal to the fused bias gradient.

</details>

<details>
<summary>Multi-layer LSTM Backward Propagation</summary>

In a multi-layer LSTM network, the input sequence of layer $l$ is the hidden state sequence of layer $l-1$. The following describes the inter-layer gradient transfer. The gating and time recurrence within a single layer are described above. Assume:

- $\mathbf{h}^{(l)}$: the hidden state sequence of layer $l$, $l = 1, 2, \dots, N$, where $N$ is the total number of layers. $\mathbf{h}^{(0)}$ indicates the original input sequence.
- $L$: the loss function.
- $\frac{\partial L}{\partial \mathbf{h}^{(l)}}$: the gradient of the loss function with respect to the hidden state sequence of layer $l$.

**Core propagation formula**

The gradient propagates from the top layer $l = N$ to the bottom layer $l = 1$. Only the path through the hidden state sequence is considered. After the sequence is flattened into a column vector, its gradient contribution is given by the chain rule:

$$
\left.\frac{\partial L}{\partial \mathbf{h}^{(l-1)}}\right|_{\mathbf{h}^{(l)}} =
\left(\frac{\partial \mathbf{h}^{(l)}}{\partial \mathbf{h}^{(l-1)}}\right)^\top
\frac{\partial L}{\partial \mathbf{h}^{(l)}}
$$

Where:

- $\frac{\partial L}{\partial \mathbf{h}^{(l)}}$: the output sequence gradient of the current layer. For the top layer, it is provided by the caller's dy. For the remaining layers, it is obtained from the backward propagation of the upper layer.
- $\frac{\partial \mathbf{h}^{(l)}}{\partial \mathbf{h}^{(l-1)}}$: the Jacobian matrix of the hidden state sequence of layer $l$ with respect to the hidden state sequence of layer $l-1$.
- The transposed Jacobian is multiplied by the column gradient to obtain the gradient contribution passed to the lower layer along this path.

Each layer also receives the final hidden state gradient dh and the final cell state gradient dc of that layer provided by the caller, and accumulates their contributions according to the single-layer recurrence formula. The input gradient dx obtained from the backward computation of layer $l$ serves as the output sequence upstream gradient dy of the backward computation of layer $l-1$. The dx of layer 1 is returned as the common dxOut. The initial state gradients and parameter gradients of each layer are aggregated in the order specified by the API.

</details>

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnLstmBackwardGetWorkspaceSize" API must be called first to obtain the workspace size required for the computation and the executor that includes the operator computation flow. Then the "aclnnLstmBackward" API is called to execute the computation.

```cpp
aclnnStatus aclnnLstmBackwardGetWorkspaceSize(
  const aclTensor     *input,
  const aclTensorList *hx,
  const aclTensorList *params,
  const aclTensor     *dy,
  const aclTensor     *dh,
  const aclTensor     *dc,
  const aclTensorList *i,
  const aclTensorList *g,
  const aclTensorList *f,
  const aclTensorList *o,
  const aclTensorList *h,
  const aclTensorList *c,
  const aclTensorList *tanhc,
  const aclTensor     *batchSizesOptional,
  bool                hasBias,
  int64_t             numLayers,
  double              dropout,
  bool                train,
  bool                bidirectional,
  bool                batchFirst,
  const aclBoolArray  *outputMask,
  aclTensor           *dxOut,
  aclTensor           *dhPrevOut,
  aclTensor           *dcPrevOut,
  aclTensorList       *dparamsOut,
  uint64_t            *workspaceSize,
  aclOpExecutor       **executor)
```

```cpp
aclnnStatus aclnnLstmBackward(
  void            *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream     stream)
```

## aclnnLstmBackwardGetWorkspaceSize

- **Parameters:**

  D is the number of directions, num_layers corresponds to numLayers, and cur_input_size is input_size for the first layer and D * hidden_size for subsequent layers.

  <table style="table-layout: fixed; width: 1565px"><colgroup>
  <col style="width: 149px">
  <col style="width: 121px">
  <col style="width: 280px">
  <col style="width: 340px">
  <col style="width: 140px">
  <col style="width: 120px">
  <col style="width: 270px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>Input</td>
      <td>Fixed-length input sequence of the LSTM, corresponding to x in the formula.</td>
      <td>batch_size indicates the number of sequence groups. time_step indicates the time dimension. input_size indicates the number of input features.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL (non-packed); ND (packed)</td>
      <td><ul>
      <li>If a valid batchSizesOptional is passed in, the shape is [time_step * batch_size, input_size].</li>
      <li>If a null pointer batchSizesOptional is passed in, the shape is [time_step, batch_size, input_size] or [batch_size, time_step, input_size].</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>hx</td>
      <td>Input</td>
      <td>Initial hidden and cell states of each LSTM layer, corresponding to h(t-1) and c(t-1) at time 0.</td>
      <td><ul><li>The list length is 2, including h_0 and c_0.</li><li>For multi-layer bidirectional, data along dimension 0 of each tensor are arranged in the order of bidirectional first and then layer by layer.</li><li>The data type is consistent with input.</li><li>hx and its two members are required inputs. When hx is omitted in the forward pass, the corresponding zero initial state must be provided in the backward pass.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>The shape of each tensor in the list is [D * num_layers, batch_size, hidden_size].</td>
      <td>√</td>
    </tr>
    <tr>
      <td>params</td>
      <td>Input</td>
      <td>Weight and bias tensor list of each LSTM layer, corresponding to w and b in the formula.</td>
      <td><ul><li>When bidirectional is True, D = 2. Otherwise, D = 1. The list length is D * numLayers * (hasBias ? 4 : 2).</li><li>When both bidirectional and hasBias are True, the arrangement is [weight_ih_0, weight_hh_0, bias_ih_0, bias_hh_0, weight_ih_reverse_0, weight_hh_reverse_0, bias_ih_reverse_0, bias_hh_reverse_0].</li>
      <li>When hasBias is False, there is no bias term. When bidirectional is False, there is no reverse term.</li><li>For multi-layer, the arrangement is layer by layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td><ul><li>weight_ih: [4*hidden_size, cur_input_size]</li><li>weight_hh: [4*hidden_size, hidden_size]</li><li>bias_ih: [4*hidden_size]</li><li>bias_hh: [4*hidden_size]</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>dy</td>
      <td>Optional Input</td>
      <td>Upstream gradient of the forward output sequence output, including the contribution of each time step of the last layer.</td>
      <td><ul><li>When bidirectional, data along the last dimension are arranged in the forward and backward order.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL (non-packed); ND (packed)</td>
      <td><ul>
      <li>If a valid batchSizesOptional is passed in, the shape is [time_step * batch_size, hidden_size * D].</li>
      <li>If a null pointer batchSizesOptional is passed in, the shape is [time_step, batch_size, hidden_size * D] or [batch_size, time_step, hidden_size * D].</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>dh</td>
      <td>Optional Input</td>
      <td>Upstream gradient of the forward hy, applied to the hidden state at the end of each direction traversal of each layer.</td>
      <td><ul><li>For multi-layer bidirectional, data along dimension 0 are arranged in the order of bidirectional first and then layer by layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[numLayers * D, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dc</td>
      <td>Optional Input</td>
      <td>Upstream gradient of the forward cy, applied to the cell state at the end of each direction traversal of each layer.</td>
      <td><ul><li>For multi-layer bidirectional, data along dimension 0 are arranged in the order of bidirectional first and then layer by layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[numLayers * D, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
    <td>i</td>
      <td>Input</td>
      <td>Activation value of the input gate output by each layer in the LSTM forward pass. Corresponds to i in the formula.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>g</td>
      <td>Input</td>
      <td>Activation value of the candidate cell state output by each layer in the LSTM forward pass. Corresponds to g in the formula.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>f</td>
      <td>Input</td>
      <td>Activation value of the forget gate of each layer in the LSTM forward pass. Corresponds to f in the formula.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>o</td>
      <td>Input</td>
      <td>Activation value of the output gate of each layer in the LSTM forward pass. Corresponds to o in the formula.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>h</td>
      <td>Input</td>
      <td>Hidden state of each layer in the LSTM forward pass. Corresponds to h in the formula.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>c</td>
      <td>Input</td>
      <td>Cell state of each time step of each layer in the LSTM forward pass.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>tanhc</td>
      <td>Input</td>
      <td>Output of the cell state of each time step of each layer in the LSTM forward pass after the tanh activation function.</td>
      <td><ul><li>The list length is D * num_layers.</li><li>For multi-layer bidirectional, tensors are arranged in the order of bidirectional first and then multi-layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[time_step, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>batchSizesOptional</td>
      <td>Optional Input</td>
      <td>Valid batch count of the variable-length LSTM input sequence at each time step.</td>
      <td>See Constraints for the supported range of each product.</td>
      <td>INT64</td>
      <td>ND</td>
      <td>[time_step]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hasBias</td>
      <td>Input</td>
      <td>Indicates whether a bias b exists.</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numLayers</td>
      <td>Input</td>
      <td>Indicates the number of LSTM layers.</td>
      <td>The value is greater than 0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropout</td>
      <td>Input</td>
      <td>Indicates the probability of the random mask.</td>
      <td>For the 950 series, it must be 0.0 when train=True and numLayers&gt;1. Dropout backward is not supported. In other cases, this parameter does not participate in the computation.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>train</td>
      <td>Input</td>
      <td>Indicates whether it is a training use case.</td>
      <td>The saved state must come from the corresponding forward call.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bidirectional</td>
      <td>Input</td>
      <td>Indicates whether it is bidirectional.</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>batchFirst</td>
      <td>Input</td>
      <td>Indicates whether the batch dimension of input, dy, and dxOut is on the first axis.</td>
      <td>The dimension order of hx, dh, dc, the initial state gradient, and the seven types of caches is fixed. See the shape description of each parameter.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputMask</td>
      <td>Input</td>
      <td>The reserved mask parameter for the four groups of gradients.</td>
      <td>A null pointer can be passed. When non-null, the length must be 4, corresponding to dxOut, dhPrevOut, dcPrevOut, and dparamsOut in order. Currently, the computation is not clipped by element values. The four groups of gradients are always computed, and all four groups of outputs must be provided.</td>
      <td>ACL_BOOL_ARRAY</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dxOut</td>
      <td>Output</td>
      <td>Gradient on the input, corresponding to δx in the formula.</td>
      <td><ul><li>The shape is consistent with input.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL (non-packed); ND (packed)</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dhPrevOut</td>
      <td>Output</td>
      <td>Gradient of the initial hidden of each LSTM layer, corresponding to δh_prev when t=0.</td>
      <td><ul><li>For multi-layer bidirectional, data along the 0th dimension are arranged in the order of bidirectional first and then layer by layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[D * num_layers, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dcPrevOut</td>
      <td>Output</td>
      <td>Gradient of the initial cell of each LSTM layer, corresponding to δc_prev when t=0.</td>
      <td><ul><li>For multi-layer bidirectional, data along the 0th dimension are arranged in the order of bidirectional first and then layer by layer.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCL</td>
      <td>[D * num_layers, batch_size, hidden_size]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dparamsOut</td>
      <td>Output</td>
      <td>Tensor list of the gradients of the weight and bias, corresponding to δw and δb in the formula.</td>
      <td><ul><li>The list length is D * numLayers * (hasBias ? 4 : 2).</li><li>The arrangement is consistent with the input params.</li><li>The data type is consistent with input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td><ul><li>dweight_ih: [4*hidden_size, cur_input_size]</li><li>dweight_hh: [4*hidden_size, hidden_size]</li><li>dbias_ih and dbias_hh are [4*hidden_size] respectively; when hasBias=False, there is no bias gradient term.</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the operator executor, which includes the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:
  <table style="table-layout: fixed; width: 1166px"><colgroup>
  <col style="width: 267px">
  <col style="width: 124px">
  <col style="width: 775px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The required input, hx, params, seven types of saved lists, or gradient output is a null pointer. For the optionality of dy, dh, dc, and batchSizesOptional, see the parameter table.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>If the passed-in parameter is aclTensor or aclTensorList, the data type is not in the supported range.</td>
    </tr>
    <tr>
      <td>If the passed-in parameter type is aclTensor or aclTensorList, the data types are different.</td>
    </tr>
    <tr>
      <td>If the passed-in parameter type is aclTensor or aclTensorList, the shape does not meet the corresponding shape requirement.</td>
    </tr>
    <tr>
      <td>The length of hx, params, dparamsOut, or any of the seven saved-state lists does not meet the requirement in the parameter table, or a non-null outputMask does not have length 4.</td>
    </tr>
    <tr>
      <td>numLayers does not meet >0.</td>
    </tr>
    <tr>
      <td>On the 950 series, when train=True and numLayers&gt;1, dropout is non-zero, or time_step is non-positive.</td>
    </tr>
  </tbody>
  </table>

## aclnnLstmBackward

- **Parameters:**
  <table style="table-layout: fixed; width: 1166px"><colgroup>
  <col style="width: 173px">
  <col style="width: 133px">
  <col style="width: 860px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Address of the workspace memory allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace allocated on the Device side, obtained by the first-phase API aclnnLstmBackwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream on which the task is executed.</td>
    </tr>
  </tbody>
  </table>
- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnLstmBackward defaults to a deterministic implementation.

- Non-packed input means batchSizesOptional=nullptr, and input is a full three-dimensional tensor [time_step, batch_size, input_size] or [batch_size, time_step, input_size], determined by batchFirst. Each sequence computes the full time_step steps. Zero padding is not automatically recognized as invalid time steps. Non-contiguous tensors are supported.
- FLOAT32, FLOAT16, and BFLOAT16 correspond to ACL_FLOAT, ACL_FLOAT16, and ACL_BF16, respectively. BFLOAT16 applies only to the 950 series non-packed input path. The floating-point input, saved state, and output of the same call must use the same dtype as input. batchSizesOptional uses INT64.
- NCL and ND in the parameter table indicate the format markers of the aclTensor descriptor, corresponding to ACL_FORMAT_NCL and ACL_FORMAT_ND, respectively. The logical shape is interpreted according to the parameter table and batchFirst.
  When batchSizesOptional=nullptr, input, dy, and dxOut use NCL. When batchSizesOptional is non-null, input, dy, dxOut, and batchSizesOptional use ND.
  In both paths, hx, dh/dc, the seven types of saved states, and dhPrevOut/dcPrevOut use NCL, and params/dparamsOut use ND.

- dy, dh, and dc are provided by the caller respectively. In the non-packed path, passing nullptr indicates that the corresponding upstream gradient is zero.
- The propagation of NaN/Inf depends on the input and the specific arithmetic operations. The output may contain NaN/Inf.

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - When batchSizesOptional=nullptr, non-packed input is used. Multi-layer, bidirectional, optional bias, and two batchFirst layouts are supported.
  - time_step must be greater than 0. input_size, hidden_size, and batch_size may be 0. When input_size=0, the recurrent state, bias, and recurrent weight gradients are still computed.
  - When hidden_size=0, the state and parameter gradients are empty, and a non-null dxOut is written with zeros. When batch_size=0, the input gradient, state gradients, dhPrevOut, and dcPrevOut are empty, but non-null parameter gradients are written with zeros.
  - The seven types of saved states must come from the corresponding forward call, and the dtype is consistent with input. The gradient output uses the same dtype.
  - FLOAT32, FLOAT16, and BFLOAT16 are supported. When batchSizesOptional is non-null, packed input is used, and currently only FLOAT32 is available. The combination of FLOAT16 or BFLOAT16 with packed is not supported.
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: the existing non-packed/variable-length path supports only FLOAT32 and FLOAT16, and does not support BFLOAT16.
<!-- end id8 -->

## Examples

The following example first calls aclnnLSTM to generate the saved state, then calls aclnnLstmBackward to compute the gradient. During compilation, link the operator library that provides both APIs. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <cstdio>
#include <cmath>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_lstm.h"
#include "aclnnop/aclnn_lstm_backward.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

std::vector<float> CreateRampData(int64_t size, float start, float step) {
  std::vector<float> data(size);
  for (int64_t i = 0; i < size; i++) {
    data[i] = start + step * static_cast<float>(i);
  }
  return data;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate: AscendCL initialization.
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor, aclFormat format=aclFormat::ACL_FORMAT_ND) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to the device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of contiguous tensors.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the AscendCL external API list.
  // Fill in deviceId according to your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct input and output. Custom construction is needed according to the API.
  // Define variables.
  int64_t t = 1;
  int64_t n = 1;
  int64_t inputSize = 8;
  int64_t hiddenSize = 8;

  // Define shapes.
  std::vector<int64_t> xShape = {t, n, inputSize};
  std::vector<int64_t> wiShape = {hiddenSize * 4, inputSize};
  std::vector<int64_t> whShape = {hiddenSize * 4, hiddenSize};
  std::vector<int64_t> bShape = {hiddenSize * 4};
  std::vector<int64_t> yShape = {t, n, hiddenSize};
  std::vector<int64_t> initHShape = {1, n, hiddenSize};
  std::vector<int64_t> initCShape = initHShape;  // Same as initHShape.
  std::vector<int64_t> hShape = yShape;
  std::vector<int64_t> cShape = hShape;
  std::vector<int64_t> dyShape = yShape;
  std::vector<int64_t> dhShape = {1, n, hiddenSize};
  std::vector<int64_t> dcShape = dhShape;
  std::vector<int64_t> iShape = hShape;
  std::vector<int64_t> jShape = hShape;
  std::vector<int64_t> fShape = hShape;
  std::vector<int64_t> oShape = hShape;
  std::vector<int64_t> tanhCtShape = hShape;

  // Backward propagation output tensor shape.
  std::vector<int64_t> dwiShape = wiShape; // Same as wi.
  std::vector<int64_t> dwhShape = whShape; // Same as wh.
  std::vector<int64_t> dbShape = bShape; // Same as b.
  std::vector<int64_t> dxShape = xShape; // Same as x.
  std::vector<int64_t> dhPrevShape = initHShape; // Same as initH.
  std::vector<int64_t> dcPrevShape = initCShape; // Same as initC.

  // Device address pointer.
  void* xDeviceAddr = nullptr;
  void* wiDeviceAddr = nullptr;
  void* whDeviceAddr = nullptr;
  void* biDeviceAddr = nullptr;
  void* bhDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  void* initHDeviceAddr = nullptr;
  void* initCDeviceAddr = nullptr;
  void* hDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr;
  void* dyDeviceAddr = nullptr;
  void* dhDeviceAddr = nullptr;
  void* dcDeviceAddr = nullptr;
  void* iDeviceAddr = nullptr;
  void* jDeviceAddr = nullptr;
  void* fDeviceAddr = nullptr;
  void* oDeviceAddr = nullptr;
  void* tanhCtDeviceAddr = nullptr;

  // Backward propagation output device address pointer.
  void* dwiDeviceAddr = nullptr;
  void* dwhDeviceAddr = nullptr;
  void* dbiDeviceAddr = nullptr;
  void* dbhDeviceAddr = nullptr;
  void* dxDeviceAddr = nullptr;
  void* dhPrevDeviceAddr = nullptr;
  void* dcPrevDeviceAddr = nullptr;

  // ACL Tensor pointer.
  aclTensor* x = nullptr;
  aclTensor* wi = nullptr;
  aclTensor* wh = nullptr;
  aclTensor* bi = nullptr;
  aclTensor* bh = nullptr;
  aclTensor* y = nullptr;
  aclTensor* initH = nullptr;
  aclTensor* initC = nullptr;
  aclTensor* h = nullptr;
  aclTensor* c = nullptr;
  aclTensor* dy = nullptr;
  aclTensor* dh = nullptr;
  aclTensor* dc = nullptr;
  aclTensor* i = nullptr;
  aclTensor* j = nullptr;
  aclTensor* f = nullptr;
  aclTensor* o = nullptr;
  aclTensor* tanhCt = nullptr;

  // Backward propagation output ACL Tensor pointer.
  aclTensor* dwi = nullptr;
  aclTensor* dwh = nullptr;
  aclTensor* dbi = nullptr;
  aclTensor* dbh = nullptr;
  aclTensor* dx = nullptr;
  aclTensor* dhPrev = nullptr;
  aclTensor* dcPrev = nullptr;

  // Use small ramp values so that all-one data does not saturate the gates and reduce gradients to zero.
  std::vector<float> xHostData = CreateRampData(xShape[0] * xShape[1] * xShape[2], 0.01f, 0.01f);
  std::vector<float> wiHostData = CreateRampData(wiShape[0] * wiShape[1], 0.01f, 0.01f);
  std::vector<float> whHostData = CreateRampData(whShape[0] * whShape[1], 0.01f, 0.01f);
  std::vector<float> biHostData = CreateRampData(bShape[0], 0.01f, 0.01f);
  std::vector<float> bhHostData = CreateRampData(bShape[0], 0.01f, 0.01f);
  std::vector<float> yHostData(yShape[0] * yShape[1] * yShape[2], 0.0f);
  std::vector<float> initHHostData = CreateRampData(initHShape[0] * initHShape[1] * initHShape[2], 0.01f, 0.01f);
  std::vector<float> initCHostData = CreateRampData(initCShape[0] * initCShape[1] * initCShape[2], 0.01f, 0.01f);
  std::vector<float> hHostData(hShape[0] * hShape[1] * hShape[2], 0.0f);
  std::vector<float> cHostData(cShape[0] * cShape[1] * cShape[2], 0.0f);
  std::vector<float> dyHostData = CreateRampData(dyShape[0] * dyShape[1] * dyShape[2], 0.01f, 0.01f);
  std::vector<float> dhHostData = CreateRampData(dhShape[0] * dhShape[1] * dhShape[2], 0.01f, 0.01f);
  std::vector<float> dcHostData = CreateRampData(dcShape[0] * dcShape[1] * dcShape[2], 0.01f, 0.01f);
  std::vector<float> iHostData(iShape[0] * iShape[1] * iShape[2], 0.0f);
  std::vector<float> jHostData(jShape[0] * jShape[1] * jShape[2], 0.0f);
  std::vector<float> fHostData(fShape[0] * fShape[1] * fShape[2], 0.0f);
  std::vector<float> oHostData(oShape[0] * oShape[1] * oShape[2], 0.0f);
  std::vector<float> tanhCtHostData;
  tanhCtHostData.reserve(cHostData.size());
  for (const auto& cVal : cHostData) {
      tanhCtHostData.push_back(std::tanh(cVal)); // Apply the tanh function to each c value.
  }
  // Backward propagation output host data (initialized to 0).
  std::vector<float> dwiHostData(dwiShape[0] * dwiShape[1], 0.0f);
  std::vector<float> dwhHostData(dwhShape[0] * dwhShape[1], 0.0f);
  std::vector<float> dbiHostData(dbShape[0], 0.0f);
  std::vector<float> dbhHostData(dbShape[0], 0.0f);
  std::vector<float> dxHostData(dxShape[0] * dxShape[1] * dxShape[2], 0.0f);
  std::vector<float> dhPrevHostData(dhPrevShape[0] * dhPrevShape[1] * dhPrevShape[2], 0.0f);
  std::vector<float> dcPrevHostData(dcPrevShape[0] * dcPrevShape[1] * dcPrevShape[2], 0.0f);


  // Create the x aclTensor.
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the params aclTensorList.
  ret = CreateAclTensor(wiHostData, wiShape, &wiDeviceAddr, aclDataType::ACL_FLOAT, &wi);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(whHostData, whShape, &whDeviceAddr, aclDataType::ACL_FLOAT, &wh);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(biHostData, bShape, &biDeviceAddr, aclDataType::ACL_FLOAT, &bi);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bhHostData, bShape, &bhDeviceAddr, aclDataType::ACL_FLOAT, &bh);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* paramsArray[] = {wi, wh, bi, bh};
  auto paramsList = aclCreateTensorList(paramsArray, 4);

  // Create the y aclTensor.
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the initH aclTensor.
  ret = CreateAclTensor(initHHostData, initHShape, &initHDeviceAddr, aclDataType::ACL_FLOAT, &initH, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the initC aclTensor.
  ret = CreateAclTensor(initCHostData, initCShape, &initCDeviceAddr, aclDataType::ACL_FLOAT, &initC, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* initHcArray[] = {initH, initC};
  auto initHcList = aclCreateTensorList(initHcArray, 2);

  // Create the h aclTensor.
  ret = CreateAclTensor(hHostData, hShape, &hDeviceAddr, aclDataType::ACL_FLOAT, &h, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* hArray[] = {h};
  auto hList = aclCreateTensorList(hArray, 1);

  // Create the c aclTensor.
  ret = CreateAclTensor(cHostData, cShape, &cDeviceAddr, aclDataType::ACL_FLOAT, &c, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* cArray[] = {c};
  auto cList = aclCreateTensorList(cArray, 1);

  // Create the dy aclTensor.
  ret = CreateAclTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the dh aclTensor.
  ret = CreateAclTensor(dhHostData, dhShape, &dhDeviceAddr, aclDataType::ACL_FLOAT, &dh, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the dc aclTensor.
  ret = CreateAclTensor(dcHostData, dcShape, &dcDeviceAddr, aclDataType::ACL_FLOAT, &dc, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the i aclTensor.
  ret = CreateAclTensor(iHostData, iShape, &iDeviceAddr, aclDataType::ACL_FLOAT, &i, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* iArray[] = {i};
  auto iList = aclCreateTensorList(iArray, 1);

  // Create the j aclTensor.
  ret = CreateAclTensor(jHostData, jShape, &jDeviceAddr, aclDataType::ACL_FLOAT, &j, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* jArray[] = {j};
  auto jList = aclCreateTensorList(jArray, 1);

  // Create the f aclTensor.
  ret = CreateAclTensor(fHostData, fShape, &fDeviceAddr, aclDataType::ACL_FLOAT, &f, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* fArray[] = {f};
  auto fList = aclCreateTensorList(fArray, 1);

  // Create the o aclTensor.
  ret = CreateAclTensor(oHostData, oShape, &oDeviceAddr, aclDataType::ACL_FLOAT, &o, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* oArray[] = {o};
  auto oList = aclCreateTensorList(oArray, 1);

  // Create the tanhCt aclTensor.
  ret = CreateAclTensor(tanhCtHostData, tanhCtShape, &tanhCtDeviceAddr, aclDataType::ACL_FLOAT, &tanhCt, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* tanhCtArray[] = {tanhCt};
  auto tanhCtList = aclCreateTensorList(tanhCtArray, 1);

  // Create the backward propagation output tensor.

  // Create the dx aclTensor.
  ret = CreateAclTensor(dxHostData, dxShape, &dxDeviceAddr, aclDataType::ACL_FLOAT, &dx, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the dhPrev aclTensor.
  ret = CreateAclTensor(dhPrevHostData, dhPrevShape, &dhPrevDeviceAddr, aclDataType::ACL_FLOAT, &dhPrev, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the dcPrev aclTensor.
  ret = CreateAclTensor(dcPrevHostData, dcPrevShape, &dcPrevDeviceAddr, aclDataType::ACL_FLOAT, &dcPrev, aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the dparams aclTensorList.
  ret = CreateAclTensor(dwiHostData, dwiShape, &dwiDeviceAddr, aclDataType::ACL_FLOAT, &dwi);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dwhHostData, dwhShape, &dwhDeviceAddr, aclDataType::ACL_FLOAT, &dwh);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dbiHostData, bShape, &dbiDeviceAddr, aclDataType::ACL_FLOAT, &dbi);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dbhHostData, bShape, &dbhDeviceAddr, aclDataType::ACL_FLOAT, &dbh);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* dparamsArray[] = {dwi, dwh, dbi, dbh};
  auto dparamsList = aclCreateTensorList(dparamsArray, 4);

  // First execute the forward pass with the same input, weight, and initial state to generate the seven types of caches required for backward propagation.
  void* hyDeviceAddr = nullptr;
  void* cyDeviceAddr = nullptr;
  aclTensor* hy = nullptr;
  aclTensor* cy = nullptr;
  ret = CreateAclTensor(initHHostData, initHShape, &hyDeviceAddr, aclDataType::ACL_FLOAT, &hy,
                        aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(initCHostData, initCShape, &cyDeviceAddr, aclDataType::ACL_FLOAT, &cy,
                        aclFormat::ACL_FORMAT_NCL);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  uint64_t forwardWorkspaceSize = 0;
  aclOpExecutor* forwardExecutor = nullptr;
  ret = aclnnLSTMGetWorkspaceSize(x, paramsList, initHcList, nullptr, true, 1, 0.0, true, false, false,
                                  y, hy, cy, iList, jList, fList, oList, hList, cList, tanhCtList,
                                  &forwardWorkspaceSize, &forwardExecutor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLSTMGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* forwardWorkspace = nullptr;
  if (forwardWorkspaceSize > 0) {
    ret = aclrtMalloc(&forwardWorkspace, forwardWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  }
  ret = aclnnLSTM(forwardWorkspace, forwardWorkspaceSize, forwardExecutor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLSTM failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  if (forwardWorkspace != nullptr) {
    aclrtFree(forwardWorkspace);
  }
  aclDestroyTensor(hy);
  aclDestroyTensor(cy);
  aclrtFree(hyDeviceAddr);
  aclrtFree(cyDeviceAddr);

  // 3. Call the backward API using the caches generated by the forward pass.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnLstmBackward.
  ret = aclnnLstmBackwardGetWorkspaceSize(x, initHcList, paramsList, dy, dh, dc, iList, jList, fList,
    oList, hList, cList ,tanhCtList, nullptr, true, 1, 0, true, false, false, nullptr, dx, dhPrev, dcPrev, dparamsList,
    &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmBackwardGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnLstmBackward.
  ret = aclnnLstmBackward(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmBackward failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task execution to end.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output values and copy the results from the device side memory to the host side. Modify this according to the specific API definition.
  // Print the dparams result.
  auto dwiSize = GetShapeSize(dwiShape);
  std::vector<float> resultDwiData(dwiSize, 0);
  ret = aclrtMemcpy(resultDwiData.data(), resultDwiData.size() * sizeof(resultDwiData[0]), dwiDeviceAddr,
                    dwiSize * sizeof(resultDwiData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dwi result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dwiSize; i++) {
    LOG_PRINT("result dwi[%ld] is: %.9f\n", i, resultDwiData[i]);
  }

  auto dwhSize = GetShapeSize(dwhShape);
  std::vector<float> resultDwhData(dwhSize, 0);
  ret = aclrtMemcpy(resultDwhData.data(), resultDwhData.size() * sizeof(resultDwhData[0]), dwhDeviceAddr,
                    dwhSize * sizeof(resultDwhData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dwh result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dwhSize; i++) {
    LOG_PRINT("result dwh[%ld] is: %.9f\n", i, resultDwhData[i]);
  }

  auto dbiSize = GetShapeSize(bShape);
  std::vector<float> resultDbiData(dbiSize, 0);
  ret = aclrtMemcpy(resultDbiData.data(), resultDbiData.size() * sizeof(resultDbiData[0]), dbiDeviceAddr,
                    dbiSize * sizeof(resultDbiData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dbi result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dbiSize; i++) {
    LOG_PRINT("result dbi[%ld] is: %.9f\n", i, resultDbiData[i]);
  }

  auto dbhSize = GetShapeSize(bShape);
  std::vector<float> resultDbhData(dbhSize, 0);
  ret = aclrtMemcpy(resultDbhData.data(), resultDbhData.size() * sizeof(resultDbhData[0]), dbhDeviceAddr,
                    dbhSize * sizeof(resultDbhData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dbh result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dbhSize; i++) {
    LOG_PRINT("result dbh[%ld] is: %.9f\n", i, resultDbhData[i]);
  }

  // Print the dx result.
  auto dxSize = GetShapeSize(dxShape);
  std::vector<float> resultDxData(dxSize, 0);
  ret = aclrtMemcpy(resultDxData.data(), resultDxData.size() * sizeof(resultDxData[0]), dxDeviceAddr,
                    dxSize * sizeof(resultDxData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dx result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dxSize; i++) {
    LOG_PRINT("result dx[%ld] is: %.9f\n", i, resultDxData[i]);
  }

  // Print the dh_prev result.
  auto dhPrevSize = GetShapeSize(dhPrevShape);
  std::vector<float> resultDhPrevData(dhPrevSize, 0);
  ret = aclrtMemcpy(resultDhPrevData.data(), resultDhPrevData.size() * sizeof(resultDhPrevData[0]), dhPrevDeviceAddr,
                    dhPrevSize * sizeof(resultDhPrevData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dh_prev result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dhPrevSize; i++) {
    LOG_PRINT("result dh_prev[%ld] is: %.9f\n", i, resultDhPrevData[i]);
  }

  // Print the dc_prev result.
  auto dcPrevSize = GetShapeSize(dcPrevShape);
  std::vector<float> resultDcPrevData(dcPrevSize, 0);
  ret = aclrtMemcpy(resultDcPrevData.data(), resultDcPrevData.size() * sizeof(resultDcPrevData[0]), dcPrevDeviceAddr,
                    dcPrevSize * sizeof(resultDcPrevData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dc_prev result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < dcPrevSize; i++) {
    LOG_PRINT("result dc_prev[%ld] is: %.9f\n", i, resultDcPrevData[i]);
  }

  // Release the aclTensor.
  aclDestroyTensor(x);
  aclDestroyTensor(y);
  aclDestroyTensor(dy);
  aclDestroyTensor(dh);
  aclDestroyTensor(dc);
  aclDestroyTensor(dx);
  aclDestroyTensor(dhPrev);
  aclDestroyTensor(dcPrev);

  // Release the tensorList.
  aclDestroyTensorList(paramsList);
  aclDestroyTensorList(initHcList);
  aclDestroyTensorList(hList);
  aclDestroyTensorList(cList);
  aclDestroyTensorList(iList);
  aclDestroyTensorList(jList);
  aclDestroyTensorList(fList);
  aclDestroyTensorList(oList);
  aclDestroyTensorList(tanhCtList);
  aclDestroyTensorList(dparamsList);

  // Release the device resources.
  aclrtFree(xDeviceAddr);
  aclrtFree(wiDeviceAddr);
  aclrtFree(whDeviceAddr);
  aclrtFree(biDeviceAddr);
  aclrtFree(bhDeviceAddr);
  aclrtFree(yDeviceAddr);
  aclrtFree(initHDeviceAddr);
  aclrtFree(initCDeviceAddr);
  aclrtFree(hDeviceAddr);
  aclrtFree(cDeviceAddr);
  aclrtFree(dyDeviceAddr);
  aclrtFree(dhDeviceAddr);
  aclrtFree(dcDeviceAddr);
  aclrtFree(iDeviceAddr);
  aclrtFree(jDeviceAddr);
  aclrtFree(fDeviceAddr);
  aclrtFree(oDeviceAddr);
  aclrtFree(tanhCtDeviceAddr);
  aclrtFree(dwiDeviceAddr);
  aclrtFree(dwhDeviceAddr);
  aclrtFree(dbiDeviceAddr);
  aclrtFree(dbhDeviceAddr);
  aclrtFree(dxDeviceAddr);
  aclrtFree(dhPrevDeviceAddr);
  aclrtFree(dcPrevDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```

The example uses `0.01 * (i + 1)` ramp data for the input, weights, biases, initial states, and upstream gradients. This avoids gate saturation and all-zero gradients. With the shapes above, a CPU reference implementation gives `sum(abs(dxOut))` and `sum(abs(dhPrevOut))` of approximately `2.18`, and `sum(abs(dcPrevOut))` of approximately `0.61`; the parameter-gradient sums in list order are approximately `0.10`, `0.10`, `0.29`, and `0.29`. Device-side results should have the same magnitude; final floating-point digits may vary by product and software version.

Example output excerpt:

```text
result dwi[0] is: 0.000052409
result dwh[0] is: 0.000052409
result dbi[0] is: 0.005240932
result dbh[0] is: 0.005240932
result dx[0] is: 0.262425264
result dh_prev[0] is: 0.262425264
result dc_prev[0] is: 0.016159285
```
