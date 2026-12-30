# RNNTLoss

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function

RNNTLoss computes the negative log-likelihood loss for each sample in a recurrent neural network transducer (RNN-T) and the gradient of that loss with respect to the input log probabilities. RNN-T models are used in sequence transcription tasks such as speech recognition.

If the model produces raw logits, apply `LogSoftmax` along the class dimension before passing the result to `acts`. The output `grads` contains gradients with respect to `acts`. To obtain gradients with respect to the original logits, backpropagate through `LogSoftmax`.

### Formulas

For one sample, let $\tau$ be the number of valid time steps, $\ell$ the number of target labels, $y_u$ the target label at zero-based index $u$, and $b$ the blank label. The value $a_{t,u,c}$ is the log probability of emitting class $c$ at time step $t$ after emitting $u$ target labels.

Each alignment starts at $(0,0)$. From state $(t,u)$, emitting a blank advances to $(t+1,u)$, while emitting the next target label $y_u$ advances to $(t,u+1)$. Every valid alignment ends by emitting a final blank at $(\tau-1,\ell)$.

Define $\operatorname{LSE}(p,q)=\log(\exp(p)+\exp(q))$. The forward variable $\alpha_{t,u}$ is the logarithm of the sum of the probabilities of all paths from the start to $(t,u)$. Set $\alpha_{0,0}=0$. For all other states, use the following recurrence, omitting terms with out-of-bounds indices.

$$
\alpha_{t,u}=\operatorname{LSE}\big(
    \alpha_{t-1,u}+a_{t-1,u,b},\;
    \alpha_{t,u-1}+a_{t,u-1,y_{u-1}}
\big).
$$

The log-likelihood $\lambda$ and loss $L$ for the sample are

$$
\lambda=\alpha_{\tau-1,\ell}+a_{\tau-1,\ell,b},
\qquad L=-\lambda.
$$

The backward variable $\beta_{t,u}$ is the logarithm of the sum of the probabilities of all paths from $(t,u)$ to the end. Set $\beta_{\tau-1,\ell}=a_{\tau-1,\ell,b}$. In the recurrence for the remaining states, include the first term only when $t<\tau-1$ and the second only when $u<\ell$.

$$
\beta_{t,u}=\operatorname{LSE}\big(
    a_{t,u,b}+\beta_{t+1,u},\;
    a_{t,u,y_u}+\beta_{t,u+1}
\big).
$$

For a valid transition that emits class $c$ and moves from $(t,u)$ to $(t',u')$, the gradient with respect to the input log probability is

$$
\frac{\partial L}{\partial a_{t,u,c}}
=-\exp\big(\alpha_{t,u}+a_{t,u,c}+\beta_{t',u'}-\lambda\big).
$$

For the final blank transition, use zero as the backward variable of the successor state. Gradients are zero for padded positions and for classes that do not participate in a valid transition at the given state.

## Parameters

$B$ is the batch size, $T$ is the maximum number of time steps, $U$ is the maximum number of target labels, and $C$ is the number of classes, including the blank.

| Parameter | Input/Output/Attribute | Description | Data Type | Format | Shape |
| --- | --- | --- | --- | --- | --- |
| `acts` | Input | Log probabilities $a_{t,u,c}$ normalized along the class dimension. The third dimension includes the initial state before any target labels have been emitted. | FLOAT | ND | `[B, T, U + 1, C]` |
| `labels` | Input | Target labels $y_u$ for each sample. Valid labels must be in `[0, C)` and must differ from `blank_label`. Pad each sequence with trailing zeros. | INT32 | ND | `[B, U]` |
| `input_lengths` | Input | Number of valid time steps $\tau$ per sample, in `[1, T]`. | INT32 | ND | `[B]` |
| `label_lengths` | Input | Number of valid target labels $\ell$ per sample, in `[0, U]`. | INT32 | ND | `[B]` |
| `blank_label` | Optional attribute | Class index $b$ of the blank label, in `[0, C)`. Defaults to 0. | INT | - | - |
| `costs` | Output | Negative log-likelihood loss $L$ for each sample. | FLOAT | ND | `[B]` |
| `grads` | Output | Gradient $\partial L/\partial a_{t,u,c}$ of each sample's loss with respect to its input log probabilities. | FLOAT | ND | `[B, T, U + 1, C]` |

## Constraints

- $B$, $T$, and $C$ must be positive integers. $U$ must be a nonnegative integer. Tensor indexing and workspace limits require $B\times T\times(U+1)\times C\leq 2^{31}-1$ and $4\times T\times(U+1)\leq 2^{31}-1$.
- For sample $i$, the operator reads only the first `label_lengths[i]` entries of `labels[i]`. None of these entries may equal `blank_label`. This restriction does not apply to trailing padding zeros. If this length is zero, the only valid alignment consists entirely of blank transitions.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| GE graph mode | [test_geir_rnnt_loss.cpp](./examples/test_geir_rnnt_loss.cpp) | Use Graph Engine (GE) to construct an RNNTLoss node from the [operator IR definition](./op_graph/rnnt_loss_proto.h) and retrieve the loss and gradients. |

For Atlas A2 products, follow the [Quick Invocation Guide](../../docs/en/invocation/quick_op_invocation.md) to prepare the environment and install the custom operator package. Run the following command from the repository root.

```bash
bash build.sh --run_example rnnt_loss graph --soc=ascend910b
```

The example has one time step and one target label. The target label and the final blank each have probability 0.5. Therefore, `costs` is $[-\log(0.5\times0.5)]$, approximately `[1.386294]`, and the flattened `grads` tensor is `[0, -1, -1, 0]`.
