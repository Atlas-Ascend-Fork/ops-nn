# InplaceApplyAdaMax

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Description

- **Operator function**: performs a single-step parameter update of the AdaMax optimizer. AdaMax is a variant of the Adam optimizer. It uses the infinity norm $L_{\infty}$ instead of the second-moment estimate, and updates the weight `var`, the first moment `m`, and the infinity norm `v`. The output port names `var`/`m`/`v` are the same as the input names (GE inplace aliases); the framework aliases the output memory to the input memory, implementing in-place updates.

- **Computation formula**:

  Given the gradient $g_t$ at time step $t$, the decay coefficients $\beta_1, \beta_2$, the learning rate $lr$, the numerical stability constant $\epsilon$, and the bias correction factor $\beta_1^t$ passed in externally:

  $$
  \begin{aligned}
  m_{t} &= \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t \\
  v_{t} &= \max(\beta_2 \cdot v_{t-1},\ |g_t|) \\
  var_{t} &= var_{t-1} - \frac{lr}{1 - \beta_1^t} \cdot \frac{m_t}{v_t + \epsilon}
  \end{aligned}
  $$

  Operator prototype: 9 inputs + 3 outputs (var/m/v, with output names identical to the input names = GE inplace aliases) + 1 attribute (use_locking). It aligns with the canndev `REG_OP(ApplyAdaMaxD)`.

## Parameters

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 600px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th>Parameter name</th>
    <th>Input/Output/Attribute</th>
    <th>Description</th>
    <th>Data type</th>
    <th>Data format</th>
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>Input</td>
    <td>Weight parameter tensor to be updated, corresponding to var in the formula. 1 to 8 dimensions in ND format.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>Input</td>
    <td>First-moment tensor, corresponding to m in the formula. The shape/dtype must be consistent with var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>Input</td>
    <td>Infinity norm estimate tensor ($L_{\infty}$), corresponding to v in the formula. The shape/dtype must be consistent with var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1_power</td>
    <td>Input</td>
    <td>Bias correction factor $\beta_1^t$, passed in externally. The shape must be a scalar tensor of [1]. It must be ensured that $1 - \beta_1^t \neq 0$.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>Input</td>
    <td>Learning rate, corresponding to lr in the formula. The shape must be a scalar tensor of [1].</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1</td>
    <td>Input</td>
    <td>First-moment decay coefficient $\beta_1$, with a value range of [0, 1). The shape must be a scalar tensor of [1].</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2</td>
    <td>Input</td>
    <td>Infinity norm decay coefficient $\beta_2$, with a value range of [0, 1). The shape must be a scalar tensor of [1].</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>Input</td>
    <td>Numerical stability constant $\epsilon$, which must be greater than 0. The shape must be a scalar tensor of [1].</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>Input</td>
    <td>Current gradient $g_t$, corresponding to grad in the formula. The shape/dtype must be consistent with var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>Attribute</td>
    <td>bool attribute serving as a semantic placeholder, with a default value of false. The current implementation does not enforce a mutex lock.</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var</td>
    <td>Output</td>
    <td>Updated weight tensor, sharing Device memory with input var (inplace alias). The shape/dtype is completely identical to input var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>Output</td>
    <td>Updated first-moment tensor, sharing Device memory with input m (inplace alias). The shape/dtype is completely identical to input m.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>Output</td>
    <td>Updated infinity norm tensor, sharing Device memory with input v (inplace alias). The shape/dtype is completely identical to input v.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

None

## Numerical Precision Notes

- **Computation order consistent with TensorFlow**: In float32, the computation order of this operator is consistent with that of TensorFlow `ResourceApplyAdaMax`: the first moment $m$ is computed in the incremental form $m_{t-1} + (g_t - m_{t-1}) \cdot (1 - \beta_1)$, in which the multiply-add is performed with a single rounding; the multiply-subtract in the `var` update is likewise performed with a single rounding. When $\beta_1^t$ is greater than 0.5, the float32 results are bit-wise identical to those of TensorFlow. When $\beta_1^t$ is not greater than 0.5, the learning-rate adjustment coefficient $lr / (1 - \beta_1^t)$ is computed slightly differently from TensorFlow (this operator divides exactly and rounds once, whereas TensorFlow divides in float32), so the `var` output may differ slightly (the difference comes from the rounding of this coefficient and is amplified when the update term of `var` cancels out its previous value). In addition, some TensorFlow builds flush subnormal numbers to zero, so subnormal outputs may differ from those of TensorFlow.

- **Relative error when the `var` output is close to 0**: When the update term of `var` nearly cancels out its previous value so that the `var` output is close to 0, the rounding error is amplified and the relative error is naturally large. This is an inherent property of the formula in float32, and TensorFlow behaves in the same way.

- **Precision characteristics when $\beta_1$ is small**: When $\beta_1$ takes a small value (for example, 0 or close to 0), the deviation of the incremental form from the high-precision result is larger than that of the direct weighted form $\beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$ (for example, when $\beta_1 = 0$ the weighted form yields exactly $g_t$, whereas the incremental form has to round $g_t - m_{t-1}$ first). This operator keeps the incremental form to stay consistent with TensorFlow, so its precision characteristics for such values are the same as those of TensorFlow. This is a known characteristic.

- **Computation of float16 inputs**: float16 inputs are first promoted to float32 for computation, and the results are converted back to float16 after the computation.

## Invocation Description

| Invocation method | Invocation sample | Description |
|--------------|--------|------|
| Graph mode | [test_geir_inplace_apply_ada_max](examples/arch35/test_geir_inplace_apply_ada_max.cpp) | Calls the InplaceApplyAdaMax operator by constructing a graph through the [operator IR](op_graph/inplace_apply_ada_max_proto.h). |
