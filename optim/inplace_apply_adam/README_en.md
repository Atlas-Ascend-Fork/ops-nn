# InplaceApplyAdam

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 960PR products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: Updates the variable "var" in place according to the Adam algorithm. The computation logic is the same as ApplyAdam, additionally outputting the updated m and v; however, var/m/v are executed with inplace semantics: the outputs share Device memory with the corresponding inputs, and the inputs are overwritten with the updated values after the invocation, so no extra assignment copy is required.

- Operator status: The operator IR definition ([inplace_apply_adam_proto.h](./op_graph/inplace_apply_adam_proto.h)) is adapted from the `ApplyAdamD` interface, with only the operator name changed to `InplaceApplyAdam`; the computation semantics remain consistent with `ApplyAdamD`.

- Formula:

  $$
  lr\_t = lr \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m = m + (1 - beta1) \times (grad - m)
  $$

  $$
  v = v + (1 - beta2) \times (grad \times grad - v)
  $$

  - If use_nesterov = True:

    $$
    var = var - lr\_t \times \frac{m \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v}}
    $$

  - If use_nesterov = False:

    $$
    var = var - lr\_t \times \frac{m}{\epsilon + \sqrt{v}}
    $$

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 280px">
<col style="width: 330px">
<col style="width: 120px">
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
    <td>Parameter tensor to be updated, which should come from Variable.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>Input</td>
    <td>First-moment estimate, which should come from Variable.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>Input</td>
    <td>Second-moment estimate, which should come from Variable.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1_power</td>
    <td>Input</td>
    <td>Power of beta1, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2_power</td>
    <td>Input</td>
    <td>Power of beta2, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>Input</td>
    <td>Learning rate, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1</td>
    <td>Input</td>
    <td>Decay rate of the first-moment estimate, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2</td>
    <td>Input</td>
    <td>Decay rate of the second-moment estimate, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>Input</td>
    <td>Small constant for numerical stability, a scalar.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>Input</td>
    <td>Gradient tensor.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>Attribute</td>
    <td>Whether to lock during the update. Default: False. The current implementation does not enforce a mutex lock; it is only a semantic placeholder.</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>use_nesterov</td>
    <td>Attribute</td>
    <td>Specifies whether to use Nesterov accelerated gradient. Default: False.</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>var</td>
    <td>Output</td>
    <td>Updated parameter tensor.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>Output</td>
    <td>Updated first-moment estimate.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>Output</td>
    <td>Updated second-moment estimate.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## Constraints

- The var, m, v, and grad input tensors must have the same shape; dynamic Shape (unknown dimension value as -1) and dynamic rank (unknown rank as -2) are supported. Apart from the shape consistency requirement, there is no additional constraint on rank or per-dimension values.
- beta1_power, beta2_power, lr, beta1, beta2, and epsilon are scalar inputs (a scalar or a tensor with a shape size of 1).
- The dtypes of all inputs and outputs must be the same as that of var.
- Only contiguous tensors in ND format are supported for var, m, v, and grad.
- Empty tensors are not supported (any input tensor with zero elements).
- The var/m/v outputs share Device memory with the corresponding inputs (inplace semantics); after the invocation, the input var/m/v are updated with the output values.
- FP16/BF16 inputs are up-cast to FP32 for computation, and outputs are rounded (RINT) back to the original dtype.
- When beta1_power=1, (1-beta1_power) equals 0 and the division produces Inf/NaN under the IEEE 754 floating-point standard; when v is negative, sqrt(v) produces NaN; NaN/Inf inputs propagate under the floating-point computation rules.
- Inputs violating the constraints above (mixed dtypes, non-scalar scalar parameters, mismatched shapes, etc.) are rejected at the Tiling stage; the graph execution fails and the corresponding error log is output.

## Invocation Description

| Invocation method | Sample code | Description |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE graph mode | [test_geir_inplace_apply_adam](./examples/test_geir_inplace_apply_adam.cpp) | Invokes the InplaceApplyAdam operator through graph construction with the [operator IR](./op_graph/inplace_apply_adam_proto.h). The sample is compiled and executed by `bash build.sh --run_example inplace_apply_adam graph`; no arguments are required at runtime. |
