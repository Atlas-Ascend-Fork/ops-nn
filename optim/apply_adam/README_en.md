# ApplyAdam

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>         |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: updates the variable "var" according to the Adam algorithm.

- Computation formula:

  $$
  lr_t = lr \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m = m + (1 - beta1) \times (grad - m)
  $$

  $$
  v = v + (1 - beta2) \times (grad \times grad - v)
  $$

  - If use_nesterov = True:

    $$
    var = var - lr_t \times \frac{m \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v}}
    $$

  - If use_nesterov = False:

    $$
    var = var - lr_t \times \frac{m}{\epsilon + \sqrt{v}}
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
    <td>Input/Output</td>
    <td>First-moment estimate, which should come from Variable. The input also serves as an output: the updated m_t is written in-place to m.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>Input/Output</td>
    <td>Second-moment estimate, which should come from Variable. The input also serves as an output: the updated v_t is written in-place to v.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1_power</td>
    <td>Input</td>
    <td>Power of beta1, scalar.</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2_power</td>
    <td>Input</td>
    <td>Power of beta2, scalar.</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>Input</td>
    <td>Learning rate, scalar.</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1</td>
    <td>Input</td>
    <td>Decay rate of the first-moment estimate, scalar.</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2</td>
    <td>Input</td>
    <td>Decay rate of the second-moment estimate, scalar.</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>Input</td>
    <td>Small constant for numerical stability, scalar.</td>
    <td>FLOAT</td>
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
    <td>var</td>
    <td>Output</td>
    <td>Updated parameter tensor.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>Attribute</td>
    <td>Whether to lock during the update. Defaults to false. The current implementation does not enforce a mutual-exclusion lock; the attribute serves as a semantic placeholder only.</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>use_nesterov</td>
    <td>Attribute</td>
    <td>Whether to use Nesterov accelerated gradient. The default value is False.</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
</tbody></table>

## Constraints

The var, m, v, and grad input tensors must have the same shape; beta1_power, beta2_power, lr, beta1, beta2, and epsilon are scalar inputs whose shape size is 1.

## Invocation Description

| Invocation method | Sample code | Description |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE graph mode | [test_geir_apply_adam](./examples/test_geir_apply_adam.cpp) | Calls the ApplyAdam operator by constructing a graph through the [operator IR](./op_graph/apply_adam_proto.h). |
| aclnn API | [test_aclnn_apply_adam](./examples/arch35/test_aclnn_apply_adam.cpp) | Invokes the ApplyAdam operator through the two-segment [aclnnApplyAdam](./docs/aclnnApplyAdam_en.md) interface. |
