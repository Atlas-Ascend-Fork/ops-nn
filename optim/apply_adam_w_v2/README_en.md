# ApplyAdamWV2

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR/Ascend 950DT products</term>   |     √    |
|  <term>Atlas A3 training series products/Atlas A3 inference series products</term>   |     √    |
|  <term>Atlas A2 training series products/Atlas A2 inference series products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function:

  Implements the adamW optimizer.

- Formula:

  $$
  if(maximize) : g_{t} = - g_{t}
  $$

  $$
  m_{t}=\beta_{1} m_{t-1}+\left(1-\beta_{1}\right) g_{t}
  $$

  $$
  v_{t}=\beta_{2} v_{t-1}+\left(1-\beta_{2}\right) g_{t}^{2}
  $$

  $$
  \hat{m}_{t}=\frac{m_{t}}{1-\beta_{1}^{t}}
  $$

  $$
  \hat{v}_{t}=\frac{v_{t}}{1-\beta_{2}^{t}}
  $$

  $$
  if(amsgrad) : maxGradNorm = max(maxGradNorm,v_{t})
  $$

  $$
  \hat{maxGradNorm}_{t}=\frac{maxGradNorm}{1-\beta_{2}^{t}}
  $$

  $$
  if(amsgrad) : \theta_{t+1}=\theta_{t}-\frac{\eta}{\sqrt{\hat{maxGradNorm}_{t}}+\epsilon} \hat{m}_{t}-\eta \cdot \lambda \cdot \theta_{t}
  $$

  $$
  otherwise : \theta_{t+1}=\theta_{t}-\frac{\eta}{\sqrt{\hat{v}_{t}}+\epsilon} \hat{m}_{t}-\eta \cdot \lambda \cdot \theta_{t}
  $$

  Here, t is the internal iteration index of the operator, equal to step + 1.

## Parameters

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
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
      <td>Parameter tensor to be updated, input θ in the formula, and also serves as the output updated in place.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>m</td>
      <td>Input</td>
      <td>First moment corresponding to the parameter to be updated, input m in the formula, and also serves as the output updated in place.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>Input</td>
      <td>Second moment corresponding to the parameter to be updated, input v in the formula, and also serves as the output updated in place.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>Input</td>
      <td>Gradient data, input g in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>step</td>
      <td>Input</td>
      <td>Number of completed update steps, 0 for the first update. The operator uses step + 1 as t in the formula.</td>
      <td>INT64, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_grad_norm</td>
      <td>Optional Input</td>
      <td>Stores the maximum value of the v parameter, input maxGradNorm in the formula. This parameter is required when amsgrad is true, and also serves as the output updated in place; it is optional when amsgrad is false, and is not updated.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>Attribute</td>
      <td><ul><li>Learning rate.</li><li>The value range is (0,1), and the default is 0.1. It is η in the formula.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta1</td>
      <td>Attribute</td>
      <td><ul><li>beta1 parameter.</li><li>The value range is (0,1), and the default is 0.1. It is β1 in the formula.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta2</td>
      <td>Attribute</td>
      <td><ul><li>beta2 parameter.</li><li>The value range is (0,1), and the default is 0.1. It is β2 in the formula.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weight_decay</td>
      <td>Attribute</td>
      <td><ul><li>Weight decay coefficient.</li><li>The value range is (0,1), and the default is 0.1. It is λ in the formula.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>Attribute</td>
      <td><ul><li>Parameter that prevents division by 0.</li><li>The value range is (0, +∞), and the default is 1e-8. It is ϵ in the formula.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>amsgrad</td>
      <td>Attribute</td>
      <td><ul><li>Whether to use the AMSGrad variant of the algorithm. The default is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maximize</td>
      <td>Attribute</td>
      <td><ul><li>Whether to maximize the parameters. The default is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The shapes of the input tensors var, m, v, grad, and max_grad_norm (if provided) must be consistent; the number of elements of step must be 1.
- The data types of var, m, and v must be consistent; the data types of grad and max_grad_norm (if provided) must be consistent. When the data types of var, m, and v differ from those of grad and max_grad_norm, only the mixed-precision combination where var, m, and v are FLOAT32 and grad and max_grad_norm are FLOAT16 or BFLOAT16 is supported.
- When amsgrad is true, max_grad_norm is required, and its shape must be consistent with that of var. When amsgrad is false, max_grad_norm is optional.
- max_grad_norm is declared as an optional input (OPTIONAL_INPUT) in the graph-side prototype, while the aclnn API treats it as a conditionally required parameter when amsgrad is true.
- Empty tensor: the aclnn API returns ACLNN_SUCCESS directly for an empty var without writing back the result (workspaceSize is set to 0). Empty tensors for the other tensor parameters are not declared as supported. On the Kernel/graph side (arch35 path), the tiling phase fails when the input dimension is 0.
- Dynamic shape (-1) and dynamic rank (-2) are supported.
- Cross-parameter memory overlap or aliasing (for example, var and grad sharing the same address) is not declared as supported. Callers must ensure that the storage addresses of the input tensors do not overlap.
- The value ranges (0,1) of lr, beta1, beta2, and weight_decay and the value range (0, +∞) of eps are descriptive and are not used as rejection conditions.
- The rank of input tensors on the Kernel/graph side is not explicitly declared. Special values such as inf, NaN, and subnormal numbers are not specially handled.
- Numerical range: the operator computes internally in FLOAT32. When inputs cause an intermediate result to exceed the FLOAT32 range (for example, when the absolute value of grad exceeds about 1.8e19), results are not guaranteed and may differ from a reference implementation that uses a higher precision (such as FLOAT64).
- On the Kernel/graph side (GE path), input validation is performed during the tiling phase. If validation fails, GRAPH_FAILED is returned, and the specific error code is undefined. For the return codes of the aclnn API, see the aclnnApplyAdamWV2 document.

## Invocation Description

| Invocation method | Sample code                                                                   | Description                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_apply_adam_w_v2](./examples/test_aclnn_apply_adam_w_v2.cpp) | Invokes the ApplyAdamWV2 operator through the [aclnnApplyAdamWV2](./docs/aclnnApplyAdamWV2_en.md) interface.    |
