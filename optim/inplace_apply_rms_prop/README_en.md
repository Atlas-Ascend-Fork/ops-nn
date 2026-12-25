# InplaceApplyRMSProp

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:-----------------------------------------|:------:|
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

At each iteration, `InplaceApplyRMSProp` updates three state tensors in place. These are the weights (`var`), the moving average of squared gradients (`ms`), and the momentum (`mom`). The three outputs contain the updated values of the corresponding inputs.

This operator supports GE graph mode. No standalone `aclnn` interface is available.

The calculation formula is as follows:

$$
\begin{aligned}
\text{ms}_t &= \rho \cdot \text{ms}_{t-1} + (1 - \rho) \cdot \text{grad}^2 \\
\text{mom}_t &= \text{momentum} \cdot \text{mom}_{t-1} +
\frac{\text{lr} \cdot \text{grad}}{\sqrt{\text{ms}_t + \epsilon}} \\
\text{var}_t &= \text{var}_{t-1} - \text{mom}_t
\end{aligned}
$$

In the formula, `lr` is the learning rate, `rho` is the decay coefficient, `momentum` is the momentum coefficient, and `epsilon`
is the numerical stability constant.

## Parameters

<table style="table-layout: fixed; width: 1576px">
<colgroup>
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
</tr>
</thead>
<tbody>
<tr>
<td>var</td>
<td>Input</td>
<td>Weight tensor to be updated, corresponding to var in the formula, updated in place. Its shape and dtype are the same as those of ms, mom, and grad.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>ms</td>
<td>Input</td>
<td>Sliding average state of the squared gradient, corresponding to ms in the formula, updated in place. Callers must supply non-negative values for every element.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>mom</td>
<td>Input</td>
<td>Momentum buffer, corresponding to mom in the formula, updated in place.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>Input</td>
<td>Learning rate, corresponding to lr in the formula. It is a 1D ND scalar tensor with shape {1}.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>rho</td>
<td>Input</td>
<td>Decay coefficient, corresponding to rho in the formula. It is a 1D ND scalar tensor with shape {1}. The recommended range is [0, 1).</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>momentum</td>
<td>Input</td>
<td>Momentum coefficient, corresponding to momentum in the formula. It is a 1D ND scalar tensor with shape {1}.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>epsilon</td>
<td>Input</td>
<td>Numerical stability constant, corresponding to epsilon in the formula. It is a 1D ND scalar tensor with shape {1}.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>Input</td>
<td>Current gradient tensor, corresponding to grad in the formula. Its shape and dtype are the same as those of var.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>var</td>
<td>Output</td>
<td>Updated parameter, corresponding to the input var, written back to var in place.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>ms</td>
<td>Output</td>
<td>Updated sliding average of the squared gradient, corresponding to the input ms, written back to ms in place.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>mom</td>
<td>Output</td>
<td>Updated momentum buffer, corresponding to the input mom, written back to mom in place.</td>
<td>FLOAT, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>use_locking</td>
<td>Optional attribute</td>
<td>Compatibility attribute. Defaults to false. See the concurrency requirement under Constraints.</td>
<td>BOOL</td>
<td>-</td>
</tr>
</tbody>
</table>

## Constraints

- `var`, `ms`, `mom`, and `grad` must have the same shape and data type, with a rank from 1 to 8. Callers must supply non-negative values for every element of `ms`. Negative values can produce NaN results.
- Dynamic shapes may use `-1` for an unknown dimension and `-2` for an unknown rank. At execution time, shapes must be concrete and all dimensions must be non-negative integers.
- The state tensors and `grad` may be empty. In that case all three outputs are empty, and each of the four scalar inputs must still contain one element.
- `lr`, `rho`, `momentum`, and `epsilon` must have shape `{1}` and the same data type as `var`. The recommended range for `rho` is [0, 1).
- All inputs must be contiguous ND tensors. Supported data types are FLOAT, FLOAT16, and BFLOAT16.
- If `epsilon` is NaN or less than or equal to $2^{-126}$, its effective value in the formula is $2^{-126}$.
- For FLOAT and BFLOAT16 inputs, gradient magnitudes above approximately $1.84 \times 10^{19}$ can cause results to overflow or differ from the mathematical values.
- The value of `use_locking` has no effect on the calculation. Callers must synchronize concurrent writes to the same state tensors regardless of this setting.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_inplace_apply_rms_prop](./examples/test_geir_inplace_apply_rms_prop.cpp) | Builds a GE graph and reads all three updated state tensors. The [operator IR definition](./op_graph/inplace_apply_rms_prop_proto.h) lists its inputs, outputs, and attributes. |

On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, TensorFlow callers can use `ApplyRMSProp` or `ResourceApplyRMSProp` to update `var`, `ms`, and `mom`. No ACLNN, PyTorch, ONNX, or fusion rule interface is available.
