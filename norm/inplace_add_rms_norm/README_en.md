# InplaceAddRmsNorm

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    ×     |
| <term>KirinX90 processor series products</term> | √ |
| <term>Kirin9030 processor series products</term> | √ |

## Function

- Description: The RmsNorm operator is a normalization operation commonly used in large models. Compared with the LayerNorm operator, it removes the mean subtraction part. The AddRmsNorm operator fuses the Add operator before RmsNorm to reduce data move-in and move-out operations. InplaceAddRmsNorm is an operation that combines in-place addition and RMS normalization.
- Formula:

  $$
  x_i=x1_{i}+x2_{i}
  $$

  $$
  \operatorname{RmsNorm}(x_i)= g_i * (x_i * \operatorname{rstd}(\mathbf{x})), \quad \text { where } \operatorname{rstd}(\mathbf{x})=\frac{1}{\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}}
  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x1</td>
      <td>Input</td>
      <td>The first input for the Add computation, corresponding to `x1` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>The second input for the Add computation, corresponding to `x2` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>Denotes the scaling factor (weight) of RmsNorm, corresponding to `g` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>A value added to the denominator to ensure numerical stability and prevent division-by-zero errors. The value must be greater than or equal to zero, corresponding to `eps` in the formula.</li><li>Default value: 1e-6.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>Output</td>
      <td>Denotes the final output, an aclTensor on the Device side, corresponding to `RmsNorm(x)` in the formula. When called through the aclnn interface, `x1Ref` serves as both the input and the output, and the result is written back to this tensor. In graph mode, the result is written to the output tensor `x1`.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Output</td>
      <td>Denotes the reciprocal of the standard deviation after normalization, corresponding to `rstd` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Output</td>
      <td>Denotes the result of the Add computation, corresponding to `x` in the formula. When called through the aclnn interface, `x2Ref` serves as both the input and the output, and the result is written back to this tensor. In graph mode, the result is written to the output tensor `x2`.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - <term>Atlas inference products</term>:
    - The data types of all input parameters and the output parameters `x1` and `x2` do not support BFLOAT16.
    - In the usage scenario on the current product, the output parameter `rstd` is an invalid parameter, and the output value does not take effect.

  - <term>KirinX90 processor series products</term> and <term>Kirin9030 processor series products</term>: the data types of all inputs and outputs do not support BFLOAT16.

## Constraints

- The number of dimensions of `x1`, `x2`, `gamma` and each output must be in the range [1, 8], and the number of dimensions of `x1` must be greater than or equal to that of `gamma`.
- The shape of the input `x2` and the shapes of the outputs `x1` and `x2` must be the same as that of the input `x1`. The shape of `gamma` must be the same as the last few dimensions of `x1`, which are the dimensions of `x1` to be normalized. The number of dimensions of `rstd` is the same as that of `x1`. The dimensions that do not need to be normalized (the first few dimensions obtained after subtracting the number of dimensions of `gamma` from that of `x1`) are the same as the corresponding dimensions of `x1`, and the dimensions that need to be normalized are all 1.
- For constraints on data type consistency and data format, refer to the constraints in the [aclnnInplaceAddRmsNorm](docs/aclnnInplaceAddRmsNorm_en.md) interface document.
- Empty `tensors`:
  - When the operator is invoked through the operator IR (graph mode), `rstd` must not be an empty `tensor`; otherwise the operator fails to execute. On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, the operator can execute when the normalization dimension is 0 and all the other dimensions are greater than 0, and each element of `rstd` is NaN.
  - When the operator is invoked through the aclnn interface, the behavior differs from that in graph mode. Refer to the constraints in the [aclnnInplaceAddRmsNorm](docs/aclnnInplaceAddRmsNorm_en.md) interface document.
- Non-contiguous `tensors`:
  - When the operator is invoked through the operator IR (graph mode) or directly at the kernel level, all inputs and outputs are processed in contiguous ND memory layout. Non-contiguous tensor views such as transposed or sliced tensors are not supported directly and must be converted to contiguous tensors by the caller first.
  - For non-contiguous tensor support when invoked through the aclnn interface, refer to the parameter description in the [aclnnInplaceAddRmsNorm](docs/aclnnInplaceAddRmsNorm_en.md) interface document.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_inplace_add_rms_norm](examples/test_aclnn_inplace_add_rms_norm.cpp) | Invokes the InplaceAddRmsNorm operator through the [aclnnInplaceAddRmsNorm](docs/aclnnInplaceAddRmsNorm_en.md) interface. |
| GE graph mode | -  | Invokes the InplaceAddRmsNorm operator by building a graph through the [operator IR](op_graph/inplace_add_rms_norm_proto.h).         |
