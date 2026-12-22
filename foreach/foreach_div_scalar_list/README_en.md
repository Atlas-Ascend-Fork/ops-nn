# ForeachDivScalarList

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
| <term>Ascend 960DT products</term> | √ |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Kirin X90 processor series products</term> | √ |
|  <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: performs element-wise division between tensor list x and scalar list scalars.

- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  scalars = [{scalars_0}, {scalars_1}, ... {scalars_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \frac{x_i}{{\rm scalars}_i} (i=0,1,...n-1)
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
      <td>x</td>
      <td>Input</td>
      <td>Denotes the first input tensor list of the division operation, corresponding to `x` in the formula. The data types of all tensors in this parameter are consistent.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND, NCHW, NHWC, HWCN, NDHWC, NCDHW</td>
    </tr>
    <tr>
      <td>scalars</td>
      <td>Input</td>
      <td>Denotes the second input scalar list of the division operation, corresponding to `scalars` in the formula. The number of elements equals the number of tensors in `x`.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Denotes the output tensor list of the division operation, corresponding to `y` in the formula. The data type and data format are consistent with the data type and data format of input parameter `x`, and the shape size (number of elements) is greater than or equal to that of input parameter `x`; extra elements in a member are not written. The data types of all tensors in this parameter are consistent.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND, NCHW, NHWC, HWCN, NDHWC, NCDHW</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: the data types of x and y do not support BFLOAT16.

## Constraints

- In kernel (graph) mode, the output does not support non-contiguous tensors; the aclnn API supports non-contiguous output.
- For the aclnn API, x and out are runtime tensors with dimensions 0-8; the number of scalars equals the number of tensors in x; negative dimensions (-1/-2) are not supported. Graph mode declares support for dynamic shape/rank.
- x supports non-contiguous input; zero stride and non-zero storage offset are not part of the public support scope.
- In graph mode, the shape of each output tensor is identical to the corresponding member of `x`.
- Floating-point subnormal inputs follow the device default floating-point semantics (FTZ, treated as zero); results may differ from high-precision references.
- Each tensor member has 0-8 dimensions; invalid inputs such as members with more than 8 dimensions, `y` whose shape size is smaller than `x`, or non-contiguous output tensors are uniformly validated and rejected by tiling in graph (kernel) mode and direct operator invocation.
- The above list-length, dtype, shape, and dimension constraints return ACLNN_ERR_PARAM_INVALID (161002) on the aclnn API path; in graph (kernel) mode and direct operator invocation they are validated by tiling, returning a tiling error (equivalent to ACLNN_ERR_INNER_TILING_ERROR semantics) on failure; non-contiguous output tensors are rejected only by tiling in graph (kernel) mode and direct operator invocation (the aclnn API supports non-contiguous output).

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation  | [test_aclnn_foreach_div_scalar_list](examples/test_aclnn_foreach_div_scalar_list.cpp) | Invokes the ForeachDivScalarList operator through the [aclnnForeachDivScalarList](docs/aclnnForeachDivScalarList_en.md) interface. |
| Graph-mode invocation | -  | Invokes the ForeachDivScalarList operator through graph construction with the [operator IR](op_graph/foreach_div_scalar_list_proto.h).         |
