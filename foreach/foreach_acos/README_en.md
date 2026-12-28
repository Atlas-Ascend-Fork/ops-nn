# ForeachAcos

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>KirinX90 processor series products</term> | √ |
|  <term>Kirin9030 processor series products</term> | √ |

## Function

- Operator function: Performs element-wise arccosine computation on each tensor in the input tensor list.
- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i=cos^{-1}({x_i}) (i=0,1,...n-1)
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
      <td>Indicates the input tensor list for the arccosine computation, corresponding to `x` in the formula. The data types of all tensors in this parameter are consistent.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Indicates the output tensor list of the arccosine computation, corresponding to `y` in the formula. Its data type and data format are consistent with those of the input parameter `x`, and its shape (dimensions and the length of each dimension) is consistent with the tensor at the corresponding position of the input parameter `x`. The data types of all tensors in this parameter are consistent.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>KirinX90 processor series products</term> and <term>Kirin9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

- The number of tensors in a single tensor list in x/y cannot exceed 256.
- The number of tensors of x and y must be the same.
- The number of dimensions of a single tensor in x/y ranges from 0 to 8; an error is reported when it is exceeded.
- Empty tensors (with 0 elements) are supported.
- Non-contiguous tensors are supported.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation  | [test_aclnn_foreach_acos](examples/test_aclnn_foreach_acos.cpp) | Calls the ForeachAcos operator through the [aclnnForeachAcos](docs/aclnnForeachAcos_en.md) interface. |
| Graph mode | [test_geir_foreach_acos](examples/test_geir_foreach_acos.cpp) | Calls the ForeachAcos operator by building a graph through the [operator IR](op_graph/foreach_acos_proto.h).         |
