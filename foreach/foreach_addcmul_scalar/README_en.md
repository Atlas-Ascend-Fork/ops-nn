# ForeachAddcmulScalar

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:---|:---:|
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |
| <term>Kirin X90 processor series products</term> | √ |
| <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: First perform element-wise multiplication on tensor list x2 and tensor list x3, then multiply the result by tensor scalar, and finally perform element-wise addition between the computed result and tensor list x1.
- Formula:

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}], x3 = [{x3_0}, {x3_1}, ... {x3_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = x1_{i} + {\rm scalar} \times x2_{i} \times x3_{i} (i=0,1,...n-1)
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
      <td>First input tensor list of the addition in the mixed operation, corresponding to `x1` in the formula. All tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Second input tensor list of the multiplication in the mixed operation, corresponding to `x2` in the formula. The data type, data format, and shape are the same as those of input parameter `x1`, and all tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x3</td>
      <td>Input</td>
      <td>Third input tensor list of the multiplication in the mixed operation, corresponding to `x3` in the formula. The data type, data format, and shape are the same as those of input parameter `x1`, and all tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>Input</td>
      <td>First input tensor of the multiplication in the mixed operation, corresponding to `scalar` in the formula. The number of elements is 1.</td>
      <td>FLOAT32, FLOAT16, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor list of the mixed operation, corresponding to `y` in the formula. The data type and data format are the same as those of input parameter `x1`; V1 requires the shape to be the same as that of `x1`, and V2 requires the shape size to be greater than or equal to that of `x1`. All tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - When the data type of `x1` is FLOAT32, FLOAT16, or INT32, the data type of `scalar` is the same as that of `x1`.
  - When the data type of `x1` is BFLOAT16, the supported data type of `scalar` is FLOAT32.
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
  - When the data type of `x1` is FLOAT32 or INT32, the data type of `scalar` is the same as that of `x1`.
  - When the data type of `x1` is BFLOAT16, the supported data type of `scalar` is FLOAT32.
  - When the data type of `x1` is FLOAT16, the supported data type of `scalar` is FLOAT16; if a FLOAT32 scalar is required, use aclnnForeachAddcmulScalarV2.

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

- In kernel (graph) mode, the output does not support non-contiguous tensors; the aclnn API supports non-contiguous output.
- For the aclnn API, x1, x2, x3, and out are runtime tensors with dimensions 0-8; negative dimensions (-1/-2) are not supported. Graph mode declares support for dynamic shape/rank.
- The lists x1, x2, x3, and y must contain at least 1 tensor.
- In kernel (graph) mode, each tensor has at most 8 dimensions.
- NaN/±Inf/-0.0/subnormal inputs are not specially handled and follow IEEE 754 semantics; finite extreme inputs may produce ±Inf/NaN from intermediate overflow or 0×inf; the computation is evaluated as (x2×x3)×scalar + x1 and is not guaranteed to be bitwise identical to other association orders.
- Empty tensor members: on aclnnForeachAddcmulScalar (V1), x1, x2, x3, and out support empty tensor members (0 elements); aclnnForeachAddcmulScalarV2 does not support empty tensors.
- The above length, dtype, and shape constraints, as well as the empty-tensor constraint of aclnnForeachAddcmulScalarV2, return ACLNN_ERR_PARAM_INVALID (161002) on the aclnn API path; in graph (kernel) mode and direct operator invocation they are validated by tiling, returning a tiling error (equivalent to ACLNN_ERR_INNER_TILING_ERROR semantics) on failure.

## Invocation Description

| Invocation method | Sample code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_addcmul_scalar](examples/test_aclnn_foreach_addcmul_scalar.cpp) | Invoke the ForeachAddcmulScalar operator through the [aclnnForeachAddcmulScalar](docs/aclnnForeachAddcmulScalar_en.md) API. |
| aclnn API  | [test_aclnn_foreach_addcmul_scalar_v2](examples/test_aclnn_foreach_addcmul_scalar_v2.cpp) | Invoke the ForeachAddcmulScalar operator through the [aclnnForeachAddcmulScalarV2](docs/aclnnForeachAddcmulScalarV2_en.md) API. |
| Graph mode | -  | Invoke the ForeachAddcmulScalar operator through graph construction using the [operator IR](op_graph/foreach_addcmul_scalar_proto.h).         |
