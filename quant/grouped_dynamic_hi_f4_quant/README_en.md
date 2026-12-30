# GroupedDynamicHiF4Quant

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | × |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: Dynamically quantizes the 2-D grouped input tensor `x` by `group_index` to HiFloat4 with a quantization granularity of 64. Input `x` is divided into blocks of 64 elements to compute three-level scaling factors Ea (E6M2), Eb (E1M0), and Ec (E1M0), and the packed HiFloat4 result `y` (S1P2 format) and three-level scaling factor `scale` are output according to the grouping structure described by `group_index`.
- Calculation formula:

  $$
  y, scale = \operatorname{GroupedHiF4Quant}(x, group\_index, scale\_alg)
  $$

  Here `group_index` describes the grouping structure, and `scale_alg` specifies the threshold policy for scaling factors (0 for standard thresholds and 1 for relaxed thresholds).

## Parameters

<table style="table-layout: fixed; width: 1200px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 300px">
    <col style="width: 100px">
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
      <td>x</td>
      <td>Input</td>
      <td>2-D grouped input tensor to quantize, corresponding to x in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>Input</td>
      <td>Group index tensor, corresponding to group_index in the formula.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Quantized HiFloat4 output tensor, corresponding to y in the formula. Its shape is the same as x, and every two 4-bit elements are packed into one UINT8 byte.</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Output</td>
      <td>Three-level scaling factor output tensor, corresponding to scale in the formula, containing Ea (E6M2), Eb (E1M0), and Ec (E1M0) scaling factors.</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>Attribute</td>
      <td>Algorithm for scaling factors, corresponding to scale_alg in the formula. Only 0 (standard thresholds) or 1 (relaxed thresholds) is supported. The default is 0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- `x` only supports 2 dimensions, and its last dimension must be even and a multiple of 64.
- `group_index` only supports 1 dimension with shape [groupNum], where `groupNum` must be greater than 0. Empty tensors are not supported for `group_index`.
- The shape of `y` must be the same as that of `x`.
- The shape of `scale` must satisfy: `scale.shape[0] = x.shape[0] / 64 + group_index.shape[0]`, `scale.shape[1] = x.shape[1]`, and `scale.shape[2] = 1`.
- `scale_alg` only supports 0 (standard thresholds) or 1 (relaxed thresholds).
- Empty tensors are supported except for `group_index`.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_grouped_dynamic_hi_f4_quant](examples/arch92/test_aclnn_grouped_dynamic_hi_f4_quant.cpp) | Calls the GroupedDynamicHiF4Quant operator through the [aclnnGroupedDynamicHiF4Quant](docs/aclnnGroupedDynamicHiF4Quant.md) interface. |
| Graph mode | [test_geir_grouped_dynamic_hi_f4_quant](examples/test_geir_grouped_dynamic_hi_f4_quant.cpp) | Calls the GroupedDynamicHiF4Quant operator by constructing a graph through the [operator IR](op_graph/grouped_dynamic_hi_f4_quant_proto.h). |
