# DynamicHiF4Quant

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

- Operator function: Dynamically quantizes input tensor `x` along the specified axis (-1 or -2) to HiFloat4 with a quantization granularity of 64. Input `x` is divided into blocks of 64 elements, and three-level scaling factors Ea (E6M2), Eb (E1M0), and Ec (E1M0) are computed for each block. The operator outputs the packed HiFloat4 result `y` (S1P2 format) and the three-level scaling factor `scale`.
- Calculation formula:

  $$
  y, scale = \operatorname{HiF4Quant}(x, axis, scale\_alg)
  $$

  Here `axis` specifies the quantization axis, and `scale_alg` specifies the threshold policy for scaling factors (0 for standard thresholds and 1 for relaxed thresholds).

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
      <td>Input tensor to quantize, corresponding to x in the formula. Its rank is in [2, 7].</td>
      <td>FLOAT16, BFLOAT16</td>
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
      <td>axis</td>
      <td>Attribute</td>
      <td>Quantization axis, corresponding to axis in the formula. Only -1 or -2 (or the equivalent positive indices: rank-1 and rank-2 of x) is supported. The default is -1.</td>
      <td>INT64</td>
      <td>-</td>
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

- The rank of `x` must be in [2, 7], and its last dimension must be even.
- `axis` only supports -1 or -2 (or the equivalent positive indices: rank-1 and rank-2 of `x`). When `axis=-1`, the last dimension of `x` must be a multiple of 64. When `axis=-2`, both the second-to-last and last dimensions of `x` must be multiples of 64.
- The rank of `scale` is `rank(x)+1`, and its last dimension is fixed to 1. When `axis=-1`, `scale[-2] = x[-1] / 64`; when `axis=-2`, `scale[-3] = x[-2] / 64` and `scale[-2] = x[-1]`. All other dimensions match `x`.
- The shape of `y` must be the same as that of `x`. `scale` must be a contiguous tensor, and the data format of `y` and `scale` is ND.
- `scale_alg` only supports 0 (standard thresholds) or 1 (relaxed thresholds).
- Empty tensors are supported.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_dynamic_hi_f4_quant](examples/arch92/test_aclnn_dynamic_hi_f4_quant.cpp) | Calls the DynamicHiF4Quant operator through the [aclnnDynamicHiF4Quant](docs/aclnnDynamicHiF4Quant.md) interface. |
| Graph mode | [test_geir_dynamic_hi_f4_quant](examples/test_geir_dynamic_hi_f4_quant.cpp) | Calls the DynamicHiF4Quant operator by constructing a graph through the [operator IR](op_graph/dynamic_hi_f4_quant_proto.h). |
