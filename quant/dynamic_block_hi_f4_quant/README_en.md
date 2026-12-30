# DynamicBlockHiF4Quant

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

- Operator function: Dynamically block-quantizes input tensor `x` along the -1 and -2 axes to HiFloat4 with a base block granularity of 64. Input `x` is divided into blocks of 64 elements to compute three-level scaling factors Ea (E6M2), Eb (E1M0), and Ec (E1M0), and the packed HiFloat4 result `y` (S1P2 format) and scaling factors `scale1` and `scale2` in both directions are output.
- Calculation formula:

  $$
  y, scale1, scale2 = \operatorname{HiF4BlockQuant}(x, round\_mode, scale\_alg)
  $$

  Here `round_mode` specifies the quantization rounding mode, and `scale_alg` specifies the threshold policy for scaling factors (0 for standard thresholds and 1 for relaxed thresholds).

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
      <td>scale1</td>
      <td>Output</td>
      <td>Three-level scaling factor output tensor along the -1 axis, corresponding to scale1 in the formula, containing Ea (E6M2), Eb (E1M0), and Ec (E1M0) scaling factors.</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale2</td>
      <td>Output</td>
      <td>Three-level scaling factor output tensor along the -2 axis, corresponding to scale2 in the formula, containing Ea (E6M2), Eb (E1M0), and Ec (E1M0) scaling factors.</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>Attribute</td>
      <td>Quantization rounding mode, corresponding to round_mode in the formula. Only "rint" and "trunc" are supported. The default is "rint".</td>
      <td>STRING</td>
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

- The rank of `x` must be in [2, 7], and both the -1 and -2 axis lengths must be multiples of 64.
- The shape of `y` must be the same as that of `x`. `y` is in HIFLOAT4 format (S1P2), and every two 4-bit elements are packed into one UINT8 byte.
- The rank of `scale1` is `rank(x)+1`, with `scale1.shape[:-2] = x.shape[:-1]`, `scale1.shape[-2] = x.shape[-1] / 64`, and `scale1.shape[-1] = 1`.
- The rank of `scale2` is `rank(x)+1`, with `scale2.shape[:-3] = x.shape[:-2]`, `scale2.shape[-3] = x.shape[-2] / 64`, `scale2.shape[-2] = x.shape[-1]`, and `scale2.shape[-1] = 1`.
- `round_mode` only supports "rint" and "trunc", and `scale_alg` only supports 0 or 1.
- Empty tensors are supported.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_dynamic_block_hi_f4_quant](examples/arch92/test_aclnn_dynamic_block_hi_f4_quant.cpp) | Calls the DynamicBlockHiF4Quant operator through the [aclnnDynamicBlockHiF4Quant](docs/aclnnDynamicBlockHiF4Quant.md) interface. |
| Graph mode | [test_geir_dynamic_block_hi_f4_quant](examples/test_geir_dynamic_block_hi_f4_quant.cpp) | Calls the DynamicBlockHiF4Quant operator by constructing a graph through the [operator IR](op_graph/dynamic_block_hi_f4_quant_proto.h). |
