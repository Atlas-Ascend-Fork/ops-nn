# AntiHiF4Quant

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

- Operator function: Dequantizes a packed HiFloat4 (HiF4, S1P2 format, 4-bit) tensor. Every two HiF4 elements of input `x` occupy one UINT8 byte. `scale` provides three-level scaling factors Ea (E6M2), Eb (E1M0), and Ec (E1M0). The operator outputs a high-precision floating-point result `y` according to the data type specified by `dst_type`.
- Calculation formula:

  $$
  y = \operatorname{dequant}(x, scale)
  $$

  Here `dequant` decodes and scales the packed HiFloat4 elements using the three-level scaling factors in `scale`.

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
      <td>Packed HiFloat4 input tensor to dequantize, corresponding to x in the formula.</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Input</td>
      <td>Three-level scaling factor tensor, corresponding to scale in the formula, containing Ea (E6M2), Eb (E1M0), and Ec (E1M0) scaling factors.</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Dequantized result tensor, corresponding to y in the formula. Its shape is the same as x, and its data type is specified by dst_type.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>Attribute</td>
      <td>Data type of output y. 1 indicates FLOAT16, 27 indicates BFLOAT16, and the default is 27.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- `x` must have a rank in the range [2, 7], and both the last and second-to-last dimensions must be multiples of 64; for non-empty tensors, all dimensions must be greater than 0.
- `scale` must have a rank in the range [3, 8] with `rank(scale) = rank(x) + 1`; for non-empty tensors, all dimensions must be greater than 0. Its last dimension is fixed to 1, and its first `rank(x)-2` dimensions match the corresponding dimensions of `x`. In PER_CHANNEL mode, `scale[-2] = x[-1] / 64` and `scale[-3] = x[-2]`. In PER_HEAD mode, `scale[-2] = x[-1]` and `scale[-3] = x[-2] / 64`.
- `x` and `scale` must be contiguous tensors. The shape of `y` must be the same as that of `x`, and `y` must be contiguous.
- `dst_type` only supports 1 (FLOAT16) and 27 (BFLOAT16), and the data type of `y` must match `dst_type`.
- Empty tensors are supported.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_anti_hif4_quant](examples/arch92/test_aclnn_anti_hif4_quant.cpp) | Calls the AntiHiF4Quant operator through the [aclnnAntiHiF4Quant](docs/aclnnAntiHiF4Quant.md) interface. |
| Graph mode | [test_geir_anti_hi_f4_quant](examples/test_geir_anti_hi_f4_quant.cpp) | Calls the AntiHiF4Quant operator by constructing a graph through the [operator IR](op_graph/anti_hi_f4_quant_proto.h). |
