# DequantSwigluQuant

English | [简体中文](./README.md)

## Applicable Products

| Product             |  Support  |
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

- Operator function: Adds dequant and quant operations before and after the SiLU (Sigmoid Linear Unit, also known as Swish) gated linear unit activation function to implement the DequantSwigluQuant computation of x.
- Version evolution: Compared with [aclnnDequantSwigluQuant](./docs/aclnnDequantSwigluQuant_en.md), [aclnnDequantSwigluQuantV2](./docs/aclnnDequantSwigluQuantV2_en.md) adds the `dst_type`, `round_mode`, `activate_dim`, `swiglu_mode`, `clamp_limit`, `glu_alpha`, and `glu_bias` attributes to support output data type selection, rounding mode selection, split axis selection, and SwiGLU variants. Use the V2 interface when these capabilities are required.
- Formula when swiglu_mode is 0:

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  swigluOut_i = SwiGLU(dequantOut_i)=SiLU(A_i)*B_i
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  Here, A<sub>i</sub> represents the first half of dequantOut<sub>i</sub>, and B<sub>i</sub> represents the second half of dequantOut<sub>i</sub>.

- Formula when swiglu_mode is 1:

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clamp\_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(glu\_alpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + glu\_bias)
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  Here, x\_glu represents the even-index part of dequantOut<sub>i</sub>, and x\_linear represents the odd-index part of dequantOut<sub>i</sub>.

- Formula when swiglu_mode is 2:

  The computation logic is the same as when swiglu_mode is 1 (both are the GPT-OSS variant SwiGLU, using clamp_limit, glu_alpha, and glu_bias):

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clamp\_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(glu\_alpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + glu\_bias)
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  The difference from swiglu_mode 1 lies in how x\_glu and x\_linear are split: when swiglu_mode is 2, x\_glu represents the first half of dequantOut<sub>i</sub>, and x\_linear represents the second half of dequantOut<sub>i</sub> (the same split method as when swiglu_mode is 0); when swiglu_mode is 1, the split interleaves even and odd indices.

- Formula when swiglu_mode is 3:

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  gate = dequantOut_i[:, :H/2]
  $$

  $$
  up = dequantOut_i[:, H/2:]
  $$

  $$
  gate = SiLU(gate) = gate * sigmoid(gate)
  $$

  $$
  gate = gate.clamp(max=clamp\_limit)
  $$

  $$
  up = up.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  swigluOut_i = gate * up
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  Here, gate represents the first half of dequantOut<sub>i</sub>, and up represents the second half of dequantOut<sub>i</sub> (the same split method as when swiglu_mode is 0). swiglu_mode 3 uses the SiLU activation function (consistent with swiglu_mode 0) and the clamp limiting mechanism (using clamp_limit), but does not use the glu_alpha and glu_bias parameters.

## Parameters

<table style="undefined;table-layout: fixed; width: 951px"><colgroup>
  <col style="width: 221px">
  <col style="width: 144px">
  <col style="width: 213px">
  <col style="width: 257px">
  <col style="width: 116px">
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
      <td>Input data to be processed, x in the formula. The input cannot contain ±inf or nan.</td>
      <td>FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>weight_scale</td>
      <td>Optional input</td>
      <td>Dequantization scale of the weight, weight_scale in the formula. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>activation_scale</td>
      <td>Optional input</td>
      <td>Dequantization scale of the activation function. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>bias</td>
      <td>Optional input</td>
      <td>The bias of Matmul, bias in the formula. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>quant_scale</td>
      <td>Optional input</td>
      <td>Quantization scale, quant_scale in the formula. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>quant_offset</td>
      <td>Optional input</td>
      <td>Quantization offset. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>FLOAT</td>
      <td>ND</td>
     </tr>
      <tr>
      <td>group_index</td>
      <td>Optional input</td>
      <td>The group_index required for MoE grouping. By default, this input is not provided. The input cannot contain ±inf or nan.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>activate_left</td>
      <td>Optional attribute</td>
      <td>Specifies whether to perform the SwiGLU activation on the left half of the input. The value is true or false. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quant_mode</td>
      <td>Optional attribute</td>
      <td>Indicates whether dynamic or static quantization is used. The value is "dynamic" or "static". The default value is "static".</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
     <tr>
      <td>dst_type</td>
      <td>Optional attribute</td>
      <td>Specifies the data type of output y. Values are 2 (INT8), 34 (HIFLOAT8), 35 (FLOAT8_E5M2), 36 (FLOAT8_E4M3FN), 40 (FLOAT4_E2M1), and 41 (FLOAT4_E1M2). The default value is 2.</td>
      <td>INT64</td>
      <td>-</td>
     </tr>
     <tr>
      <td>round_mode</td>
      <td>Optional attribute</td>
      <td>Specifies the rounding mode for output y. Values are "rint", "round", "floor", "ceil", and "trunc". The default value is "rint".</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
      <tr>
      <td>activate_dim</td>
      <td>Optional attribute</td>
      <td>Specifies the split axis for the SiLU computation. The value range is [-xDim, xDim - 1], where xDim is the rank of input x. The default value is -1.</td>
      <td>INT64</td>
      <td>-</td>
     </tr>
       <tr>
      <td>swiglu_mode</td>
      <td>Optional attribute</td>
      <td>Specifies the SwiGLU computation mode. Values are 0/1/2/3: 0 is traditional SwiGLU; 1 is variant SwiGLU (even-odd chunking); 2 is variant SwiGLU (contiguous first-half/second-half chunking); 3 is variant SwiGLU (contiguous first-half/second-half chunking, with Clamp after SiLU). The default value is 0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
      <tr>
      <td>clamp_limit</td>
      <td>Optional attribute</td>
      <td>Specifies the threshold value used by the variant SwiGLU. The default value is 7.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>glu_alpha</td>
      <td>Optional attribute</td>
      <td>Specifies the parameter used by the variant SwiGLU. The default value is 1.702.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>glu_bias</td>
      <td>Optional attribute</td>
      <td>Specifies the bias parameter used by the variant SwiGLU. The default value is 1.0.</td>
      <td>FLOAT</td>
      <td>-</td>
     </tr>
       <tr>
      <td>y</td>
      <td>Output</td>
      <td>Quantized output result.</td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Output</td>
      <td>Quantization scale produced by dynamic quantization. It is not computed in static mode.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT products</term>:
  - Input `group_index`: The data types INT32 and INT64 are supported.
  - Output `y`: The data types INT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2, and HIFLOAT8 are supported.
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - Input `group_index`: Only INT64 is supported.
  - Output `y`: Only INT8 is supported.
- <term>KirinX90 processor series products</term>, <term>Kirin9030 processor series products</term>:
  - Input `x`: The data type does not support BFLOAT16.
  - Input `bias`: The data type does not support BFLOAT16.
  - Input `quant_scale`: The data type does not support FLOAT16.
  - Input `group_index`: The data type does not support INT32.
  - Output `y`: The data type does not support HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, or FLOAT4_E1M2.

## Constraints

- Input `x` does not support empty tensors (tensors containing zero elements or zero-length dimensions) or `rank = 0` scalar inputs. The rank of `x` must be at least 2.
- Output `y` has the same rank as input `x`, and the dimension corresponding to `activate_dim` is halved. Output `scale` has one fewer dimension than input `x`, and its shape is the shape of output `y` with the last dimension removed.
- Dynamic shapes are supported: unknown dimensions (-1) are propagated to the corresponding dimensions of outputs `y` and `scale`. With dynamic rank (-2), output `y` keeps the same dynamic rank as input `x`.
- The supported values of `round_mode` depend on `dst_type`: only "rint" is supported when `dst_type` is 2, 35, or 36; "rint", "round", "floor", "ceil", and "trunc" are supported when `dst_type` is 40 or 41; only "round" is supported when `dst_type` is 34.

- <term>Ascend 950PR&950DT products</term>:
  - The dimension of input `x` corresponding to `activate_dim` must be a multiple of 2.
  - When the data type of input `x` is INT32, `weight_scale` cannot be empty. Otherwise, `weight_scale` cannot be provided and must be a null pointer.
  - When the data type of input `x` is not INT32, `activation_scale` cannot be provided and must be a null pointer.
  - When the data type of input `x` is not INT32, `bias` cannot be provided and must be a null pointer.
  - When the data type of output `y` is FLOAT4_E2M1 or FLOAT4_E1M2, the last dimension of `y` must be a multiple of 2.
  - When `activate_dim` is not the last dimension of `x`, the last dimension of output `y` cannot exceed 5120.
  - `quant_mode` supports "static" and "dynamic": when `quant_mode` is "static", `quant_scale` is required and `quant_offset` can be provided; when `quant_mode` is "dynamic", `quant_offset` must be a null pointer.
  - `swiglu_mode` supports 0/1/2/3. The variant SwiGLU uses `clamp_limit`; when `swiglu_mode` is 1 or 2, it also uses `glu_alpha` and `glu_bias`.

- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - The four parameters `swiglu_mode`, `clamp_limit`, `glu_alpha`, and `glu_bias` are used for the GPT-OSS variant SwiGLU.
  - The last dimension of `x` must be a multiple of 2.
  - The shape constraints of `quant_scale` and `quant_offset` depend on `group_index` and `quant_mode` (H is half of the last dimension of `x`, that is, the last dimension of `y`):
    - When `group_index` is a null pointer, `quant_scale` can be a null pointer. Otherwise, it must contain 1 or H elements, with no restriction on its rank. When `quant_mode` is "static" and `quant_scale` is not a null pointer, `quant_offset` is required and follows the same element-count rule as `quant_scale`. When `quant_mode` is "dynamic", `quant_offset` must be a null pointer.
    - When `group_index` is not a null pointer and `quant_mode` is "static", `quant_scale` and `quant_offset` are required, and their shapes are [groupNum] or [groupNum, H], where groupNum is the first dimension of `group_index`.
    - When `group_index` is not a null pointer and `quant_mode` is "dynamic", `quant_scale` can be a null pointer. Otherwise, its shape is [H] or [1, H] when groupNum is 1, or [groupNum, H] when groupNum is greater than 1. `quant_offset` must be a null pointer.
  - `activate_dim` supports only -1.
  - The memory size of input tensors supported by the operator has an upper limit. Validation formula: weight_scale tensor memory size + bias tensor memory size + quant_scale tensor memory size + quant_offset tensor memory size + (activation_scale tensor memory size + scale tensor memory size) / 40 + x tensor last-dimension H memory size * 10 < 192KB.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn invocation | [test_aclnn_dequant_swiglu_quant](./examples/test_aclnn_dequant_swiglu_quant.cpp) | Calls the DequantSwigluQuant operator through the [aclnnDequantSwigluQuant](./docs/aclnnDequantSwigluQuant_en.md) interface.    |
| aclnn invocation | [test_aclnn_dequant_swiglu_quant_v2](./examples/test_aclnn_dequant_swiglu_quant_v2.cpp) | Calls the DequantSwigluQuant operator through the [aclnnDequantSwigluQuantV2](./docs/aclnnDequantSwigluQuantV2_en.md) interface.    |
| Graph-mode invocation | -   | Calls the DequantSwigluQuant operator by building a graph through the [operator IR](./op_graph/dequant_swiglu_quant_proto.h). |
