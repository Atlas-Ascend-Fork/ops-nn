# DynamicMxQuant

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: along the given axis, the operator computes the quantization scale mxscale corresponding to each group of blocksize elements, divides each element of the group by mxscale, converts the result to the corresponding dst_type according to round_mode, and obtains the quantized result y. Depending on the value of scale_alg, the operator uses different algorithms for quantization.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>Data to be quantized. FLOAT input requires blocksize=32 and a quantization axis dimension of at least 32; scale_alg=3 supports only FLOAT16 or BFLOAT16.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Input</td>
      <td>Axis where the quantization occurs</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>Optional attribute</td>
      <td>Mode of the data conversion</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>Input</td>
      <td>Specifies the type of y after the data conversion</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>blocksize</td>
      <td>Input</td>
      <td>Number of elements per quantization</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>Input</td>
      <td>Computation method of mxscale</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type_max</td>
      <td>Optional attribute</td>
      <td>Upper bound used for scale calculation. Defaults to 0.0. Supports 0.0 or a value in [6.0, 12.0]. dst_type_max takes effect only when scale_alg=2. When scale_alg is 0, 1, or 3, dst_type_max must be 0.0.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_low_bound</td>
      <td>Optional attribute</td>
      <td>Lower bound for the maximum absolute value used for scale calculation. Defaults to 0.0. Must be finite and non-negative when scale_alg=1 or 3; must be 0.0 when scale_alg=0 or 2.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Corresponding result after the input x is quantized</td>
      <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>Output</td>
      <td>Scale shared by the elements in each group</td>
      <td>FLOAT8_E8M0 (scale_alg=0/1/2); FLOAT8_E4M3FN (scale_alg=3)</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The shape constraints of x and mxscale are as follows:
  - rank(mxscale) = rank(x) + 1.
  - axis_change = axis if axis >= 0 else axis + rank(x).
  - mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2.
  - mxscale.shape[-1] = 2.
  - The other dimensions are consistent with the input x.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn V1 invocation | [test_aclnn_dynamic_mx_quant](./examples/arch35/test_aclnn_dynamic_mx_quant.cpp) | Calls [aclnnDynamicMxQuant](./docs/aclnnDynamicMxQuant_en.md), which supports scale_alg=0/1. |
| aclnn V2 invocation | [test_aclnn_dynamic_mx_quant_v2](./examples/arch35/test_aclnn_dynamic_mx_quant_v2.cpp) | Calls [aclnnDynamicMxQuantV2](./docs/aclnnDynamicMxQuantV2_en.md), which supports scale_alg=0/1/2. |
| aclnn V3 invocation | [test_aclnn_dynamic_mx_quant_v3](./examples/arch35/test_aclnn_dynamic_mx_quant_v3.cpp) | Calls [aclnnDynamicMxQuantV3](./docs/aclnnDynamicMxQuantV3_en.md), which supports scale_alg=0/1/2/3. |
| Graph mode | [test_geir_dynamic_mx_quant](./examples/test_geir_dynamic_mx_quant.cpp) | Invoke the DynamicMxQuant operator by constructing a graph through the [operator IR](./op_graph/dynamic_mx_quant_proto.h). |
