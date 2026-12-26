# FusedBiasLeakyRelu

## Applicable Products

| Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>    |     √    |
|  <term>Atlas training products</term>    |     √    |

## Description

- Description: adds the bias to the input tensor x and then applies the LeakyReLU activation function with a scale factor.
- Formula:

  $$
  FusedBiasLeakyRelu(x, bias) =
  \begin{cases}
  (x + bias) \ast scale, \quad x + bias \geq 0\\
  (x + bias) \ast negative\_slope \ast scale, \quad x + bias < 0
  \end{cases}
  $$

## Parameters

<table style="table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 160px">
<col style="width: 160px">
<col style="width: 520px">
<col style="width: 260px">
<col style="width: 200px">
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
    <td>Represents the input data tensor of FusedBiasLeakyRelu, that is, x in the formula. Supports empty tensors.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>bias</td>
    <td>Input</td>
    <td>Represents the bias tensor. Its shape must be identical to that of x.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>Represents the output tensor of FusedBiasLeakyRelu, that is, y in the formula. Its shape and data type are the same as those of x.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>negative_slope</td>
    <td>Optional attribute</td>
    <td>Slope coefficient of the negative half-axis of LeakyReLU. A float optional attribute whose default value is 0.2.</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
    <tr>
    <td>scale</td>
    <td>Optional attribute</td>
    <td>Scale factor. A float optional attribute whose default value is 1.414213562373 (that is, √2).</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
</tbody>
</table>

## Constraints

- The data types (dtypes) of x, bias, and y must be consistent.
- The shapes of x and bias must be identical in each dimension. The shape of y is the same as x. Broadcasting is not supported.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Graph-mode (GEIR) invocation | [test_geir_fused_bias_leaky_relu](./examples/arch35/test_geir_fused_bias_leaky_relu.cpp) | Invokes the FusedBiasLeakyRelu operator in GE IR graph mode (REG_OP registration) through the [operator IR](./op_graph/fused_bias_leaky_relu_proto.h). |
| Graph-mode (GEIR) dynamic shape invocation | [test_geir_fused_bias_leaky_relu_dynamic](./examples/arch35/test_geir_fused_bias_leaky_relu_dynamic.cpp) | Invokes the FusedBiasLeakyRelu operator in GE IR graph mode (REG_OP registration) through the [operator IR](./op_graph/fused_bias_leaky_relu_proto.h), covering the two dynamic scenarios: -1 unknown dimension and -2 unknown rank. |
