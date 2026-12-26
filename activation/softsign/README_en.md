# Softsign

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Description

- Operator function: completes the Softsign activation function computation, computing the softsign value elementwise for each element of the input tensor.
- Formula:

  $$
  y = \frac{x}{1 + |x|}
  $$

  In the formula, $x$ is the input tensor, and $y$ is the output tensor. For finite inputs, the output value range is $(-1, 1)$.

- Numerical properties: the formula is naturally numerically stable. The denominator $1 + |x| \geq 1$, there is no division-by-zero risk, and no epsilon protection is needed.

## Parameters

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>The input x in the formula, a tensor of any shape (including 0-dimensional scalars).</td>
    <td>FLOAT, FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>The output y in the formula, with a shape and dtype exactly matching input x. The value range is (-1, 1) for finite inputs.</td>
    <td>FLOAT, FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

- <term>Atlas inference products</term>: BFLOAT16 is not supported.

## Invocation Description

| Invocation method | Invocation sample | Description |
| ---- | ---- | ---- |
| Graph-mode invocation | [test_geir_softsign](./examples/arch35/test_geir_softsign.cpp) | Calls the Softsign operator by building the graph through the [operator IR](./op_graph/softsign_proto.h). |
