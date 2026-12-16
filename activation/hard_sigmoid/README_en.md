# HardSigmoid

English | [简体中文](./README.md)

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

## Function

HardSigmoid applies the following formula to each element $x$ of the input tensor `self`. The output has the same shape as the input.

$$
\operatorname{HardSigmoid}(x) = \operatorname{clip}(\alpha x + \beta,\, 0,\, 1)
$$

The ACLNN interfaces use fixed coefficients $\alpha = 1/6$ and $\beta = 1/2$. GE graphs use the same defaults and accept custom `alpha` and `beta` attributes. With the default coefficients, HardSigmoid has the following piecewise form.

$$
\operatorname{HardSigmoid}(x) =
\begin{cases}
1, & x > 3 \\
0, & x \le -3 \\
\dfrac{x}{6} + \dfrac{1}{2}, & -3 < x \le 3
\end{cases}
$$

For `INT32` input, the output values are truncated toward zero and converted to `INT32`.

## Parameters

<table style="table-layout: fixed; width: 800px">
  <colgroup>
    <col style="width: 110px">
    <col style="width: 130px">
    <col style="width: 300px">
    <col style="width: 180px">
    <col style="width: 80px">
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
      <td><code>self</code></td>
      <td>Input</td>
      <td>Input tensor with up to 8 dimensions. Empty tensors are supported.</td>
      <td>FLOAT, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td><code>out</code></td>
      <td>Output</td>
      <td>Output tensor with the same data type and shape as <code>self</code>. Empty tensors are supported.</td>
      <td>FLOAT, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td><code>alpha</code></td>
      <td>Attribute</td>
      <td>Optional GE attribute for the slope α. The default is 1/6.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td><code>beta</code></td>
      <td>Attribute</td>
      <td>Optional GE attribute for the offset β. The default is 1/2.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

<term>Atlas training products</term> support `FLOAT`, `FLOAT16`, and `INT32`.

## Constraints

- Input tensors can have rank 0 through 8, including scalars.
- GE graphs support dynamic shapes. A dimension of `-1` denotes an unknown size. A shape of `{-2}` denotes an unknown rank, which is determined at runtime.

## Invocation Description

| Interface | Example | Description |
| --- | --- | --- |
| [aclnnHardsigmoid](docs/aclnnHardsigmoid&aclnnInplaceHardsigmoid_en.md) | [C++ example](examples/test_aclnn_hard_sigmoid.cpp) | Writes the result to the output tensor. |
| [aclnnInplaceHardsigmoid](docs/aclnnHardsigmoid&aclnnInplaceHardsigmoid_en.md) | [C++ example](examples/test_aclnn_inplace_hard_sigmoid.cpp) | Updates the input tensor in place. |
| GE graph | [Graph example](examples/arch35/test_geir_hard_sigmoid.cpp) | Accepts `alpha` and `beta` at graph construction. |
