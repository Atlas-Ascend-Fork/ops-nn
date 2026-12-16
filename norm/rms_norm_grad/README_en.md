# RmsNormGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     √    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: Backward computation of [RmsNorm](../rms_norm/README_en.md). It computes the gradient of RmsNorm, that is, computes the gradient of the input tensor during backpropagation.
- Operator formula:

  - Forward formula:

  $$
  \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  - Backward derivation:

  $$
  dx_i= (dy_i * g_i - \frac{x_i}{\operatorname{Rms}(\mathbf{x})} * \operatorname{Mean}(\mathbf{y})) * \frac{1} {\operatorname{Rms}(\mathbf{x})},  \quad \text { where } \operatorname{Mean}(\mathbf{y}) = \frac{1}{n}\sum_{i=1}^n (dy_i * g_i * \frac{x_i}{\operatorname{Rms}(\mathbf{x})})
  $$

  $$
  dgamma_q=\sum_{p}(dy_{p,q} * x_{p,q} * rstd_p)
  $$

  where `p` is the non-normalization (row) index and the summation runs over all rows for the same normalization position `q`; `rstd` is the reciprocal of the root mean square computed in the forward pass (1/Rms(x)).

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
      <td>dy</td>
      <td>Input</td>
      <td>Gradient passed back, corresponding to `dy` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input of the forward operator, representing the data to be normalized, corresponding to `x` in the formula. The shape is the same as the shape of the input parameter `dy`.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Input</td>
      <td>Intermediate computation result of the forward operator, corresponding to the reciprocal of `Rms(x)` in the formula. Based on the non-normalization dimensions (leading dimensions) of `x`, trailing dimensions of size 1 can be removed or appended. For details, see Constraints.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>Scaling tensor in the normalization process, corresponding to `g` in the formula. The shape must satisfy gamma_shape = x_shape\[n:\], where n < x_shape.dims().</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>Output</td>
      <td>Gradient of the input `x`, corresponding to `dx` in the formula. The shape must be the same as the input `dy`.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dgamma</td>
      <td>Output</td>
      <td>Gradient of `gamma`, corresponding to `dg` in the formula. The shape must be the same as the input `gamma`.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - <term>Atlas inference products</term>: The data types of the input parameters `dy`, `x`, and `gamma` and the output `dx` do not support BFLOAT16.

## Constraints

- The shapes of `dy`, `x`, and `dx` must be the same; the shape of `dgamma` must be the same as that of `gamma`.
- The rank of `gamma` must not exceed that of `x`. If `gamma` has rank `j`, its shape must exactly match the last `j` dimensions of `x`: when the shape of `x` is [A1,...,Ai,R1,...,Rj], the shape of `gamma` must be [R1,...,Rj].
- `rstd` is based on the non-normalization dimensions [A1,...,Ai] of `x`; trailing dimensions of size 1 can be removed or appended.
- The ranks of `dy`, `x`, and `gamma` must be in the range 1-8.
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> support dynamic shapes in graph mode: an input dimension can be declared as -1 and the input rank can be declared as -2, and the computation is performed according to the actual shapes at runtime.

<term>Atlas inference products</term>: The data volume of the normalization dimensions [R1,...,Rj] (R1×...×Rj× the number of bytes of a single element) must be greater than or equal to 32 Bytes.

- Empty tensor description (the following describes the behavior when the operator is called through the aclnn interface):
  - When the parameters satisfy the shape relationships, data types, and formats described above, a zero dimension in `gamma` makes both `dx` and `dgamma` empty tensors. No computation is performed and no output data is written. This also applies when `x` has a zero non-normalization dimension, for example, `x` of shape (0,0) and `gamma` of shape (0,).
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Atlas inference products</term>: Inputs with a zero non-normalization dimension while all normalization dimensions are positive are not supported.
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: When any non-normalization dimension is zero and all normalization dimensions are positive, `dy`, `x`, `rstd`, and `dx` are empty tensors and every element of `dgamma` is 0. For example, with `x` of shape (0, 16) and `gamma` of shape (16,), `dgamma` has 16 elements. Each is zero because the sum has no rows.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_rms_norm_grad](examples/test_aclnn_rms_norm_grad.cpp) | Invoke the RmsNormGrad operator through the [aclnnRmsNormGrad](docs/aclnnRmsNormGrad_en.md) API. |
| GE graph mode | [test_geir_rms_norm_grad](examples/test_geir_rms_norm_grad.cpp) | Invoke the RmsNormGrad operator by building a graph through the [Ascend IR](docs/ascendirRmsNormGrad_en.md). |
