# AddRmsNormCast

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Kirin X90 processor series products</term> | √ |
|  <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: the RmsNorm operator is a common normalization operation for large models. The AddRmsNormCast operator fuses the Cast operator after AddRmsNorm, reducing data copy-in and copy-out operations.
- Formula:

  $$
  x_i=x1_{i}+x2_{i}
  $$

  On Ascend 950PR/Ascend 950DT and Ascend 960DT series products, the normalization result is computed and output in FLOAT32, and then cast to the low-precision output:

  $$
  y_1=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  $$
  y_2=cast(y_1)
  $$

  On other supported products (such as the Ascend 910B series), intermediate computations such as squaring and reduction use FLOAT32, and the normalization result is output in the input dtype:

  $$
  y_2=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  The source of `y1` depends on the input dtype and code path:
  - FLOAT16 input: the gamma multiplication is performed in FLOAT16, and `y1` is `y2` cast to FLOAT32 (`y1`=`float(y2)`).
  - BFLOAT16 input: the gamma multiplication is performed in FLOAT32 and the result is rounded to BFLOAT16 as `y2`. On most paths, `y1` is `y2` cast to FLOAT32 (`y1`=`float(y2)`); on the single-row path (each core processes one row that fits in UB at once, for example BFLOAT16 input on the A2/A3 series), `y1` directly outputs the FLOAT32 result and `y2` is the BFLOAT16 rounded cast of `y1` (`y2`=`cast(y1)`), in which case `y1` keeps higher precision than `float(y2)`.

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
      <td>x1</td>
      <td>Input</td>
      <td>The raw data input to be normalized, the input `x1` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>The raw data input to be normalized, the input `x2` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>The data scaling factor, the input `g` in the formula. The shape must be consistent with the last several dimensions of `x1`, which are the dimensions of x1 that need norm.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>The value added to the denominator to ensure numerical stability and prevent division-by-zero errors. It must be a finite value greater than or equal to zero, corresponding to epsilon in the formula.</li><li>The default value is 1e-6.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>Output</td>
      <td>On Ascend 950PR/Ascend 950DT and Ascend 960DT series products, this is the FLOAT32 normalization output; on other products, this is `y2` cast to FLOAT32 (`float(y2)`), except that on the single-row path with BFLOAT16 input this is the FLOAT32 normalization result itself (higher precision than `float(y2)`). The output `y1` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>Output</td>
      <td>On Ascend 950PR/Ascend 950DT and Ascend 960DT series products, this is `y1` cast to the input dtype; on other products, this is the normalization result output in the input dtype (intermediate computations such as squaring and reduction use FLOAT32). The output `y2` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Output</td>
      <td>The reciprocal of the standard deviation of x, the output `1/Rms(x)` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Output</td>
      <td>The sum of the data for normalization, the output `x` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- For <term>Kirin X90 processor series products</term> and <term>Kirin 9030 processor series products</term>, the data types of x1, x2, gamma, y2, and x do not support BFLOAT16.

## Constraints

- The number of dimensions of `x1` and `gamma` must be in the range [1, 8], and the number of dimensions of `x1` must be greater than or equal to that of `gamma`. The numbers of dimensions of `x2`, `y1`, `y2` and `x` must be the same as that of `x1`.
- The output supports non-contiguous tensors, and the framework automatically completes the contiguous conversion.

## Invocation Description

| Invocation method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_add_rms_norm_cast](examples/test_aclnn_add_rms_norm_cast.cpp) | Invokes the AddRmsNormCast operator through the [aclnnAddRmsNormCast](docs/aclnnAddRmsNormCast_en.md) API. |
| GE graph mode | -  | Invokes the AddRmsNormCast operator through graph construction using the [operator IR](op_graph/add_rms_norm_cast_proto.h).         |
