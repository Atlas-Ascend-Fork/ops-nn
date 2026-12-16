# RmsNormGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：[RmsNorm](../rms_norm/README.md)的反向计算。用于计算RmsNorm的梯度，即在反向传播过程中计算输入张量的梯度。
- 算子公式：

  - 正向公式：

  $$
  \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  - 反向推导：

  $$
  dx_i= (dy_i * g_i - \frac{x_i}{\operatorname{Rms}(\mathbf{x})} * \operatorname{Mean}(\mathbf{y})) * \frac{1} {\operatorname{Rms}(\mathbf{x})},  \quad \text { where } \operatorname{Mean}(\mathbf{y}) = \frac{1}{n}\sum_{i=1}^n (dy_i * g_i * \frac{x_i}{\operatorname{Rms}(\mathbf{x})})
  $$

  $$
  dgamma_q=\sum_{p}(dy_{p,q} * x_{p,q} * rstd_p)
  $$

  其中`p`为非归一化维（行）下标，对同一归一化位置`q`的所有行求和；`rstd`为正向计算的均方根倒数（1/Rms(x)）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>dy</td>
      <td>输入</td>
      <td>表示反向传回的梯度，对应公式中的`dy`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>正向算子的输入，表示被标准化的数据，对应公式中的`x`。shape与入参`dy`的shape一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输入</td>
      <td>正向算子的中间计算结果，对应公式中的`Rms(x)`的倒数。以`x`的非归一化维（前几维）为基准，可在末尾删除或补充大小为1的维度，详见约束说明。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>表示标准化过程中的缩放张量，对应公式中的`g`。shape需要满足gamma_shape = x_shape\[n:\], n < x_shape.dims()。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td>表示输入`x`的梯度，对应公式中的`dx`。shape需要与输入`dy`一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dgamma</td>
      <td>输出</td>
      <td>表示`gamma`的梯度，对应公式中的`dg`。shape需要与输入`gamma`一致。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - <term>Atlas推理系列产品</term>：输入参数`dy`、`x`、`gamma`和输出`dx`的数据类型不支持BFLOAT16。

## 约束说明

- `dy`、`x`、`dx`的shape必须相同；`dgamma`的shape与`gamma`相同。
- `gamma`的维度数不能大于`x`的维度数；若`gamma`为`j`维，则`gamma`的shape必须与`x`的末尾`j`个维度完全相同，即`x`的shape为[A1,...,Ai,R1,...,Rj]时，`gamma`的shape必须为[R1,...,Rj]。
- `rstd`以`x`的非归一化维[A1,...,Ai]为基准，可在末尾删除或补充大小为1的维度。
- `dy`、`x`、`gamma`的维度数范围为1-8。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>支持图模式动态shape：输入的维度可以声明为-1、输入的维度数可以声明为-2，运行时按实际shape计算。

<term>Atlas推理系列产品</term>：归一化维[R1,...,Rj]的数据量（R1×...×Rj×单个元素字节数）必须大于等于32Bytes。

- 空Tensor说明（以下行为指通过aclnn接口调用时的表现）：
  - 若`gamma`的某一维为0，则`dx`和`dgamma`均为空Tensor，此时不执行计算，输出不写入数据；`x`的非归一化维同时含0时同理，例如`x`的shape为(0,0)、`gamma`的shape为(0,)。
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas推理系列产品</term>：不支持非归一化维含0且各归一化维均大于0的输入。
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：非归一化维含0且各归一化维均大于0时，`dy`、`x`、`rstd`和`dx`为空Tensor，`dgamma`各元素为0。例如`x`的shape为(0,16)、`gamma`的shape为(16,)时，`dgamma`有16个元素，参与求和的行数为0，每个元素均为0。

## 调用说明

| 调用方式   | 样例代码           | 说明                                        |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_rms_norm_grad](examples/test_aclnn_rms_norm_grad.cpp) | 通过[aclnnRmsNormGrad](docs/aclnnRmsNormGrad.md)接口方式调用RmsNormGrad算子。 |
| GE图模式 | [test_geir_rms_norm_grad](examples/test_geir_rms_norm_grad.cpp) | 通过[Ascend IR](docs/ascendirRmsNormGrad.md)构图方式调用RmsNormGrad算子。 |
