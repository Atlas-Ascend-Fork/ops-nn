# AddRmsNormCast

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：RmsNorm算子是大模型常用的归一化操作，AddRmsNormCast算子将AddRmsNorm后的Cast算子融合起来，减少搬入搬出操作。
- 计算公式：

  $$
  x_i=x1_{i}+x2_{i}
  $$

  Ascend 950PR&950DT系列产品、Ascend 960DT系列产品上，归一化结果以FLOAT32计算并输出，再转换得到低精度输出：

  $$
  y_1=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  $$
  y_2=cast(y_1)
  $$

  其他支持产品（如Ascend 910B系列）上，平方、归约等中间计算使用FLOAT32，归一化结果按输入数据类型输出：

  $$
  y_2=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  `y1`的来源随输入数据类型与路径不同：
  - FLOAT16输入：gamma乘法在FLOAT16下完成，`y1`为`y2`向FLOAT32的转换结果（`y1`=`float(y2)`）。
  - BFLOAT16输入：gamma乘法在FLOAT32下完成后按BFLOAT16舍入得到`y2`。多数路径上`y1`为`y2`向FLOAT32的转换结果（`y1`=`float(y2)`）；当每核处理单行且整行单次载入（单行路径，如A2/A3系列BFLOAT16输入）时，`y1`直接输出FLOAT32计算结果，`y2`为`y1`的BFLOAT16舍入转换（`y2`=`cast(y1)`），此时`y1`的精度高于`float(y2)`。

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
      <td>x1</td>
      <td>输入</td>
      <td>需要归一化的原始数据输入，公式中的输入`x1`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>需要归一化的原始数据输入，公式中的输入`x2`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>数据缩放因子，公式中的输入`g`。shape需要与`x1`后几维保持一致，后几维为x1需要norm的维度。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到分母中的值，以确保数值稳定，用于防止除0错误，值需要为有限值且大于等于零，对应公式中的epsilon。</li><li>默认值为1e-6。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>Ascend 950PR&950DT系列产品、Ascend 960DT系列产品上为FLOAT32归一化输出；其他产品上为`y2`向FLOAT32的转换结果（`float(y2)`），其中BFLOAT16输入的单行路径上为FLOAT32归一化结果本身（精度高于`float(y2)`）。公式中的输出`y1`。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>Ascend 950PR&950DT系列产品、Ascend 960DT系列产品上为`y1`向输入数据类型的转换结果；其他产品上为按输入数据类型输出的归一化结果（平方、归约等中间计算使用FLOAT32）。公式中的输出`y2`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输出</td>
      <td>x的标准差倒数，公式中的输出`1/Rms(x)`。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输出</td>
      <td>归一化的数据和，公式中的输出`x`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：x1、x2、gamma、y2和x的数据类型不支持BFLOAT16。

## 约束说明

- `x1`、`gamma`的维度数范围为[1, 8]，且`x1`的维度数需要大于等于`gamma`的维度数；`x2`、`y1`、`y2`、`x`的维度数需要与`x1`保持一致。
- 输出支持非连续Tensor，框架会自动完成连续化处理。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_add_rms_norm_cast](examples/test_aclnn_add_rms_norm_cast.cpp) | 通过[aclnnAddRmsNormCast](docs/aclnnAddRmsNormCast.md)接口方式调用AddRmsNormCast算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/add_rms_norm_cast_proto.h)构图方式调用AddRmsNormCast算子。         |
