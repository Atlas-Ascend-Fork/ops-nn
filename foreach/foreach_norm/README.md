# ForeachNorm

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 960DT系列产品</term> | √ |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：对输入张量列表的每个张量进行范数运算。
- 计算公式：
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    其中$x_i$表示输入列表中的第$i$个张量，$m_i$表示$x_i$的元素个数，$y_i$表示$x_i$对应的范数结果：

    $$
    y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{p}\right)^{\frac{1}{{p}}}
    $$

  - <term>Ascend 950PR&950DT系列产品</term>：

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    其中$x_i$表示输入列表中的第$i$个张量，$m_i$表示$x_i$的元素个数，$y_i$表示$x_i$对应的范数结果：

    - scalar = +Inf（仅 <term>Ascend 950PR&950DT系列产品</term> 支持，且scalar须为FLOAT32）：

      $$
      y_i = \max_{0 \le j < m_i}|x_{i,j}|
      $$

    - int(scalar) = 1:

      $$
      y_i = \sum_{j=0}^{m_i-1}|x_{i,j}|
      $$

    - other:

      $$
      y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{2}\right)^{\frac{1}{{2}}}
      $$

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
      <td>x</td>
      <td>输入</td>
      <td>表示进行范数运算的输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>输入</td>
      <td>表示进行范数运算的阶数，对应公式中的`p`。</td>
      <td>FLOAT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示进行范数运算的输出张量列表，对应公式中的`y`。数据类型、数据格式与入参`x`的数据类型、数据格式一致，shape size为1。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 输入`x`、输出`y`的列表长度一致，最大长度均为256个。
- 输入`scalar`按公式分派：`int(scalar) = 1`时计算L1范数，其他取值进入L2范数分支。
  - <term>Ascend 950PR&950DT系列产品</term>：`scalar`为FLOAT32且取值为`+Inf`时计算max范数；其他取值（包括`-Inf`）计算L2范数。
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：`scalar`仅支持1和2两种取值；取1计算L1范数，其他取值按L2范数计算，不支持`+Inf`的max范数分支。
- 空TensorList的支持情况如下，空TensorList不等同于列表内包含空Tensor：
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：支持空TensorList，此时`x`和`y`均为空列表。
  - <term>Ascend 950PR&950DT系列产品</term>：不支持空TensorList，`x`和`y`的列表长度范围为[1, 256]。

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：x和y的数据类型不支持BFLOAT16。

## 约束说明

- 输出不支持非连续Tensor。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_norm](examples/test_aclnn_foreach_norm.cpp) | 通过[aclnnForeachNorm](docs/aclnnForeachNorm.md)接口方式调用ForeachNorm算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_norm_proto.h)构图方式调用ForeachNorm算子。         |
