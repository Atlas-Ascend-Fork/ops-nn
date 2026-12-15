# ForeachSqrt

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

- 算子功能：对输入张量列表的每个张量进行平方根运算。
- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i =\sqrt{x_i} (i=0,1,...n-1)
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
      <td>表示进行平方根运算的输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示进行平方根运算的输出张量列表，对应公式中的`y`。该参数中所有Tensor的数据类型保持一致。数据类型和数据格式与入参`x`的数据类型和数据格式一致，shape size大于等于入参`x`中对应位置Tensor的shape size。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

- <term>Ascend 950PR&950DT系列产品</term>：`y`中每个Tensor的shape与入参`x`中对应位置Tensor的shape一致。`x`、`y`支持包含的最大Tensor个数均为256。
- 输入`x`、输出`y`的Tensor列表长度一致。空TensorList（0成员）与列表内包含空Tensor（0元素张量）含义不同，二者支持情况如下：
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：支持空TensorList，此时`x`和`y`均为空列表。
  - <term>Ascend 950PR&950DT系列产品</term>：不支持空TensorList，`x`和`y`的列表长度范围为[1, 256]。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_sqrt](examples/test_aclnn_foreach_sqrt.cpp) | 通过[aclnnForeachSqrt](docs/aclnnForeachSqrt.md)接口方式调用ForeachSqrt算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/foreach_sqrt_proto.h)构图方式调用ForeachSqrt算子。         |
