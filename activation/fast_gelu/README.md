# FastGelu

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：
  对输入张量执行快速高斯误差线性单元（FastGelu）计算，输出计算结果。
- 计算公式：

 $$ FastGelu(x_i) = \frac {x_i} {1 + e^{-1.702 x_i}} $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>self</td>
      <td>输入</td>
      <td>输入张量，公式中的x_i。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>输出张量，公式中的FastGelu(x_i)。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- self与out的数据类型、shape必须一致。
- 维度支持0-8维。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_fast_gelu](examples/test_aclnn_fast_gelu.cpp) | 通过[aclnnFastGelu](docs/aclnnFastGelu.md)接口方式调用fast_gelu算子。 |
| 图模式 | [test_geir_fast_gelu](examples/test_geir_fast_gelu.cpp) | 通过[算子IR](op_graph/fast_gelu_proto.h)构图方式调用FastGelu算子。 |
