# FusedBiasLeakyRelu

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：对输入张量x加上偏置bias后，应用带缩放因子的LeakyReLU激活函数。
- 计算公式：

  $$
  FusedBiasLeakyRelu(x, bias) =
  \begin{cases}
  (x + bias) \ast scale, \quad x + bias \geq 0\\
  (x + bias) \ast negative\_slope \ast scale, \quad x + bias < 0
  \end{cases}
  $$

## 参数说明

<table style="table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 160px">
<col style="width: 160px">
<col style="width: 520px">
<col style="width: 260px">
<col style="width: 200px">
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
    <td>表示FusedBiasLeakyRelu的输入数据张量，即公式中的x。支持空Tensor。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>bias</td>
    <td>输入</td>
    <td>表示偏置张量，shape与x完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>表示FusedBiasLeakyRelu的输出张量，即公式中的y。shape和数据类型与x相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>negative_slope</td>
    <td>可选属性</td>
    <td>LeakyReLU负半轴斜率系数。float类型可选属性，默认值0.2。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
    <tr>
    <td>scale</td>
    <td>可选属性</td>
    <td>缩放因子。float类型可选属性，默认值1.414213562373（即√2）。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
</tbody>
</table>

## 约束说明

- x、bias、y三者的数据类型（dtype）必须一致。
- x和bias的shape必须逐维完全相同，y的shape与x相同，不支持广播。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式(GEIR)调用 | [test_geir_fused_bias_leaky_relu](./examples/arch35/test_geir_fused_bias_leaky_relu.cpp) | 通过[算子IR](./op_graph/fused_bias_leaky_relu_proto.h)以GE IR图模式（REG_OP注册）调用FusedBiasLeakyRelu算子。 |
| 图模式(GEIR)动态shape调用 | [test_geir_fused_bias_leaky_relu_dynamic](./examples/arch35/test_geir_fused_bias_leaky_relu_dynamic.cpp) | 通过[算子IR](./op_graph/fused_bias_leaky_relu_proto.h)以GE IR图模式（REG_OP注册）调用FusedBiasLeakyRelu算子，覆盖-1未知维与-2未知rank两类动态场景。 |
