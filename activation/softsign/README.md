# Softsign

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：完成 Softsign 激活函数计算，对输入张量的每个元素逐元素计算 softsign 值。
- 计算公式：

  $$
  y = \frac{x}{1 + |x|}
  $$

  其中 $x$ 为输入张量，$y$ 为输出张量。对有限输入，输出值域为 $(-1, 1)$。

- 数值特性：公式天然数值稳定，分母 $1 + |x| \geq 1$，无除零风险，无需 epsilon 保护。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>公式中的输入x，任意形状张量（含0维标量）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>公式中的输出y，shape和dtype与输入x完全一致。有限输入下值域为 (-1, 1)。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- <term>Atlas推理系列产品</term>：数据类型不支持BFLOAT16。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| ---- | ---- | ---- |
| 图模式调用 | [test_geir_softsign](./examples/arch35/test_geir_softsign.cpp) | 通过[算子IR](./op_graph/softsign_proto.h)构图方式调用Softsign算子。 |
