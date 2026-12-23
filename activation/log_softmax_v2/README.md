# LogsoftmaxV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：对输入张量计算LogSoftmax值。

- 计算公式：

  $$
  logsoftmax\left ( {{x}_{i}} \right )=log\left ( {\frac {{e}^{{x}_{i}}} {\sum ^{n-1}_{j=0} {{e}^{{x}_{j}}}}} \right )
  $$

  实际计算时，会使用减去输入最大值和直接计算对数差值的方式防止浮点数运算的溢出和下溢问题，保证数值计算的稳定性。

## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>logits</td>
      <td>输入</td>
      <td>待进行LogSoftmax计算的入参，公式中的x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>可选属性</td>
      <td>需要做LogSoftmax计算的轴，仅支持单轴。默认值为-1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>logsoftmax</td>
      <td>输出</td>
      <td>公式中的输出张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT32。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn调用 | [test_aclnn_log_softmax_v2.cpp](./examples/test_aclnn_log_softmax_v2.cpp) | 通过[aclnnLogSoftmax](./docs/aclnnLogSoftmax.md)接口方式调用log_softmax_v2算子。 |
| 图模式调用 | [test_geir_log_softmax_v2.cpp](./examples/test_geir_log_softmax_v2.cpp) | 通过[算子IR](./op_graph/log_softmax_v2_proto.h)构图方式调用log_softmax_v2算子。 |
