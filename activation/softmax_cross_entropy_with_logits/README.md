# SoftmaxCrossEntropyWithLogits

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

- 接口功能：计算softmax和cross entropy的交叉熵损失，并给出对输入logits的反向梯度。
- 计算公式：

  $$
  \text{loss} = - \sum_i y_i \cdot \log(\text{softmax}(x_i))
  $$

  $$
  \text{backprop} = \text{softmax}(x_i) - y_i
  $$

  其中，$x_i$对应输入的features，$y_i$对应输入的labels。

- 空输入场景：features为空Tensor（元素个数为0）时，不执行计算并返回成功。其中shape为[N, 0]且N大于0时，loss的N个元素均置为0，backprop为空Tensor；N为0时loss与backprop均为空Tensor。

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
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
    <td>features</td>
    <td>输入</td>
    <td>表示模型的输出logits，公式中x_i。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>labels</td>
    <td>输入</td>
    <td>表示输入的labels，公式中y_i。</td>
    <td>数据类型与features一致</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>loss</td>
    <td>输出</td>
    <td>表示softmax和cross entropy的交叉熵损失，公式中loss。</td>
    <td>数据类型与features一致</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprop</td>
    <td>输出</td>
    <td>表示输入logits的反向梯度，公式中backprop。</td>
    <td>数据类型与features一致</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 实际可执行的数据类型为FLOAT、FLOAT16、BFLOAT16，实际可执行的输入维度为2维（[N, C]）。
- <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：数据类型仅支持FLOAT、FLOAT16，不支持BFLOAT16。

## 调用说明

| 调用方式   | 样例代码            | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_softmax_cross_entropy_with_logits](examples/test_aclnn_softmax_cross_entropy_with_logits.cpp) | 通过[aclnnSoftmaxCrossEntropyWithLogits](docs/aclnnSoftmaxCrossEntropyWithLogits.md)接口方式调用SoftmaxCrossEntropyWithLogits算子。|
| GE图模式 | - | 通过[算子IR](op_graph/softmax_cross_entropy_with_logits_proto.h)构图方式调用SoftmaxCrossEntropyWithLogits算子，其中GE为Graph Engine（图引擎）。|
