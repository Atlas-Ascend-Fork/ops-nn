# LogsoftmaxGrad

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

- 算子功能：完成[LogSoftmax](../log_softmax_v2/README.md)的反向传播。

- 计算公式：对于LogSoftmax函数的求导，可以使用以下公式：
  grad（上一层输出梯度）、x（LogSoftmax正向输出）的关系可表示如下，其中sum表示沿axis指定维度求和：

  $$
  y = grad - sum(grad) \cdot exp(x)
  $$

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
      <td>grad</td>
      <td>输入</td>
      <td>反向传播的梯度值，即上一层的输出梯度。公式中的grad。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>LogSoftmax正向输出值，公式中的x。数据类型和shape与grad一致。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>可选属性</td>
      <td>需要做LogSoftmax反向传播的轴，仅支持单轴。默认值为-1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反向传播计算得到的梯度值，公式中的y。数据类型和shape与grad一致。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT32。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn调用 | [test_aclnn_log_softmax_grad.cpp](./examples/test_aclnn_log_softmax_grad.cpp) | 通过[aclnnLogSoftmaxBackward](./docs/aclnnLogSoftmaxBackward.md)接口方式调用log_softmax_grad算子。 |
