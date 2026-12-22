# AvgPoolGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 960DT系列产品</term>                     |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                     |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                     |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                             |    ×     |

## 功能说明

- 接口功能：二维平均池化的反向传播，计算二维平均池化正向传播的输入梯度。

- 计算公式：
  - 对于前向平均池化输出梯度，计算原始输入的梯度：

  $$
  out\_grad(i,j) = \frac{1}{divisor} \sum_{k \in pooling\_window} input\_grad(k)
  $$

  其中divisor为池化窗口大小。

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
      <td>orig_input_shape</td>
      <td>输入</td>
      <td>原始输入的形状，描述前向AvgPool的输入维度：3维时NCHW为[C,H,W]、NHWC为[H,W,C]，4维时NCHW为[N,C,H,W]、NHWC为[N,H,W,C]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_grad</td>
      <td>输入</td>
      <td>平均池化输出的梯度张量。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>池化窗口的大小，长度为4，数值大于0。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>滑动窗口的步长，长度为4，数值大于0。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>属性</td>
      <td>填充算法类型，支持"VALID"或"SAME"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>属性</td>
      <td>数据格式，支持"NCHW"或"NHWC"。默认"NHWC"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out_grad</td>
      <td>输出</td>
      <td>输出的梯度张量，形状与orig_input_shape张量所描述的形状相同。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- **值域限制说明：**
  - orig_input_shape：必须是一维张量，长度为3或4，描述原始输入形状：3维时NCHW为[C,H,W]、NHWC为[H,W,C]，4维时NCHW为[N,C,H,W]、NHWC为[N,H,W,C]。
  - input_grad：3D或4D张量，支持FLOAT16、FLOAT、BFLOAT16类型。
  - ksize：长度为4，必须大于0；NCHW格式下需满足ksize[0]和ksize[1]为1，NHWC格式下需满足ksize[0]和ksize[3]为1。
  - strides：长度为4，必须大于0；NCHW格式下需满足strides[0]和strides[1]为1，NHWC格式下需满足strides[0]和strides[3]为1。
  - padding：只支持"VALID"或"SAME"。
  - data_format：支持"NCHW"或"NHWC"。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式接口 | [test_geir_avg_pool_grad.cpp](examples/arch35/test_geir_avg_pool_grad.cpp) | 通过IR [AvgPoolGrad](op_graph/avg_pool_grad_proto.h)构图方式调用AvgPoolGrad算子。 |
