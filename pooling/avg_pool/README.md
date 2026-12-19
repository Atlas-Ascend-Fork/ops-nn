# AvgPool

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|<term>Ascend 960DT系列产品</term>|√|
|<term>Ascend 950PR&950DT系列产品</term>|√|
|<term>Atlas A3系列产品</term>|√|
|<term>Atlas A2系列产品</term>|√|
|<term>Atlas 200I/500 A2推理产品</term>|×|
|<term>Atlas推理系列产品</term>|√|
|<term>Atlas训练系列产品</term>|√|

## 功能说明

- 算子功能：对输入Tensor进行窗口为$kH * kW$、步长为$sH * sW$的二维平均池化操作，其中$k$为kernelSize，表示池化窗口的大小，$s$为stride，表示池化操作的步长。
- 计算公式：
  输入input（$N,C,H,W$）、输出out（$N,C,H_{out},W_{out}$）、池化步长（$strides$）、池化窗口大小($kH,kW$)和填充算法（$padding$）的关系是

  $$
  H_{out}=\begin{cases}\lfloor \frac{H_{in}-kH}{strides[0]} \rfloor+1, & padding=VALID \\ \lceil \frac{H_{in}}{strides[0]} \rceil, & padding=SAME \end{cases}
  $$

  $$
  W_{out}=\begin{cases}\lfloor \frac{W_{in}-kW}{strides[1]} \rfloor+1, & padding=VALID \\ \lceil \frac{W_{in}}{strides[1]} \rceil, & padding=SAME \end{cases}
  $$

  $$
  out(N_i,C_i,h,w)=\frac{1}{kH*kW}\sum_{m=0}^{kH-1}\sum_{n=0}^{kW-1}input(N_i,C_i,strides[0]*h+m,strides[1]*w+n)
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 500px">
  <col style="width: 250px">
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
      <td>输入tensor，公式中的input</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出tensor，公式中的output</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>表示池化窗口大小，公式中的`kernelSize`。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>表示池化操作的步长，公式中的`stride`。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>属性</td>
      <td>表示填充算法，取值为VALID（不填充）或SAME（输出与输入尺寸一致），公式中的`padding`。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td>表示ksize、strides的数据格式，取值为NCHW或NHWC，默认为NHWC</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

无。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式接口 | [test_geir_avg_pool](examples/arch35/test_geir_avg_pool.cpp) | 通过IR [AvgPool](./op_graph/avg_pool_proto.h)构图方式调用AvgPool算子。 |
