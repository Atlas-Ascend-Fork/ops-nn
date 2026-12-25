# BatchNorm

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

- 算子功能：对一个批次的数据做批量归一化处理，归一化之后生成的数据的统计结果为0均值、1标准差。

- 计算公式：

  $$
  y = \frac{(x - E(x))}{\sqrt{Var(x) + ε}} * γ + β
  $$
  E(x)表示均值，Var(x)表示方差，均需要在算子内部计算得到；ε表示一个极小的浮点数，防止分母为0的情况。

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
      <td>
      <ul><li>进行批量归一化的输入张量，对应公式中的`x`。不支持空Tensor，每一维必须大于0。</li><li>维度数由数据格式决定：NHWC为4维，NCDHW、NDHWC为5维，NCHW、ND至少2维。</li><li>NCHW、NCDHW、ND格式的第2维（下标1）为通道维C，NHWC、NDHWC格式的最后一维为通道维C。</li></ul>
      </td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td>
      <ul><li>进行批量归一化的权重，对应公式中的`γ`。</li><li>一个1D张量，shape与输入x的维度C相同，如果输入x是ND格式，shape与输入x的第2维度相同。</li></ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td><ul><li>进行批量归一化的偏置值，对应公式中的`β`。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>可选输入</td>
      <td><ul><li>训练场景：训练期间动量更新前的均值，为可选输入；推理场景：推理期间使用的均值，为必选输入，对应公式中的`E(x)`。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>可选输入</td>
      <td><ul><li>训练场景：训练期间动量更新前的方差，为可选输入；推理场景：推理期间使用的方差，为必选输入，对应公式中的`Var(x)`。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到方差中的小值以避免除以零，对应公式中的`ε`。</li><li>默认值为1e-4f。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td><ul><li>为框架兼容而保留，取值"NHWC"、"NCHW"、"NDHWC"、"NCDHW"，默认值为"NHWC"。</li><li>算子不依据该属性判定数据布局，实际布局以输入x的数据格式为准。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>可选属性</td>
      <td><ul><li>标记是否训练场景，true表示训练场景，false表示推理场景。</li><li>默认值为true。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>exponential_avg_factor</td>
      <td>可选属性</td>
      <td><ul><li>训练期间用于更新动量平均值的因子。</li><li>与1.0的相对误差在1e-6以内时按1.0处理，即不使用输入mean和variance做动量更新。</li><li>默认值为1.0f。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td><ul><li>表示批量归一化后的输出结果，对应公式中的`y`。</li><li>数据类型、数据格式、shape与输入x保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>batch_mean</td>
      <td>输出</td>
      <td><ul><li>训练模式：当前批次的均值；当exponential_avg_factor不近似等于1.0（见属性说明）且同时提供了mean和variance时，为动量更新后的均值：exponential_avg_factor×当前批次的均值 + (1−exponential_avg_factor)×输入mean。推理模式：等于输入mean。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_variance</td>
      <td>输出</td>
      <td><ul><li>训练模式：当前批次的方差，按无偏估计计算（有偏方差乘以R/(R−1)，R为每个通道的元素个数）；当exponential_avg_factor不近似等于1.0（见属性说明）且同时提供了mean和variance时，为动量更新后的方差：exponential_avg_factor×当前批次的无偏方差 + (1−exponential_avg_factor)×输入variance。推理模式：等于输入variance。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_1</td>
      <td>输出</td>
      <td><ul><li>为梯度计算预留。训练模式：当前批次的均值（未经动量更新；未做动量更新时与输出batch_mean相同），推理模式：等于输入mean。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_2</td>
      <td>输出</td>
      <td><ul><li>为梯度计算预留。训练模式：保存inv_var：(1/sqrt(epsilon + variance))，其中variance为当前批次的有偏方差（未做R/(R−1)修正），用于反向梯度计算中重用，推理模式：等于输入variance。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_3</td>
      <td>输出</td>
      <td><ul><li>一个只包含一个元素的一维张量，仅出于与TensorFlow兼容的目的而存在，数据无意义。</li><li>shape为[1]。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 不支持空Tensor：输入x的每一维必须大于0。
- 输入x的数据格式仅支持NCHW、NHWC、NCDHW、NDHWC、ND，其它格式在tiling阶段被拒绝。
- 维度数由输入x的数据格式决定：NHWC为4维，NCDHW、NDHWC为5维，NCHW、ND至少2维。NCHW、NCDHW、ND格式的第2维（下标1）为通道维C，NHWC、NDHWC格式的最后一维为通道维C。
- 输出y的维度数、shape、数据格式、数据类型与输入x保持一致。
- scale、offset、mean、variance以及输出batch_mean、batch_variance、reserve_space_1、reserve_space_2为一维张量，长度等于通道数C；reserve_space_3为一维张量，长度固定为1。
- 数据类型：x、y支持FLOAT32、FLOAT16、BFLOAT16，其余输入输出仅支持FLOAT32。
- 推理场景（is_training=false）下mean、variance为必选输入；训练场景下为可选输入，只提供其中一个时另一个不生效，且exponential_avg_factor按1.0处理；exponential_avg_factor与1.0的相对误差在1e-6以内时同样按1.0处理。
- 算子不校验epsilon、exponential_avg_factor的取值，建议调用方保证epsilon不小于0、exponential_avg_factor大于0且不大于1。
- 数据布局以输入x的数据格式为准，属性data_format不参与布局判定。
- 图编译期允许用`-1`表示待确定维度、`[-2]`表示待确定秩；执行前必须具体化为满足上述约束的shape，未解析的负维在tiling阶段被拒绝。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_batch_norm](./examples/test_geir_batch_norm.cpp) | 通过[算子IR](./op_graph/batch_norm_proto.h)构图方式调用BatchNorm算子。 |
