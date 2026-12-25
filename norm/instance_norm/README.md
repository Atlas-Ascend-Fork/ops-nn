# InstanceNorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：用于执行Instance Normalization（实例归一化）操作。与[BatchNorm](../batch_norm_v3/README.md)相比，InstanceNorm在每个样本的实例上进行归一化，而不是在整个批次上进行归一化，这使得该函数更适合处理图像等数据。
- 计算公式：

  $$
  y = {{x-E(x)}\over\sqrt {Var(x) + ε}} * γ + β
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 372px">
  <col style="width: 213px">
  <col style="width: 105px">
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
      <td><ul><li>表示进行InstanceNorm计算的输入数据，对应公式中的`x`。</li><li>支持空Tensor，仅支持规约轴输入为0，不支持N轴和C轴输入为0。</li><li>数据布局以输入x的数据格式为准，属性data_format不参与布局判定。</li><li>NCHW/NHWC：shape支持4D。</li><li>NCDHW/NDHWC：shape支持5D。</li><li>ND：shape支持2~8D，其中第2维固定为C轴。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td><ul><li>不支持空Tensor。</li><li>一个1D张量，表示进行InstanceNorm计算的缩放因子（权重），对应公式中的`γ`。</li><li>数据类型默认与x一致；若不一致，则显式设为FLOAT32。</li><li>shape与输入x的C轴保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>输入</td>
      <td><ul><li>不支持空Tensor。</li><li>一个1D张量，表示进行InstanceNorm计算的偏置，对应公式中的`β`。</li><li>数据类型、shape与输入gamma保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td><ul><li>为框架兼容而保留，取值"NCHW"、"NHWC"、"NCDHW"、"NDHWC"、"ND"，默认值为NDHWC。</li><li>算子不依据该属性判定数据布局，实际布局以输入x的数据格式为准。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>表示添加到方差中的值，以避免出现除以零的情况。对应公式中的`ε`。</li><li>默认值为1e-6。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td><ul><li>支持空Tensor。</li><li>表示InstanceNorm的输出结果，对应公式中的`y`。</li><li>shape、数据类型和数据格式与输入x的保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输出</td>
      <td><ul><li>不支持空Tensor。</li><li>表示InstanceNorm的均值，对应公式中的`E(x)`。</li><li>数据类型与gamma保持一致。</li><li>shape与输入x满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>（shape维度数与输入x一致，非规约轴shape大小与输入x保持一致，规约轴shape大小为1）。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>输出</td>
      <td><ul><li>不支持空Tensor。</li><li>表示InstanceNorm的方差，对应公式中的`Var(x)`。</li><li>数据类型、shape与输入mean保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

## 约束说明

- 支持空Tensor：仅规约轴可以为0，N轴（第1维）和C轴必须大于0。规约轴范围：NCHW、NCDHW、ND格式为第3维至最后一维（ND为2维时没有规约轴）；NHWC、NDHWC格式为第2维至倒数第2维。规约轴为0时输出y为空Tensor，输出mean、variance填充为NaN。
- 输入x的数据格式仅支持NCHW、NHWC、NCDHW、NDHWC、ND，其它格式在tiling阶段被拒绝。
- 维度数由输入x的数据格式决定：NCHW、NHWC为4维，NCDHW、NDHWC为5维，ND为2~8维。NCHW、NCDHW、ND格式的第2维（下标1）为通道维C，NHWC、NDHWC格式的最后一维为通道维C。
- 输出y的维度数、shape、数据格式、数据类型与输入x保持一致。
- gamma、beta为一维张量，长度等于通道数C，不支持空Tensor。
- 数据类型：gamma的数据类型与x相同或为FLOAT32；beta与gamma数据类型相同；mean、variance的数据类型与gamma相同。
- 输出mean、variance的维度数与x相同：第1维等于N，通道维等于C，其余各维为1；不支持空Tensor。
- 输出mean为规约轴上的均值，输出variance为有偏方差（除以规约轴元素个数，不做无偏修正）。内部计算以FLOAT32进行，输出转换为FLOAT16、BFLOAT16时采用就近偶数舍入，不做饱和处理；算子对次正规数输入的处理不作保证。
- 算子不校验epsilon的取值，调用方需自行保证取值合法。
- 数据布局以输入x的数据格式为准，属性data_format不参与布局判定。
- 图编译期允许用`-1`表示待确定维度、`[-2]`表示待确定秩；执行前必须具体化为满足上述约束的shape，未解析的负维在tiling阶段被拒绝。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_instance_norm](./examples/test_geir_instance_norm.cpp) | 通过[算子IR](op_graph/instance_norm_proto.h)构图方式调用InstanceNorm算子。 |
