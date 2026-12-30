# AntiHiF4Quant

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：对打包存储的HiFloat4（HiF4，S1P2格式，4-bit）张量进行反量化。输入`x`每2个HiF4元素占用1个UINT8字节；`scale`提供Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子；按`dst_type`指定的数据类型输出高精度浮点结果`y`。
- 计算公式：

  $$
  y = \operatorname{dequant}(x, scale)
  $$

  其中`dequant`使用`scale`中的三级缩放因子对打包的HiFloat4元素进行解码和缩放。

## 参数说明

<table style="table-layout: fixed; width: 1200px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 300px">
    <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待反量化的打包HiFloat4输入张量，对应公式中的x。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td>三级缩放因子张量，对应公式中的scale，包含Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反量化结果张量，对应公式中的y，shape与x一致，数据类型由dst_type指定。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>属性</td>
      <td>指定输出y的数据类型，1表示FLOAT16，27表示BFLOAT16，默认值为27。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `x`的维度范围为[2, 7]，最后一维和倒数第二维长度均需为64的倍数；非空Tensor场景下各维长度需大于0。
- `scale`的维度范围为[3, 8]，且`rank(scale) = rank(x) + 1`；非空Tensor场景下各维长度需大于0；最后一维固定为1，前`rank(x)-2`维与`x`对应维一致。PER_CHANNEL模式下`scale[-2] = x[-1] / 64`且`scale[-3] = x[-2]`；PER_HEAD模式下`scale[-2] = x[-1]`且`scale[-3] = x[-2] / 64`。
- `x`、`scale`需为连续Tensor；`y`的shape需与`x`一致，且需为连续Tensor。
- `dst_type`仅支持1（FLOAT16）和27（BFLOAT16），且`y`的数据类型需与`dst_type`对应。
- 支持空Tensor。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_anti_hif4_quant](examples/arch92/test_aclnn_anti_hif4_quant.cpp) | 通过[aclnnAntiHiF4Quant](docs/aclnnAntiHiF4Quant.md)接口调用AntiHiF4Quant算子。 |
| 图模式 | [test_geir_anti_hi_f4_quant](examples/test_geir_anti_hi_f4_quant.cpp) | 通过[算子IR](op_graph/anti_hi_f4_quant_proto.h)构图方式调用AntiHiF4Quant算子。 |
| PyTorch API | - | 通过[cann_ops_nn.anti_hi_f4_quant](docs/torchapi_anti_hi_f4_quant.md)接口调用AntiHiF4Quant算子。 |
