# DynamicHiF4Quant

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

- 算子功能：对输入张量`x`沿指定轴（-1或-2）进行动态HiFloat4量化，量化粒度为64。输入`x`按64个元素分块，为每个块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出打包存储的HiFloat4结果`y`（S1P2格式）和三级缩放因子`scale`。
- 计算公式：

  $$
  y, scale = \operatorname{HiF4Quant}(x, axis, scale\_alg)
  $$

  其中`axis`指定量化轴，`scale_alg`指定缩放因子的计算阈值策略（0为标准阈值，1为放宽阈值）。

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
      <td>待量化的输入张量，对应公式中的x，维度范围为[2, 7]。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化后的HiFloat4输出张量，对应公式中的y，shape与x一致，每2个4-bit元素打包为1个UINT8字节。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>三级缩放因子输出张量，对应公式中的scale，包含Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>指定量化轴，对应公式中的axis；仅支持-1或-2（或等价的正索引：x维数-1、x维数-2），默认值为-1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>属性</td>
      <td>指定缩放因子的计算算法，对应公式中的scale_alg；仅支持0（标准阈值）或1（放宽阈值），默认值为0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `x`的维度范围为[2, 7]，最后一维需为偶数。
- `axis`仅支持-1或-2（或等价的正索引：`x`的维数-1、`x`的维数-2）；`axis=-1`时，`x`的最后一维长度需为64的倍数；`axis=-2`时，`x`的倒数第二维和最后一维长度均需为64的倍数。
- `scale`的`rank`为`rank(x)+1`，最后一维固定为1；`axis=-1`时`scale[-2] = x[-1] / 64`，`axis=-2`时`scale[-3] = x[-2] / 64`且`scale[-2] = x[-1]`，其余维度与`x`一致。
- `y`的shape需与`x`一致；`scale`需为连续Tensor，`y`和`scale`的数据格式为ND。
- `scale_alg`仅支持0（标准阈值）或1（放宽阈值）。
- 支持空Tensor。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_dynamic_hi_f4_quant](examples/arch92/test_aclnn_dynamic_hi_f4_quant.cpp) | 通过[aclnnDynamicHiF4Quant](docs/aclnnDynamicHiF4Quant.md)接口调用DynamicHiF4Quant算子。 |
| 图模式 | [test_geir_dynamic_hi_f4_quant](examples/test_geir_dynamic_hi_f4_quant.cpp) | 通过[算子IR](op_graph/dynamic_hi_f4_quant_proto.h)构图方式调用DynamicHiF4Quant算子。 |
| PyTorch API | - | 通过[cann_ops_nn.dynamic_hi_f4_quant](docs/torchapi_dynamic_hi_f4_quant.md)接口调用DynamicHiF4Quant算子。 |
