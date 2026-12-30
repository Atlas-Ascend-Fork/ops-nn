# GroupedDynamicHiF4Quant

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

- 算子功能：对2维分组输入张量`x`按`group_index`进行动态HiFloat4量化，量化粒度为64。输入`x`按64个元素分块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，并结合`group_index`描述的分组结构输出打包存储的HiFloat4结果`y`（S1P2格式）和三级缩放因子`scale`。
- 计算公式：

  $$
  y, scale = \operatorname{GroupedHiF4Quant}(x, group\_index, scale\_alg)
  $$

  其中`group_index`描述分组结构，`scale_alg`指定缩放因子的计算阈值策略（0为标准阈值，1为放宽阈值）。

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
      <td>待量化的2维分组输入张量，对应公式中的x。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>输入</td>
      <td>分组索引张量，对应公式中的group_index。</td>
      <td>INT32</td>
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
      <td>scale_alg</td>
      <td>属性</td>
      <td>指定缩放因子的计算算法，对应公式中的scale_alg；仅支持0（标准阈值）或1（放宽阈值），默认值为0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `x`仅支持2维，最后一维需为偶数且为64的倍数。
- `group_index`仅支持1维，shape为[groupNum]，`groupNum`需大于0，不支持空Tensor。
- `y`的shape需与`x`一致。
- `scale`的shape需满足：`scale.shape[0] = x.shape[0] / 64 + group_index.shape[0]`，`scale.shape[1] = x.shape[1]`，`scale.shape[2] = 1`。
- `scale_alg`仅支持0（标准阈值）或1（放宽阈值）。
- 支持空Tensor（`group_index`除外）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_grouped_dynamic_hi_f4_quant](examples/arch92/test_aclnn_grouped_dynamic_hi_f4_quant.cpp) | 通过[aclnnGroupedDynamicHiF4Quant](docs/aclnnGroupedDynamicHiF4Quant.md)接口调用GroupedDynamicHiF4Quant算子。 |
| 图模式 | [test_geir_grouped_dynamic_hi_f4_quant](examples/test_geir_grouped_dynamic_hi_f4_quant.cpp) | 通过[算子IR](op_graph/grouped_dynamic_hi_f4_quant_proto.h)构图方式调用GroupedDynamicHiF4Quant算子。 |
| PyTorch API | - | 通过[cann_ops_nn.grouped_dynamic_hi_f4_quant](docs/torchapi_grouped_dynamic_hi_f4_quant.md)接口调用GroupedDynamicHiF4Quant算子。 |
