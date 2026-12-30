# DynamicBlockHiF4Quant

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

- 算子功能：对输入张量`x`沿-1轴和-2轴进行动态分块HiFloat4量化，基本块粒度为64。输入`x`按64个元素块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出打包存储的HiFloat4结果`y`（S1P2格式）及两个方向的缩放因子`scale1`、`scale2`。
- 计算公式：

  $$
  y, scale1, scale2 = \operatorname{HiF4BlockQuant}(x, round\_mode, scale\_alg)
  $$

  其中`round_mode`指定量化舍入模式，`scale_alg`指定缩放因子的计算阈值策略（0为标准阈值，1为放宽阈值）。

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
      <td>scale1</td>
      <td>输出</td>
      <td>沿-1轴方向的三级缩放因子输出张量，对应公式中的scale1，包含Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale2</td>
      <td>输出</td>
      <td>沿-2轴方向的三级缩放因子输出张量，对应公式中的scale2，包含Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>属性</td>
      <td>指定量化舍入模式，对应公式中的round_mode；仅支持"rint"和"trunc"，默认值为"rint"。</td>
      <td>STRING</td>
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

- `x`的维度范围为[2, 7]，-1轴和-2轴长度均需为64的倍数。
- `y`的shape需与`x`一致，`y`为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个UINT8字节。
- `scale1`的`rank`为`rank(x)+1`，`scale1.shape[:-2] = x.shape[:-1]`，`scale1.shape[-2] = x.shape[-1] / 64`，`scale1.shape[-1] = 1`。
- `scale2`的`rank`为`rank(x)+1`，`scale2.shape[:-3] = x.shape[:-2]`，`scale2.shape[-3] = x.shape[-2] / 64`，`scale2.shape[-2] = x.shape[-1]`，`scale2.shape[-1] = 1`。
- `round_mode`仅支持"rint"和"trunc"；`scale_alg`仅支持0或1。
- 支持空Tensor。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| aclnn API | [test_aclnn_dynamic_block_hi_f4_quant](examples/arch92/test_aclnn_dynamic_block_hi_f4_quant.cpp) | 通过[aclnnDynamicBlockHiF4Quant](docs/aclnnDynamicBlockHiF4Quant.md)接口调用DynamicBlockHiF4Quant算子。 |
| 图模式 | [test_geir_dynamic_block_hi_f4_quant](examples/test_geir_dynamic_block_hi_f4_quant.cpp) | 通过[算子IR](op_graph/dynamic_block_hi_f4_quant_proto.h)构图方式调用DynamicBlockHiF4Quant算子。 |
| PyTorch API | - | 通过[cann_ops_nn.dynamic_block_hi_f4_quant](docs/torchapi_dynamic_block_hi_f4_quant.md)接口调用DynamicBlockHiF4Quant算子。 |
