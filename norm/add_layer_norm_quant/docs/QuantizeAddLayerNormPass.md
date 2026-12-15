# QuantizeAddLayerNormPass

## 融合模式

场景1：将算子AddLayerNorm的输出y所连接的两个Quantize算子或两个AscendQuantV2算子融合掉，融合成新算子DuaQuantizeAddLayerNorm。

![quantize_add_layer_norm_pass_1](../../../docs/zh/figures/quantize_add_layer_norm_pass_1.png)

场景2：将算子AddLayerNorm的输出y所连接的1个AscendQuant或AscendQuantV2算子节点融合掉，融合成新算子QuantizeAddLayerNorm：

![quantize_add_layer_norm_pass_2](../../../docs/zh/figures/quantize_add_layer_norm_pass_2.png)

<!-- npu="950,960" id6 -->
场景3：在<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>平台下，将AddLayerNorm算子和其后面链接的1个或2个Quantize或AscendQuantV2算子融合为AddLayerNormQuant算子

![quantize_add_layer_norm_pass_3](../../../docs/zh/figures/quantize_add_layer_norm_pass_3.png)

![quantize_add_layer_norm_pass_4](../../../docs/zh/figures/quantize_add_layer_norm_pass_4.png)
<!-- end id6 -->

## 使用约束

  <!-- npu="950,960" id5 -->
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>场景下
  - 量化节点须为Quantize或AscendQuantV2。支持单路量化或双路量化，双路量化时，须两个量化的节点类型一致。量化类型仅支持INT8。
  - AddLayerNorm的输入参数x1的数据类型为BFLOAT16、FLOAT16、FLOAT32。其他输入参数的数据类型须与x1保持一致。AddLayerNorm输出无mean或rstd。
  - 当量化节点为Quantize时，其输入参数x的数据类型须与AddLayerNorm的输入参数x1的数据类型一致。其输入参数scale的数据类型须为FLOAT32或与AddLayerNorm的输入参数x1的数据类型一致。
  <!-- end id5 -->

<!-- npu="A3,910b" id4 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>场景下
  - AddLayerNorm的输入参数个数至少为5，且参数bias必须存在。
  - 融合为DuaQuantizeAddLayerNorm算子的场景，AddLayerNorm节点后须连接两个量化节点，AddLayerNorm的输入参数x1的数据类型须为BFLOAT16，且须尾轴32B对齐。
  - 融合为QuantizeAddLayerNorm算子的场景，AddLayerNorm节点后须连接单个量化节点，当量化节点为AscendQuant时，AddLayerNorm的输入参数x1的数据类型须不为FLOAT32，且尾轴须32B对齐。
  <!-- end id4 -->

## 支持的型号

<!-- npu="910b" id1 -->
<term>Atlas A2系列产品</term>
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A3系列产品</term>
<!-- end id2 -->

<!-- npu="950" id3 -->
<term>Ascend 950PR&950DT系列产品</term>
<!-- end id3 -->

<!-- npu="960" id7 -->
<term>Ascend 960DT系列产品</term>
<!-- end id7 -->
