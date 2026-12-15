# AddRmsNormFusionGraphPass

## 融合模式

该融合将符合图融合pattern的Add算子和RmsNorm算子融合成融合算子AddRmsNorm，其中Add算子的输出作为RmsNorm算子的第一个输入。

![](../../../docs/zh/figures/add_rms_norm_fusion_graph_pass_1.png)

## 使用约束

- Add算子的输入X1和X2的shape/dtype要一致。

## 支持的型号

<!-- npu="910b" id1 -->
<term>Atlas A2系列产品</term>
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A3系列产品</term>
<!-- end id2 -->

<!-- npu="960" id3 -->
<term>Ascend 960DT系列产品</term>
<!-- end id3 -->

<!-- npu="950" id4 -->
<term>Ascend 950PR&950DT系列产品</term>
<!-- end id4 -->
