# InplaceAddRmsNormFusionPass

## 融合模式

场景一：将AddRmsNorm的y输出地址复用x1输入地址，x输出地址复用x2输入地址，转换为InplaceAddRmsNorm算子。

![](../../../docs/zh/figures/inplace_add_rms_norm_fusion_pass_1.png)

场景二：当识别到AddRmsNorm的y输出仅接了2个输出且第一个输出接Cast算子（将输出y从FLOAT16/BFLOAT16 Cast到FLOAT32），将AddRmsNorm和Cast融合为AddRmsNormCast算子。

![](../../../docs/zh/figures/inplace_add_rms_norm_fusion_pass_2.png)

## 使用约束

- 通用约束：仅限推理场景，不支持训练场景。
- 当AddRmsNorm的输入x1或x2的直接前驱节点类型为Data时，不进行原地融合。
- 融合成AddRmsNormCast约束：
  - 仅支持输入x1为FLOAT16/BFLOAT16。
  - 仅支持cast从FLOAT16/BFLOAT16转FLOAT32。
  - 融合前后的输出中都不能包含rstd。

  <!-- npu="A3,910b,310p" id5 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>：

  融合成InplaceAddRmsNorm约束：AddRmsNorm的第二个输出须无后继节点。
  <!-- end id5 -->

## 支持的型号

<!-- npu="910b" id1 -->
<term>Atlas A2系列产品</term>
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A3系列产品</term>
<!-- end id2 -->

<!-- npu="310p" id3 -->
<term>Atlas推理系列产品</term>
<!-- end id3 -->

<!-- npu="960" id4 -->
<term>Ascend 960DT系列产品</term>
<!-- end id4 -->

<!-- npu="950" id6 -->
<term>Ascend 950PR&950DT系列产品</term>
<!-- end id6 -->
