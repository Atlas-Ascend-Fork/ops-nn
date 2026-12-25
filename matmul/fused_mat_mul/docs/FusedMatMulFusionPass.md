# FusedMatMulFusionPass

## 融合模式

该融合将MatMulV3/BatchMatMulV3算子与其唯一下游的Relu算子融合为FusedMatMul算子，融合后fused_op_type为"relu"，消除MatMul与Relu之间中间结果的存储与搬运。如下图所示。

![MatMulV3/BatchMatMulV3与Relu融合为FusedMatMul](../../../docs/zh/figures/fused_matmul_fusion_pass_1.png)

## 使用约束

- 不支持MatMul节点带有offset_w输入。
- x1、x2的Format仅支持ND、NCHW、NHWC、HWCN、CHWN、NDHWC、NCDHW、DHWCN、DHWNC。
- 支持的MatMul算子类型：MatMulV3、BatchMatMulV3。
- bias输入可选。
- MatMul节点输出仅连接一个Relu节点。
- 数据类型仅支持如下组合：
  - 输入输出均为FLOAT16。
  - 输入输出均为BFLOAT16。
  - 输入输出均为FLOAT32。
<!-- npu="910b,A3" id6 -->
- Atlas A2/A3系列产品下，输入输出为FLOAT16或BFLOAT16时，bias支持FLOAT32。
<!-- end id6 -->
<!-- npu="910b,A3" id5 -->
- Atlas A2/A3系列产品下，FLOAT32场景无HF32要求。
<!-- end id5 -->
<!-- npu="960,950" id4 -->
- Ascend 960DT系列产品、Ascend 950PR&950DT系列产品下，FLOAT32场景须开启HF32计算模式（MatMulV3通过opImplMode属性开启hf32，BatchMatMulV3通过enable_hf32属性开启）。
<!-- end id4 -->
- bias的shape仅支持[N]或[1, N]。
- BatchMatMulV3的x1与x2的batch维须完全一致；batch维不一致（广播）场景，仅当x1不带转置属性、x2的总batch为1、且x1各batch维与M维的乘积不超过int32最大值时支持。

## 支持的型号

<!-- npu="960" id7 -->
Ascend 960DT系列产品
<!-- end id7 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->

<!-- npu="910b" id2 -->
Atlas A2系列产品
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3系列产品
<!-- end id3 -->
