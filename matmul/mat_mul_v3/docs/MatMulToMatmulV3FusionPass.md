# MatMulToMatmulV3FusionPass

## 融合模式

该融合将符合图融合pattern的MatMulV2/MatMul、BatchMatMulV2/BatchMatMul的算子转换为MatMulV3/BatchMatMulV3算子。

![](../../../docs/zh/figures/matmul_to_matmul_v3_fusion_pass_1.png)

## 使用约束

- 输入x1、x2支持的数据类型：FLOAT16、BFLOAT16、FLOAT32、INT8、INT32。
- 当x1、x2中一方为INT8，另一方为FLOAT16、BFLOAT16、FLOAT32时，在INT8一侧插入Cast算子，将INT8输入转换为另一侧的数据类型后再接入MatMulV3/BatchMatMulV3，输出y的数据类型与另一侧保持一致。
- 当x1、x2均为INT32（MatMul/MatMulV2与BatchMatMul/BatchMatMulV2均支持，含INT32 bias或无bias）时，在输入侧插入Cast算子转换为FLOAT32后接入MatMulV3/BatchMatMulV3，输出侧插入Cast算子转回INT32。语义对齐canndev原vector实现（INT32转FLOAT32以vector计算、结果转回INT32，FLOAT32近似）：中间结果绝对值超过2^24时丢低位，与CPU侧INT32精确矩阵乘不同。
- 单侧为INT32的混合数据类型（如INT32与FLOAT32）不融合，维持原图路径。
- INT32支持为版本隔离能力：仅在本融合pass支持的平台域（Ascend 950PR&950DT系列产品、Ascend 350、Ascend 960DT系列产品）上使能；其他产品上INT32输入不融合，维持原图路径。

## 支持的型号

<!-- npu="960" id1 -->
Ascend 960DT系列产品
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950PR&950DT系列产品
<!-- end id2 -->
