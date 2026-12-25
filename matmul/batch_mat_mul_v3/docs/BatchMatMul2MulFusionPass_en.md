# BatchMatMul2MulFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:07:19.307Z pushedAt=2026-11-25T07:56:35.404Z nl=2 -->

## Fusion Pattern

Some MatMul/MatMulv2/MatMulV3/BatchMatmul/BatchMatMulV2/BatchMatMulV3 operators with k=1 in a network deliver poor performance. This graph fusion converts MatMul/MatMulv2/MatMulV3/BatchMatmul/BatchMatMulV2/BatchMatMulV3 to mul to resolve the performance issue.

>[!NOTE]Note
>Ascend 950PR&950DT products and Ascend 960DT products fuse only MatMul/MatMulv2/MatMulV3 nodes, not BatchMatmul/BatchMatMulV2/BatchMatMulV3 nodes.

![](../../../docs/en/figures/batch_matmul_2_mul_fusion_pass_1.png)

If the corresponding adj of an input is true, insert a reshape operator before the input.

![](../../../docs/en/figures/batch_matmul_2_mul_fusion_pass_2.png)

## Constraints

- Applicable only to static use cases. Inputs do not contain bias.
- DType must meet the following conditions:
  - Both input and output are Float32.
  - Both input and output are Float16 or BFloat16.

## Applicable Products

<!-- npu="910b" id1 -->
Atlas A2 products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 products
<!-- end id2 -->

<!-- npu="960" id3 -->
Ascend 960DT products
<!-- end id3 -->
<!-- npu="950" id4 -->
Ascend 950PR&950DT products
<!-- end id4 -->
