# BatchMatMulTransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:07:47.286Z pushedAt=2026-11-25T07:56:35.411Z nl=2 -->

## Fusion Pattern

This fusion absorbs the Transpose operator that swaps only the last two dimensions on the MatMul input side into the MatMul operator: the Transpose node is deleted, and the transpose attribute of the corresponding MatMul input is flipped (BatchMatMul/BatchMatMulV2 flips adj_x1/adj_x2, and MatMul/MatMulV2 flips transpose_x1/transpose_x2).

![](../../../docs/en/figures/batch_matmul_transpose_fusion_pass_1.png)

## Constraints

- Transpose1 and Transpose2 can both exist, or only one of them can exist.
- The Transpose type includes only Transpose.
- The Transpose node swaps only the last two dimensions of the input. For example, if the input shape of the Transpose node is [B,M,K], its output shape is [B,K,M].
- The MatMul type includes BatchMatMul/BatchMatMulV2/MatMul/MatMulV2.
- The input dtype of the MatMul node supports only FLOAT16, FLOAT32, and BFLOAT16.

## Applicable Products

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950PR&950DT products
<!-- end id2 -->
