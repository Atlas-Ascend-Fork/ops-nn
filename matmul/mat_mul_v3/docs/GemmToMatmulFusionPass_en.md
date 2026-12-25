# GemmToMatmulFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:12:47.096Z pushedAt=2026-11-25T07:56:35.442Z nl=2 -->

## Fusion Pattern

Since the Gemm API has no single-operator implementation, this fusion splits Gemm operators that match the graph fusion pattern into combinations of matmul, mul, and add operators.

![](../../../docs/en/figures/gemm_to_matmul_fusion_pass_1.png)

## Constraints

- The dtypes of inputs a and b support FLOAT16, FLOAT32, and INT32 (INT32 does not support dynamic shapes).
- The dtype of output c supports FLOAT16, FLOAT32, and INT32.
- Special use case: inputs a and b are INT8, and the output is FLOAT32.
- This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950PR&950DT products
<!-- end id2 -->
