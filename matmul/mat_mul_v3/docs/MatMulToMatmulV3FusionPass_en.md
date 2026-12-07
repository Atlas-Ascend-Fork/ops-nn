# MatMulToMatmulV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:14:52.233Z pushedAt=2026-11-25T07:56:35.461Z nl=2 -->

## Fusion Pattern

This fusion converts MatMulV2/MatMul and BatchMatMulV2/BatchMatMul operators that match the graph fusion pattern into MatMulV3/BatchMatMulV3 operators.

![](../../../docs/en/figures/matmul_to_matmul_v3_fusion_pass_1.png)

## Constraints

- Data types supported for the inputs x1 and x2: FLOAT16, BFLOAT16, FLOAT32, INT8, and INT32.
- When one of x1 and x2 is INT8 and the other is FLOAT16, BFLOAT16, or FLOAT32, insert a Cast operator on the INT8 side to convert the INT8 input to the data type of the other side, and then feed the converted input into MatMulV3/BatchMatMulV3. The data type of output y is the same as that of the other side.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
