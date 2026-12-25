# MatMulToMatmulV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:14:52.233Z pushedAt=2026-11-25T07:56:35.461Z nl=2 -->

## Fusion Pattern

This fusion converts MatMulV2/MatMul and BatchMatMulV2/BatchMatMul operators that match the graph fusion pattern into MatMulV3/BatchMatMulV3 operators.

![](../../../docs/en/figures/matmul_to_matmul_v3_fusion_pass_1.png)

## Constraints

- Data types supported for the inputs x1 and x2: FLOAT16, BFLOAT16, FLOAT32, INT8, and INT32.
- When one of x1 and x2 is INT8 and the other is FLOAT16, BFLOAT16, or FLOAT32, insert a Cast operator on the INT8 side to convert the INT8 input to the data type of the other side, and then feed the converted input into MatMulV3/BatchMatMulV3. The data type of output y is the same as that of the other side.
- When both x1 and x2 are INT32 (supported by MatMul/MatMulV2 and BatchMatMul/BatchMatMulV2, with or without INT32 bias), insert a Cast operator on the input side to convert the inputs to FLOAT32, and then feed them into MatMulV3/BatchMatMulV3; insert a Cast operator on the output side to convert the output back to INT32. The semantics align with the original canndev vector implementation (INT32 is converted to FLOAT32 for vector computation, and the result is converted back to INT32, with FLOAT32 approximation): when the absolute value of the intermediate result exceeds 2^24, low-order bits are lost, which differs from the exact INT32 matrix multiplication on the CPU side.
- Mixed data types with INT32 on only one side (such as INT32 and FLOAT32) are not fused and keep the original graph path.
- INT32 support is a version-isolated capability: it is enabled only on the platform domains supported by this fusion pass (Ascend 950PR&950DT products, Ascend 350, and Ascend 960DT products); on other products, INT32 inputs are not fused and keep the original graph path.

## Applicable Products

<!-- npu="960" id1 -->
Ascend 960DT products
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950PR&950DT products
<!-- end id2 -->
