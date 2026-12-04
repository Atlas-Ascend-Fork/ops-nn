# MatMulToMatmulV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-10-12T17:00:43.382Z pushedAt=2026-10-13T01:47:29.746Z -->

## Fusion Pattern

This fusion converts MatMulV2/MatMul and BatchMatMulV2/BatchMatMul operators that match the graph fusion pattern into MatMulV3/BatchMatMulV3 operators.

![](../../../docs/en/figures/MatMulToMatmulV3FusionPass_1.png)

## Constraints

- Data types supported for the inputs x1 and x2: FLOAT16, BFLOAT16, FLOAT32, INT8, and INT32.
- When one of x1 and x2 is INT8 and the other is FLOAT16, BFLOAT16, or FLOAT32, insert a Cast operator on the INT8 side to convert the INT8 input to the data type of the other side, and then feed the converted input into MatMulV3/BatchMatMulV3. The data type of output y is the same as that of the other side.
- When both x1 and x2 are INT32 (supported for MatMul/MatMulV2 and BatchMatMul/BatchMatMulV2, with an INT32 bias or no bias), Cast operators are inserted on the input side to convert the inputs to FLOAT32 before feeding them into MatMulV3/BatchMatMulV3, and a Cast operator is inserted on the output side to convert the result back to INT32. This is aligned with the semantics of the original canndev vector implementation (int32 is converted to fp32 for vector computation and the result is converted back to int32, fp32-approximate): low bits are lost when the absolute value of an intermediate result exceeds 2^24, which differs from exact INT32 matmul on the CPU.
- Mixed data types with INT32 on one side only (for example, INT32 and FLOAT32) are not fused; the original graph is kept.
- INT32 support is version-isolated: it is enabled only on the platform domain supported by this fusion pass (Ascend 950PR&950DT, 350, and 960 series); on other products, INT32 inputs are not fused and the original graph is kept.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
