# ZZMatMulTOQBMMV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:15:47.910Z pushedAt=2026-11-25T07:56:35.467Z nl=2 -->

## Fusion Pattern

This fusion converts the MatMul/MatMulV2/MatMulV3 and BatchMatMul/BatchMatMulV2/BatchMatMulV3 operators into the QuantBatchMatmulV3 operator, and inserts a constant with a scale of 1.0 as the scale input. The bias input, transpose attribute, and data type of output y remain unchanged.

![Schematic diagram before and after MatMul-to-QuantBatchMatmulV3 fusion](../../../docs/en/figures/zz_matmul_to_qbmmv3_fusion_pass_1.png)

## Constraints

- MatMul types include MatMul, MatMulV2, MatMulV3, BatchMatMul, BatchMatMulV2, and BatchMatMulV3.
- The input supports the HIFLOAT8 data type.
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: INT8 input with INT32 output is supported.
<!-- end id1 -->

## Applicable Products

<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>
<!-- end id2 -->

<!-- npu="960" id3 -->
- <term>Ascend 960DT products</term>
<!-- end id3 -->
