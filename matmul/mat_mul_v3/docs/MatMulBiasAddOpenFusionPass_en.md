# MatMulBiasAddOpenFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:13:09.115Z pushedAt=2026-11-25T07:56:35.444Z nl=2 -->

## Fusion Pattern

Fuses the MatMul/MatMulV2/BatchMatMul/BatchMatMulV2 operators with the BiasAdd/Add operator into the MatMul/MatMulV2/BatchMatMulV2 operator.

![](../../../docs/en/figures/matmul_bias_add_open_fusion_pass_1.png)

## Constraints

- The output of a MatMul node can connect to only one downstream operator.
- Only one-dimensional bias is supported: Of the two inputs of the Add operator, the input other than the MatMul output (that is, bias) must be one-dimensional. Multi-dimensional bias is not supported.
- The size of bias must be the same as that of the last dimension of the MatMul or MatMulV2/BatchMatMul/BatchMatMulV2 output. broadcast is not supported.
- The output dimension of MatMul/MatMulV2 is 2.
- If the input is BatchMatMul, it is converted to BatchMatMulV2 after fusion.
- If the BiasAdd/Add computation before fusion is FLOAT16, bias is added in FLOAT32 inside MatMul after fusion, improving precision.

## Applicable Products

<!-- npu="960" id1 -->

Ascend 960DT products

<!-- end id1 -->
<!-- npu="950" id2 -->

Ascend 950PR&950DT products

<!-- end id2 -->
