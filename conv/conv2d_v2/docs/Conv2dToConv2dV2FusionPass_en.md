# Conv2dToConv2dV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:47:17.742Z pushedAt=2026-11-25T07:56:35.236Z nl=2 -->

## Fusion Pattern

This fusion rule converts the Conv2d operator into the Conv2dv2 operator. The fused Conv2dv2 operator has exactly the same inputs, outputs, and attributes as the original Conv2d operator.

![Conv2dToConv2dV2FusionPass fusion diagram](../../../docs/en/figures/Conv2dToConv2dV2FusionPass_1.png)

## Constraints

The input data type supports only: Fp32, BF16, FP16, HIFloat8 (for HIFloat8, bias is Fp32).

## Applicable Products

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
