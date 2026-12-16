# Conv2DTransposeToV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:47:18.585Z pushedAt=2026-11-25T07:56:35.239Z nl=2 -->

## Fusion Pattern

This fusion converts the Conv2DTranspose operator that matches the graph fusion pattern into a Conv3DTranspose operator. During the process, Unsqueeze operators are added to the input filter and x to ensure that the input dimension of Conv3DTranspose is 5D. A Squeeze operator is added to the output of Conv3DTranspose to ensure that the final output is 4D, which matches the output dimension of Conv2DTranspose.

Before and after fusion:

![](../../../docs/en/figures/conv2d_transpose_to_v2_fusion_pass.png)

## Constraints

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
