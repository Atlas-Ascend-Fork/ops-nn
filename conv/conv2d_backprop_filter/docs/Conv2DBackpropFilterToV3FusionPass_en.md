# Conv2DBackpropFilterToV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:46:46.992Z pushedAt=2026-11-25T07:56:35.231Z nl=2 -->

## Fusion Pattern

This fusion changes the Conv2DBackpropFilter operator that matches the graph fusion pattern into a Conv3DBackpropFilter operator. During the process, an Unsqueeze operator is added to the input x and out\_backprop to ensure that the input dimension of Conv3DBackpropFilter is 5D. A Squeeze operator is added to the output of Conv3DBackpropFilter to ensure that the final output is 4D, which matches the output dimension of Conv2DBackpropFilter.

Before and after fusion:

![](../../../docs/en/figures/conv2d_backprop_filter_to_v3_fusion_pass.png)

## Constraints

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
