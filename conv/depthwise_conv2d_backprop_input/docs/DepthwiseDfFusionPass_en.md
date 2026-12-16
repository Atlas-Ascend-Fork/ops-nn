# DepthwiseDfFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:52:55.411Z pushedAt=2026-11-25T07:56:35.293Z nl=2 -->

## Fusion Pattern

This fusion rule adds Transpose and Reshape operators to the DepthwiseConv2DBackpropInput convolution operator. It converts the filter input of DepthwiseConv2DBackpropInput into the format required by Conv2DBackpropInput, and then calls the Conv2DBackpropInput operator.

Before fusion:

![](../../../docs/en/figures/depthwise_df_fusion_pass_1.png)

After fusion:

![](../../../docs/en/figures/depthwise_df_fusion_pass_2.png)

## Constraints

When the filter input format is NCHW, this fusion rule adds Transpose and Reshape operators in sequence. When the filter input format is HWCN, it adds a Reshape operator.

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
