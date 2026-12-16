# DepthwiseDwMulFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:52:34.794Z pushedAt=2026-11-25T07:56:35.287Z nl=2 -->

## Fusion Pattern

This fusion rule converts the DepthwiseConv2DBackpropFilter convolution operator into a call to the Conv2DBackpropFilter operator, and adds Reshape and Transpose operators in sequence to the output to convert the Conv2DBackpropFilter output into the output format corresponding to DepthwiseConv2DBackpropFilter.

Before fusion:

![](../../../docs/en/figures/depthwise_dw_mul_fusion_pass_1.png)

After fusion:

![](../../../docs/en/figures/depthwise_dw_mul_fusion_pass_2.png)

## Constraints

This fusion adds Reshape and Transpose operators in sequence when the filter format is NCHW, and adds a Reshape operator when the filter format is HWCN.

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
