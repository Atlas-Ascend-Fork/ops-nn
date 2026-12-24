# DepthwiseToConv2dFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:52:23.551Z pushedAt=2026-11-25T07:56:35.281Z nl=2 -->

## Fusion Pattern

This fusion rule converts the DepthwiseConv2D operator into a Conv2D operator.

![DepthwiseToConv2dFusionPass fusion diagram](../../../docs/en/figures/DepthwiseToConv2dFusionPass_1.png)

## Constraints

- The original shape of input must be 4D.
- The format of input only supports NCHW or NHWC.
- The channel count of input cannot be -1 (unknown).
<!-- npu="950,960,A3,910b" id4 -->
- Dynamic shape support depends on the model:
  <!-- npu="960" id8 -->
  - Ascend 960DT products: both static and dynamic shape scenarios are supported.
  <!-- end id8 -->
  <!-- npu="950" id5 -->
  - Ascend 950PR&950DT products: both static and dynamic shape scenarios are supported.
  <!-- end id5 -->
  <!-- npu="910b" id6 -->
  - Atlas A2 products: only supports the scenario where input has a dynamic shape, and the channel dimension of input must be a known value.
  <!-- end id6 -->
  <!-- npu="A3" id7 -->
  - Atlas A3 products: only supports the scenario where input has a dynamic shape, and the channel dimension of input must be a known value.
  <!-- end id7 -->
<!-- end id4 -->

## Applicable Products

<!-- npu="910b" id2 -->
Atlas A2 products
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3 products
<!-- end id3 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id9 -->
Ascend 960DT products
<!-- end id9 -->
