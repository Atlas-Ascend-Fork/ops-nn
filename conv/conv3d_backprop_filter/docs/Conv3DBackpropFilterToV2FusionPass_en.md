# Conv3DBackpropFilterToV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:47:52.071Z pushedAt=2026-11-25T07:56:35.246Z nl=2 -->

## Fusion Pattern

This fusion changes the Conv3DBackpropFilter operator that matches the graph fusion pattern to the Conv3DBackpropFilterV2 operator. During the process, a Transpose operator is added to the output that satisfies the constraint condition.

Before and after fusion:

![](../../../docs/en/figures/conv3d_backprop_filter_to_v2_fusion_pass.png)

## Constraints

- This fusion rule adds a Transpose operator to the output whose format is NDHWC/DHWCN and whose shape is known when the following conditions are satisfied:
  - When Din equals 1, Din\*Cout\*Cin is not greater than the number of cores /2\*32\*32.
  - When Din is greater than 1, Din\*Cout\*Cin is not greater than the number of cores \*32\*32\*4.
- This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
