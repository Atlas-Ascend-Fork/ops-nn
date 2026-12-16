# Conv3DBackpropInputToV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:48:32.790Z pushedAt=2026-11-25T07:56:35.251Z nl=2 -->

## Fusion Pattern

This fusion replaces the Conv3DBackpropInput operator that matches the graph fusion pattern with the Conv3DBackpropInputV2 operator. During the process, it inserts Transpose operators for the filter (DHWCN to NCDHW) and out\_backprop (NDHWC to NCDHW) that satisfy the constraints, so that Conv3DBackpropInputV2 computes in NCDHW format. It inserts a Transpose on the operator output side (NCDHW back to the original format) to keep the graph semantics unchanged. The conversion to NCDHW format hits the optimized path for NCDHW input, improving performance in this use case.

Before and after fusion:

![](../../../docs/en/figures/conv3d_backprop_input_to_v2_fusion_pass.png)

## Constraints

This fusion rule adds Transpose operators when the following conditions are satisfied:

- The format of filter is DHWCN, and the format of out\_backprop is NDHWC
- strideD, strideH, and strideW are 1, 2, and 2 respectively
- dilationD, dilationH, and dilationW are 1, 1, and 1 respectively
- groups is 1
- The shapes of the output, filter, and out\_backprop are all within the fixed whitelist

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
