# Conv3DTransposeToV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:48:00.981Z pushedAt=2026-11-25T07:56:35.248Z nl=2 -->

## Fusion Pattern

This fusion changes the Conv3DTranspose operator that matches the graph fusion pattern to the Conv3DTransposeV2 operator. During the process, a Transpose operator is added to the filter that satisfies the constraints.

Before and after fusion:

![](../../../docs/en/figures/conv3d_transpose_to_v2_fusion_pass.png)

## Constraints

This fusion rule adds a Transpose operator to the filter whose format is NCDHW and whose shape is known when the following conditions are satisfied.

- groups=1.
- The data type of the filter is float32 or float16.
- The product of the D, H, and W dimensions of the filter is greater than 1.
- The C dimension of the filter is greater than the product of the H and W dimensions of the filter, and the C dimension of the filter is equal to 16 or not less than 32.
- When the C dimension of the filter is greater than the N dimension, the value of the C dimension is less than 1.5 times the N dimension. When the N dimension of the filter is greater than the C dimension, the value of the N dimension is less than 1.5 times the C dimension.

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
