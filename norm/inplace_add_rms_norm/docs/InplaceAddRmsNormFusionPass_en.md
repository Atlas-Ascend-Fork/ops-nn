# InplaceAddRmsNormFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:29:05.027Z pushedAt=2026-11-25T07:56:35.581Z nl=2 -->

## Fusion Pattern

Use case 1: Reuse the x1 input address for the y output of AddRmsNorm and the x2 input address for the x output, and convert it into the InplaceAddRmsNorm operator.

![](../../../docs/en/figures/inplace_add_rms_norm_fusion_pass_1.png)

Use case 2: When the y output of AddRmsNorm is connected to only 2 outputs and the first output is connected to a Cast operator (casting the output y from float16/bfloat16 to float32), fuse AddRmsNorm and Cast into the AddRmsNormCast operator.

![](../../../docs/en/figures/inplace_add_rms_norm_fusion_pass_2.png)

## Constraints

- General constraint: inference only, training not supported.
- When the direct predecessor node of input x1 or x2 of AddRmsNorm is of type Data, in-place fusion is not performed.
- Constraints for fusing into AddRmsNormCast:
  - Only supports input x1 as float16/bfloat16.
  - Only supports casting from float16/bfloat16 to float32.
  - The output before and after fusion must not contain rstd.

- Constraints for fusing into InplaceAddRmsNorm: For non-Ascend 950PR&950DT products, the second output of AddRmsNorm must have no successor node.

## Applicable Products

<!-- npu="910b" id1 -->
Atlas A2 products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 products
<!-- end id2 -->

<!-- npu="310p" id3 -->
Atlas inference products
<!-- end id3 -->

<!-- npu="950" id4 -->
Ascend 950PR&950DT products
<!-- end id4 -->
