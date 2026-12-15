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

  <!-- npu="A3,910b,310p" id5 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas inference products</term>:

  Constraints for fusing into InplaceAddRmsNorm: The second output of AddRmsNorm must have no successor node.
  <!-- end id5 -->

## Applicable Products

<!-- npu="910b" id1 -->
<term>Atlas A2 products</term>
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A3 products</term>
<!-- end id2 -->

<!-- npu="310p" id3 -->
<term>Atlas inference products</term>
<!-- end id3 -->

<!-- npu="960" id4 -->
<term>Ascend 960DT products</term>
<!-- end id4 -->

<!-- npu="950" id6 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id6 -->
