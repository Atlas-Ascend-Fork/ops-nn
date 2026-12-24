# DeformableConv2dPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:51:44.743Z pushedAt=2026-11-25T07:56:35.271Z nl=2 -->

## Fusion Pattern

This fusion rule splits the DeformableConv2D operator into a DeformableOffset operator and a Conv2D operator.

![DeformableConv2dPass fusion diagram](../../../docs/en/figures/DeformableConv2dPass_1.png)

## Constraints

- The number of inputs of the DeformableConv2D operator can only be 3 (without bias) or 4 (with bias).
- The filter format supports only HWCN or NCHW, and the filter dimension is 4D. The H/W (ksize) of the filter cannot be a dynamic shape.
- The original shape dimension of fmap and output must be 4D.
- The strides attribute dimension must be 4.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
