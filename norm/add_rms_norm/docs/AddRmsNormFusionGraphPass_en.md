# AddRmsNormFusionGraphPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:23:45.368Z pushedAt=2026-11-25T07:56:35.541Z nl=2 -->

## Fusion Pattern

This fusion fuses the Add operator and the RmsNorm operator that match the graph fusion pattern into the fused operator AddRmsNorm, where the output of the Add operator serves as the first input of the RmsNorm operator.

![](../../../docs/en/figures/add_rms_norm_fusion_graph_pass_1.png)

## Constraints

- The shape and dtype of the Add operator inputs X1 and X2 must be the same.
- Only the ND format is supported.

## Applicable Products

<!-- npu="910b" id1 -->
Atlas A2 products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 products
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR&950DT products
<!-- end id3 -->
