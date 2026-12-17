# GatherToGatherV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:58:10.759Z pushedAt=2026-11-25T07:56:35.353Z nl=2 -->

## Fusion Pattern

This fusion changes a Gather operator that matches the graph fusion pattern to a GatherV2 operator.

![](../../../docs/en/figures/gather_to_gather_v2_fusion_pass_1.png)

## Constraints

This fusion rule cannot be disabled.

## Applicable Products

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
