# ADepthwiseFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:51:52.127Z pushedAt=2026-11-25T07:56:35.274Z nl=2 -->

## Fusion Pattern

This fusion rule inserts a Reshape operator at the filter input of the Depthwise operator in the graph, and modifies the filter shape to adapt to it. This prepares for the subsequent insertion of a Transdata operator to ensure correct format conversion.

### Fusion Scenario 1

![ADepthwiseFusionPass fusion diagram 1](../../../docs/en/figures/ADepthwiseFusionPass_1.png)

### Fusion Scenario 2

![ADepthwiseFusionPass fusion diagram 2](../../../docs/en/figures/ADepthwiseFusionPass_2.png)

### Fusion Scenario 3

![ADepthwiseFusionPass fusion diagram 3](../../../docs/en/figures/ADepthwiseFusionPass_3.png)

## Constraints

- The filter shape of DepthwiseConv2D must be 4D.
- The filter format supports only NCHW or HWCN.
- The filter Cin must be greater than 1 (when it equals 1, the graph structure does not change).

## Applicable Products

<!-- npu="310p" id1 -->
Atlas inference products
<!-- end id1 -->

<!-- npu="310b" id2 -->
Atlas 200I/500 A2 inference products
<!-- end id2 -->

<!-- npu="910" id3 -->
Atlas training products
<!-- end id3 -->

<!-- npu="910b" id4 -->
Atlas A2 products
<!-- end id4 -->

<!-- npu="A3" id5 -->
Atlas A3 products
<!-- end id5 -->

<!-- npu="950" id6 -->
Ascend 950PR&950DT products
<!-- end id6 -->

<!-- npu="960" id7 -->
Ascend 960DT products
<!-- end id7 -->
