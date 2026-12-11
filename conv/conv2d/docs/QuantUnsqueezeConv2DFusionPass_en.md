# QuantUnsqueezeConv2DFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:46:45.062Z pushedAt=2026-11-25T07:56:35.228Z nl=2 -->

## Fusion Pattern

This fusion rule restructures the AscendQuant+Unsqueeze+Conv2D+Squeeze+AscendDequant structure into Unsqueeze+AscendQuant+Conv2D+AscendDequant+Squeeze.

![QuantUnsqueezeConv2DFusionPass fusion diagram](../../../docs/en/figures/QuantUnsqueezeConv2DFusionPass_1.png)

## Constraints

- The input node of Conv2D must be Unsqueeze, and the input node of Unsqueeze must be AscendQuant.
- The output node of Conv2D must be Squeeze, and the output node of Squeeze must be AscendDequant.
- The AscendQuant, Unsqueeze, Conv2D, Squeeze, and AscendDequant nodes must not carry control edges.
- The input dimension of Unsqueeze must be 3.

## Applicable Products

<!-- npu="960" id3 -->
Ascend 960DT products
<!-- end id3 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 products
<!-- end id2 -->
