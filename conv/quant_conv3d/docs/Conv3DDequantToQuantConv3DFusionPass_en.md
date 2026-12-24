# Conv3DDequantToQuantConv3DFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:53:08.367Z pushedAt=2026-11-25T07:56:35.296Z nl=2 -->

## Fusion Pattern

This fusion rule fuses Conv3d + AscendDequant into QuantConv3d.

![Conv3D and AscendDequant fused into QuantConv3D](../../../docs/en/figures/Conv3DDequantToQuantConv3DFusionPass_1.png)

## Constraints

- Only supports Conv3d with int8 input and int32 output Dtype.
- Only supports Conv3d with NCDHW or NDHWC input and output Format.
- Only supports single-output Conv3d.
- The relu_flag and sqrt_mode of AscendDequant must be false.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
