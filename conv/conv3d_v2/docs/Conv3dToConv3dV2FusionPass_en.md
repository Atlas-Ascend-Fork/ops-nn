# Conv3dToConv3dV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:49:28.633Z pushedAt=2026-11-25T07:56:35.253Z nl=2 -->

## Fusion Pattern

This fusion rule converts the Conv3d operator into the Conv3dV2 operator. The fused Conv3dV2 operator has exactly the same input, output, and attributes as the original Conv3d operator.

![Conv3dToConv3dV2FusionPass fusion diagram](../../../docs/en/figures/Conv3dToConv3dV2FusionPass_1.png)

## Constraints

- The scenario where the Conv3d output node is a FixPipe operator is not supported.
- When the input data type is FP16, the additional constraints are as follows:
  - The scenario where the input node of input is TransData and the TransData converts NDHWC to NDC1HWC0 (the C dimension is a multiple of 16) is not fused. Other TransData scenarios do not affect fusion.
  - The fusion is not performed when any input node of the Conv3d output node is an IFMR operator.
<!-- npu="950,960" id8 -->
- Only supports dynamic shape scenarios. The supported data types are Fp32/BF16/FP16/HIFloat8 (for HIFloat8, bias is Fp32). This constraint applies to the following product models:
  <!-- npu="950" id4 -->
  - Ascend 950PR&950DT products
  <!-- end id4 -->
  <!-- npu="960" id9 -->
  - Ascend 960DT products
  <!-- end id9 -->
<!-- end id8 -->
<!-- npu="A3,910b" id5 -->
- Only supports static shape scenarios. The supported data types are Fp32/BF16/FP16 (for BF16, bias is Fp32). The fused Conv3dV2 does not support Hf32. This constraint applies to the following product models:
  <!-- npu="910b" id6 -->
  - Atlas A2 products
  <!-- end id6 -->
  <!-- npu="A3" id7 -->
  - Atlas A3 products
  <!-- end id7 -->
<!-- end id5 -->

## Applicable Products

<!-- npu="910b" id2 -->
Atlas A2 products
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3 products
<!-- end id3 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->

<!-- npu="960" id10 -->
Ascend 960DT products
<!-- end id10 -->
