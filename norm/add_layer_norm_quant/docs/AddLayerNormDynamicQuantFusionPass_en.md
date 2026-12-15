# AddLayerNormDynamicQuantFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:23:10.219Z pushedAt=2026-11-25T07:56:35.533Z nl=2 -->

## Fusion Pattern

Fuses AddLayerNorm and its downstream one or two DynamicQuant nodes into an AddLayerNormQuant operator, as shown in the following figure:

The structure in the dashed box can be one or two.

![](../../../docs/en/figures/add_layer_norm_dynamic_quant_fusion_pass_1.png)

When the optional smooth input of DynamicQuant exists, it is placed at the position of the scale input corresponding to AddLayerNormQuant.

The smooth operation of DynamicQuant can also be expressed using Mul. In this case, the optional smooth input of DynamicQuant itself must be empty:

![](../../../docs/en/figures/add_layer_norm_dynamic_quant_fusion_pass_2.png)

## Constraints

- dtype constraints
  <!-- npu="950,960" id3 -->
  - In Ascend 950PR&950DT series product and Ascend 960DT series product scenarios, the x1 data type of AddLayerNorm supports fp16, bf16, and fp32.
  <!-- end id3 -->
  <!-- npu="910b" id4 -->
  - In Atlas A2 series product scenarios, the x1 data type of AddLayerNorm supports fp16 and bf16.
  <!-- end id4 -->
  - The dtypes of the other inputs x2, gamma, beta, and bias of AddLayerNorm must be consistent with x1.
  - The input x of DynamicQuant must be consistent with the x1 data type of AddLayerNorm.
  <!-- npu="950,960" id5 -->
  - In Ascend 950PR&950DT series product and Ascend 960DT series product scenarios, if DynamicQuant has a smooth parameter, the dtype of smooth must be consistent with the x1 data type of AddLayerNorm.

  <!-- end id5 -->
- Graph structure constraints
  - The output 0 of AddLayerNorm has only one or two consumers, and they connect to Mul nodes or DynamicQuant nodes.
  - When the output 0 of AddLayerNorm has two consumers, the two downstream nodes must both be Mul or both be DynamicQuant.
  - When the downstream node of the output 0 of AddLayerNorm is Mul, the Mul has exactly one downstream DynamicQuant node, and that DynamicQuant node cannot have the optional smooth input.

## Applicable Products

<!-- npu="910b" id1 -->
<term>Atlas A2 products</term>
<!-- end id1 -->

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id2 -->

<!-- npu="960" id6 -->
<term>Ascend 960DT products</term>
<!-- end id6 -->
