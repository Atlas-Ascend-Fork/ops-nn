# AddRmsNormQuantFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:26:40.166Z pushedAt=2026-11-25T07:56:35.565Z nl=2 -->

## Fusion Pattern

Fuses structures that match the following patterns into the AddRmsNormQuant operator.

Scenario 1: This fusion fuses the AddRmsNorm operator and the Quantize operator that match the graph fusion pattern into the fused operator AddRmsNormQuant, where the output y of the AddRmsNorm operator serves as the first input of the Quantize operator.

![](../../../docs/en/figures/add_rms_norm_quant_fusion_pass_1.png)

Scenario 2: This fusion fuses the AddRmsNorm operator, the Reshape operator, and the Quantize operator that match the graph fusion pattern into the fused operator AddRmsNormQuant, where the output y of the AddRmsNorm operator serves as the input of the Reshape operator, and the output of the Reshape operator serves as the first input of the Quantize operator.

![](../../../docs/en/figures/add_rms_norm_quant_fusion_pass_2.png)

## Constraints

  <!-- npu="A3,910b,310p" id5 -->
- In the following forms, the output of Quantize supports only the int8 quantization type.
  <!-- npu="910b" id6 -->
  - <term>Atlas A2 products</term>
  <!-- end id6 -->
  <!-- npu="310p" id7 -->
  - <term>Atlas inference products</term>
  <!-- end id7 -->
  <!-- npu="A3" id8 -->
  - <term>Atlas A3 products</term>
  <!-- end id8 -->
  <!-- end id5 -->

- The data type of AddRmsNorm x1 supports only float16 and bfloat16, and the last axis of the x1 shape must be 32B-aligned.
- The AddRmsNorm before fusion does not output rstd.
- The AddRmsNormQuant after fusion does not output y2.
- The number of elements in the input scales and zero\_points before and after fusion must be consistent with the input gamma. When the shape dimension of the input gamma before fusion is inconsistent with that of scales or zero\_point, use scenario 2 for fusion.

## Applicable Products

<!-- npu="910b" id1 -->
<term>Atlas A2 products</term>
<!-- end id1 -->

<!-- npu="310p" id2 -->
<term>Atlas inference products</term>
<!-- end id2 -->

<!-- npu="A3" id3 -->
<term>Atlas A3 products</term>
<!-- end id3 -->

<!-- npu="950" id4 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id4 -->

<!-- npu="960" id9 -->
<term>Ascend 960DT products</term>
<!-- end id9 -->
