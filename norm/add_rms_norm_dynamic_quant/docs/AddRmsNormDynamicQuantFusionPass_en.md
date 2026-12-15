# AddRmsNormDynamicQuantFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:25:57.168Z pushedAt=2026-11-25T07:56:35.557Z nl=2 -->

## Fusion Pattern

This fusion fuses the AddRmsNorm operator and the DynamicQuant operator that match the graph fusion pattern into the fused operator AddRmsNormDynamicQuant, where the output y of the AddRmsNorm operator serves as the first input of the DynamicQuant operator.

Use case 1: single-path mode

![](../../../docs/en/figures/add_rms_norm_dynamic_quant_fusion_pass_1.png)

Use case 2: dual-path mode

![](../../../docs/en/figures/add_rms_norm_dynamic_quant_fusion_pass_2.png)

## Constraints

- Before fusion, the input types of the AddRmsNorm and DynamicQuant operators must be the same (that is, all fp16 or all bf16).
  <!-- npu="A3,910b" id4 -->
- Constraints on the output yout of DynamicQuant:
  <!-- npu="910b" id5 -->
  - <term>Atlas A2 products</term>: yout only supports quantization type int8.
  <!-- end id5 -->
  <!-- npu="A3" id6 -->
  - <term>Atlas A3 products</term>: yout only supports quantization type int8.
  <!-- end id6 -->
  <!-- end id4 -->

- dtype constraint: in the scenario with a smoothing coefficient, the smooth\_scales dtype of DynamicQuant must be the same as the dtype of x1 of AddRmsNorm.

- shape constraint: the shape of the input gamma must be 1D, and its value must be the same as the last dimension of the input shapes of x1 and x2, that is: gamma.shape = \[x1.shape\[-1\]\].

- attr constraint:
  <!-- npu="950,960" id7 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: dst\_type only supports DT\_INT8, DT\_HIFLOAT8, DT\_FLOAT8\_E4M3FN, and DT\_FLOAT8\_E5M2.
  <!-- end id7 -->
  <!-- npu="910b" id8 -->
  - <term>Atlas A2 products</term>: dst\_type only supports DT\_INT8.
  <!-- end id8 -->
  <!-- npu="A3" id9 -->
  - <term>Atlas A3 products</term>: dst\_type only supports DT\_INT8.
  <!-- end id9 -->
  - In dual-path mode, the dst\_type of DynamicQuant0 and DynamicQuant1 must be the same.

## Applicable Products

<!-- npu="910b" id1 -->
<term>Atlas A2 products</term>
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A3 products</term>
<!-- end id2 -->

<!-- npu="950" id3 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id3 -->

<!-- npu="960" id10 -->
<term>Ascend 960DT products</term>
<!-- end id10 -->
