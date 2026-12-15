# QuantizeAddLayerNormPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:23:15.454Z pushedAt=2026-11-25T07:56:35.535Z nl=2 -->

## Fusion Pattern

Scenario 1: Fuse away the two Quantize operators or two AscendQuantV2 operators connected to the output y of the AddLayerNorm operator, fusing them into a new operator DuaQuantizeAddLayerNorm.

![quantize_add_layer_norm_pass_1](../../../docs/en/figures/quantize_add_layer_norm_pass_1.png)

Scenario 2: Fuse away the one AscendQuant or AscendQuantV2 operator node connected to the output y of the AddLayerNorm operator, fusing it into a new operator QuantizeAddLayerNorm:

![quantize_add_layer_norm_pass_2](../../../docs/en/figures/quantize_add_layer_norm_pass_2.png)

<!-- npu="950,960" id6 -->
Scenario 3: On the <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> platform, fuse the AddLayerNorm operator and the one or two Quantize or AscendQuantV2 operators connected after it into the AddLayerNormQuant operator.

![quantize_add_layer_norm_pass_3](../../../docs/en/figures/quantize_add_layer_norm_pass_3.png)

![quantize_add_layer_norm_pass_4](../../../docs/en/figures/quantize_add_layer_norm_pass_4.png)
<!-- end id6 -->

## Constraints

<!-- npu="950,960" id5 -->
- In <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> scenarios
  - The quantization node must be Quantize or AscendQuantV2. Single-path or dual-path quantization is supported. For dual-path quantization, the two quantization nodes must have consistent types. Only the int8 quantization type is supported.
  - The data type of the input parameter x1 of AddLayerNorm is bf16, fp16, or fp32. The data types of other input parameters must be consistent with x1. The AddLayerNorm output has no mean or rstd.
  - When the quantization node is Quantize, the data type of its input parameter x must be consistent with the data type of the input parameter x1 of AddLayerNorm. The data type of its input parameter scale must be fp32 or consistent with the data type of the input parameter x1 of AddLayerNorm.
<!-- end id5 -->

<!-- npu="A3,910b" id4 -->
- In <term>Atlas A2 products</term> and <term>Atlas A3 products</term> scenarios
  - The number of input parameters of AddLayerNorm is at least 5, and the bias parameter must exist.
  - In the scenario of fusing into the DuaQuantizeAddLayerNorm operator, two quantization nodes must be connected after the AddLayerNorm node. The data type of the input parameter x1 of AddLayerNorm must be bf16, and the trailing axis must be 32B aligned.
  - In the scenario of fusing into the QuantizeAddLayerNorm operator, a single quantization node must be connected after the AddLayerNorm node. When the quantization node is AscendQuant, the data type of the input parameter x1 of AddLayerNorm must not be fp32, and the trailing axis must be 32B aligned.
<!-- end id4 -->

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

<!-- npu="960" id7 -->
<term>Ascend 960DT products</term>
<!-- end id7 -->
