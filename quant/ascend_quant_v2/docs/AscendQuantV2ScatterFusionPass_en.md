# AscendQuantV2ScatterFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:36:20.051Z pushedAt=2026-11-25T07:56:35.640Z nl=2 -->

## Fusion Pattern

This fusion combines the AscendQuantV2 and Scatter operators that match the graph structure on the left of the following figure into the QuantUpdateScatter operator on the right. The updates input of Scatter is the output of AscendQuantV2. The inputs of AscendQuantV2 (x, scale, and the optional offset) together with the inputs of Scatter (var, indices) serve as the inputs of the fused QuantUpdateScatter operator.

![](../../../docs/en/figures/ascend_quant_v2_scatter_fusion_pass_1.png)

## Constraints

- AscendQuantV2 has one output, which serves as the updates input of Scatter. The output data type supports INT8, HIFLOAT8, FLOAT8\_E5M2, and FLOAT8\_E4M3FN.
- The sqrt\_mode attribute of AscendQuantV2 is false, round\_mode is "round", and the reduce attribute of the Scatter node is "update".
- AscendQuantV2 has 2\~3 inputs. When the third input (offset) exists, its data type must be BFLOAT16 or INT32.
- input0 of AscendQuantV2 must be FLOAT16 or BFLOAT16, and input1 must be BFLOAT16 or FLOAT32.
- The axis attribute of Scatter cannot be -1 or 0.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
