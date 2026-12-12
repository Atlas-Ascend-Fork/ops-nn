# AddLayerNormFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:23:25.148Z pushedAt=2026-11-25T07:56:35.538Z nl=2 -->

## Fusion Pattern

- Scenario 1: basic scenario. Fuses Add + Cast\( optional \)+ LayerNorm/LayerNormV3/LayerNormV4 into the AddLayerNorm operator.
  ![add_layer_norm_fusion_pass_1](../../../docs/en/figures/add_layer_norm_fusion_pass_1.png)

  ![add_layer_norm_fusion_pass_2](../../../docs/en/figures/add_layer_norm_fusion_pass_2.png)

- Scenario 2: supports fusing Add + Add + Cast\( optional \)+ LayerNorm/LayerNormV3/LayerNormV4 into the AddLayerNorm operator.

  ![add_layer_norm_fusion_pass_3](../../../docs/en/figures/add_layer_norm_fusion_pass_3.png)

  ![add_layer_norm_fusion_pass_4](../../../docs/en/figures/add_layer_norm_fusion_pass_4.png)

- Scenario 3: supports fusing Cast + Add + LayerNorm/LayerNormV3/LayerNormV4 into the AddLayerNorm operator.

  ![add_layer_norm_fusion_pass_5](../../../docs/en/figures/add_layer_norm_fusion_pass_5.png)

  ![add_layer_norm_fusion_pass_6](../../../docs/en/figures/add_layer_norm_fusion_pass_6.png)

- Scenario 4: supports fusing Add + Add + Cast + LayerNorm/LayerNormV3/LayerNormV4 + Cast into the AddLayerNorm operator.

  ![add_layer_norm_fusion_pass_7](../../../docs/en/figures/add_layer_norm_fusion_pass_7.png)

  or

  ![add_layer_norm_fusion_pass_8](../../../docs/en/figures/add_layer_norm_fusion_pass_8.png)

## Constraints

- Data type constraints:
  - Scenario 1 only supports the following input data type combinations:

   |x1|x2|gamma|beta|
   |:-:|:-:|:-:|:-:|
   |FLOAT16|FLOAT16|FLOAT16|FLOAT16|
   |BFLOAT16|BFLOAT16|BFLOAT16|BFLOAT16|
   |FLOAT16|FLOAT16|FLOAT32|FLOAT32|
   |BFLOAT16|BFLOAT16|FLOAT32|FLOAT32|
   |FLOAT16|FLOAT16|BFLOAT16|BFLOAT16|
   |BFLOAT16|BFLOAT16|FLOAT16|FLOAT16|

  - Scenario 2 only supports the following input data type combinations:

   |x1|x2|gamma|beta|bias (optional)|
   |:-:|:-:|:-:|:-:|:-:|
   |FLOAT16|FLOAT16|FLOAT16|FLOAT16|FLOAT16|
   |BFLOAT16|BFLOAT16|BFLOAT16|BFLOAT16|BFLOAT16|
   |FLOAT16|FLOAT16|FLOAT32|FLOAT32|FLOAT16|
   |BFLOAT16|BFLOAT16|FLOAT32|FLOAT32|BFLOAT16|
   |FLOAT16|FLOAT16|BFLOAT16|BFLOAT16|FLOAT16|
   |BFLOAT16|BFLOAT16|FLOAT16|FLOAT16|BFLOAT16|

  - Scenario 3 only supports the following input data type combinations:

   |x1|x2|gamma|beta|
   |:-:|:-:|:-:|:-:|
   |FLOAT16|FLOAT32|FLOAT32|FLOAT32|
   |FLOAT16|FLOAT32|FLOAT16|FLOAT16|
   |FLOAT16|FLOAT32|BFLOAT16|BFLOAT16|
   |FLOAT32|FLOAT16|FLOAT32|FLOAT32|
   |FLOAT32|FLOAT16|FLOAT16|FLOAT16|
   |FLOAT32|FLOAT16|BFLOAT16|BFLOAT16|
   |BFLOAT16|FLOAT32|FLOAT32|FLOAT32|
   |BFLOAT16|FLOAT32|FLOAT16|FLOAT16|
   |BFLOAT16|FLOAT32|BFLOAT16|BFLOAT16|
   |FLOAT32|BFLOAT16|FLOAT32|FLOAT32|
   |FLOAT32|BFLOAT16|FLOAT16|FLOAT16|
   |FLOAT32|BFLOAT16|BFLOAT16|BFLOAT16|

  - Scenario 4 data type constraints:
    - The data types of x1, x2, and bias must remain consistent, and only support FLOAT16 and BFLOAT16.
    - The data types of gamma and beta must remain consistent, and only support FLOAT32.

  - Other data type constraints:

    In training scenarios, the input data type of x1 or x2 does not support FLOAT16.

- Shape constraints:
  - Inputs x1 and x2 must have the same shape.
  - The shapes of inputs gamma and beta must be 1-dimensional, and the shape value must be the same as the last axis of the x1 and x2 input shapes, that is: gamma.shape = beta.shape = \[x1.shape\[-1\]\]
  - In Scenario 4, the last dimension of the shapes of x1, x2, and bias must remain consistent.

- Constraints on the Cast and Add operators:
  - If the fusion mode is Scenario 3, the output type of the Cast operator must be FLOAT32, and the Add operator must have an x output.
  - If the fusion mode is Scenario 4, and no output output\_x2 is produced before fusion, the Cast operator is not executed after fusion.

- Impact on precision:

  When the fusion mode is Scenario 1 or Scenario 2, and a Cast exists between LayerNorm and Add.

  If the Cast input type is FLOAT16/BFLOAT16 and the output type is FLOAT32, when using this fusion rule, the data type of the AddLayerNorm output y is FLOAT16/BFLOAT16, which has lower precision than before fusion.

- In Scenario 4, only in training scenarios, LayerNormV3 or LayerNormV4 is supported before fusion.

## Applicable Products

<!-- npu="910b" id1 -->
<term>Atlas A2 products</term>
<!-- end id1 -->

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id2 -->
