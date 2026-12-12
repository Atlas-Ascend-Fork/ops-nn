# LayerNormONNXFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:32:13.399Z pushedAt=2026-11-25T07:56:35.600Z nl=2 -->

## Fusion Pattern

This fusion rule identifies combinations of small operators imported from ONNX, such as ReduceMean, Sub, Pow (or Square), Add, Sqrt, and Div, and fuses them into a LayerNorm operator. For scenarios with scaling and offset, the trailing Mul and Add are also fused.

- Scenario 1: with gamma and beta.

  ![layer_norm_onnx_fusion_pass_1](../../../docs/en/figures/layer_norm_onnx_fusion_pass_1.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_7](../../../docs/en/figures/layer_norm_onnx_fusion_pass_7.png)

- Scenario 2: without gamma and beta.

  ![layer_norm_onnx_fusion_pass_2](../../../docs/en/figures/layer_norm_onnx_fusion_pass_2.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_8](../../../docs/en/figures/layer_norm_onnx_fusion_pass_8.png)

- Scenario 3: with Cast before square computation, and with gamma and beta.

  ![layer_norm_onnx_fusion_pass_3](../../../docs/en/figures/layer_norm_onnx_fusion_pass_3.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_7](../../../docs/en/figures/layer_norm_onnx_fusion_pass_7.png)

- Scenario 4: with Cast before square computation, without gamma and beta.

  ![layer_norm_onnx_fusion_pass_4](../../../docs/en/figures/layer_norm_onnx_fusion_pass_4.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_8](../../../docs/en/figures/layer_norm_onnx_fusion_pass_8.png)

- Scenario 5: passes through Max and then Min in sequence before square root, without Cast, gamma, and beta.

  ![layer_norm_onnx_fusion_pass_5](../../../docs/en/figures/layer_norm_onnx_fusion_pass_5.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_8](../../../docs/en/figures/layer_norm_onnx_fusion_pass_8.png)

- Scenario 6: passes through Min and then Max in sequence before square root, without Cast, gamma, and beta.

  ![layer_norm_onnx_fusion_pass_6](../../../docs/en/figures/layer_norm_onnx_fusion_pass_6.png)

  **Fused into**

  ![layer_norm_onnx_fusion_pass_8](../../../docs/en/figures/layer_norm_onnx_fusion_pass_8.png)

In all the above scenarios, the exponent input exp of Pow is 2, and it can also be replaced with Square without an exp input. The division node in scenarios 3 and 4 only supports Div; the division node in scenarios 1, 2, 5, and 6 supports Div or RealDiv. The two inputs of Add\_0 can be swapped. With gamma and beta, the two inputs of Mul\_0 and Add\_1 can also be swapped respectively.

After fusion, x serves as the x input of LayerNorm. With gamma and beta, the original inputs are reused; without them, a gamma constant of all ones and a beta constant of all zeros are created, with shape equal to the suffix shape corresponding to the normalization axis. The epsilon constant is converted to the epsilon attribute of LayerNorm. begin\_norm\_axis takes the normalization start axis, and begin\_params\_axis takes the negative of the beta dimension. Only the y output of LayerNorm is used to replace the original subgraph output; the mean and variance outputs are not additionally connected.

## Constraints

- The dimension of x must be greater than or equal to 1.
- The two ReduceMean operators perform computation along the same normalization axis, and keep\_dims is true. axes uses INT32 or INT64 constants. The normalization axis must be a non-empty axis sequence that increases continuously and ends with the last dimension. The current implementation converts and checks the axes of ReduceMean\_0. When dimension 0 is involved, use the corresponding negative axis representation instead of an axis with value 0.
- The first input of Sub must be x, and the second input must be the result of ReduceMean\_0; their positions cannot be swapped. The square branch and the division numerator must reuse the same Sub result.
- In scenarios 3 and 4 with Cast, the division node only supports Div. Cast is located between Sub and Pow (or Square), and the target data type is FLOAT32. The numerator of Div still directly uses the Sub result. The division node in other scenarios supports Div or RealDiv.
- epsilon must be a FLOAT32 or FLOAT16 constant with a scalar or [1] shape, and its value must be close to 0 and not greater than 0.1. The exponent input exp of Pow must also be a scalar or [1] constant of these two data types, with value 2.
- With Max and Min, the second input of Max is 0, and the second input of Min is inf (positive infinity), both being FLOAT32 or FLOAT16 scalar or [1] constants. The constant inputs of the two operators do not support swapping.
- With gamma and beta, when the two inputs of the corresponding Mul or Add both have static shapes, gamma or beta must be a constant whose dimension equals the number of normalization axes, and the length of each dimension matches the corresponding normalization dimension of x. When the corresponding node has a dynamic shape input, the current implementation skips the constant and shape checks for that parameter.
- Without gamma and beta, x with a dynamic shape is not supported. The total number of elements in the normalization suffix shape must be greater than 0. The output data type of the division node only supports FLOAT32 and FLOAT16, which are used to create the gamma and beta constants.
- The internal nodes of the fused subgraph cannot be reused by other branches outside the subgraph. The subgraph output can have multiple consumers. The mode without gamma and beta uses the division node as the output, and the mode with gamma and beta uses Add\_1 as the output.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
