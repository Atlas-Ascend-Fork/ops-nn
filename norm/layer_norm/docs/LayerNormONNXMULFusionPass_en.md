# LayerNormONNXMULFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:32:25.209Z pushedAt=2026-11-25T07:56:35.603Z nl=2 -->

## Fusion Pattern

This fusion rule identifies the combination of small operators imported from ONNX, including ReduceMean, two independent Sub, Mul (or Pow), Add, Sqrt (or Pow), and Div, and fuses them into a LayerNormV3 operator. In the scenario with scaling and offset, the trailing Mul and Add are also fused.

- Scenario 1: Use Mul to compute the square, with gamma and beta.

  ![layer_norm_onnx_mul_fusion_pass_1](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_1.png)

  **Fuse into**

  ![layer_norm_onnx_mul_fusion_pass_3](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_3.png)

- Scenario 2: Use Mul to compute the square, without gamma and beta.

  ![layer_norm_onnx_mul_fusion_pass_2](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_2.png)

  **Fuse into**

  ![layer_norm_onnx_mul_fusion_pass_4](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_4.png)

- Scenario 3: Use Pow to compute the square, with gamma and beta.

  ![layer_norm_onnx_mul_fusion_pass_5](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_5.png)

  **Fuse into**

  ![layer_norm_onnx_mul_fusion_pass_3](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_3.png)

- Scenario 4: Use Pow to compute the square, without gamma and beta.

  ![layer_norm_onnx_mul_fusion_pass_6](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_6.png)

  **Fuse into**

  ![layer_norm_onnx_mul_fusion_pass_4](../../../docs/en/figures/layer_norm_onnx_mul_fusion_pass_4.png)

In scenarios 1 and 2, the two inputs of Mul\_0 are both the result of Sub\_1, used to compute the square. In scenarios 3 and 4, Pow uses the result of Sub\_1 as the base, and the exponent input exp is 2. In all the above scenarios, Sqrt can be replaced with Pow whose exp is 0.5. The two inputs of Add\_0 can be swapped. When gamma and beta are present, the two inputs of Mul\_1 and Add\_1 can also be swapped respectively.

After fusion, the inputs of LayerNormV3 are x, gamma, and beta. When gamma and beta are present, the original inputs are reused. When they are absent, a gamma constant of all ones and a beta constant of all zeros are created, both with shape [length of the last dimension of x]. The epsilon constant is converted to the epsilon attribute of LayerNormV3. begin\_norm\_axis retains the original axis value of ReduceMean\_0, and begin\_params\_axis is fixed to -1. Only the y output of LayerNormV3 is used to replace the original subgraph output. The mean and rstd outputs are not additionally connected.

## Constraints

- The dimensionality of x must be greater than or equal to 1. Only normalization along the last dimension is supported.
- The axes of the two ReduceMean must be INT32 or INT64 constants, each containing only one element, and the original axis values must be the same. The axis value is -1 or the dimensionality of x minus 1. The keep\_dims of the two ReduceMean must both be true.
- Sub\_0 and Sub\_1 must be two independent nodes. The same Sub cannot be reused. The first input of both Sub is x, and the second input is the result of ReduceMean\_0. The positions cannot be swapped. Sub\_0 is used as the numerator of Div, and Sub\_1 is used for the square computation.
- epsilon must be a FLOAT32 or FLOAT16 constant, with shape scalar or [1].
- When Pow is used, the exponent input exp must be a FLOAT32 or FLOAT16 scalar or [1] constant. The exp of the square branch is 2, and the exp of the square root branch is 0.5.
- When gamma and beta are present, both must be one-dimensional tensors with the same length. They can be constants or non-constants.
- When gamma and beta are absent, the last dimension of x must be a known positive number. The data type of the Div output supports only FLOAT32 and FLOAT16, used to create the gamma and beta constants. Other dimensions can be dynamic.
- The internal nodes of the fused subgraph cannot be reused by other branches outside the subgraph. The subgraph output can have multiple consumers. The mode without gamma and beta uses Div as the output, and the mode with gamma and beta uses Add\_1 as the output.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
