# LayerNormFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:30:12.628Z pushedAt=2026-11-25T07:56:35.587Z nl=2 -->

## Fusion Pattern

This fusion rule identifies combinations of small operators such as ReduceMean and SquaredDifference and fuses them into the LayerNorm operator.

- Use case 1:

  ![layer_norm_fusion_pass_1](../../../docs/en/figures/layer_norm_fusion_pass_1.png)

  **Fused into**

  ![layer_norm_fusion_pass_2](../../../docs/en/figures/layer_norm_fusion_pass_2.png)

- Scenario 2:

  ![layer_norm_fusion_pass_3](../../../docs/en/figures/layer_norm_fusion_pass_3.png)

  **Fused into**

  ![layer_norm_fusion_pass_4](../../../docs/en/figures/layer_norm_fusion_pass_4.png)

## Constraints

- Dynamic shape scenarios are not supported.
- Restrictions on the four input parameters:
  - Input parameter InputTensor: data formats ND, NCHW, and NHWC are supported. The shape dimension is greater than or equal to 1, and the value of the last dimension of the shape cannot be 1.
  - Input parameter Const\_0: must be 1D, and the shape length is 1.
  - Input parameter Const\_1: must be 1D, and the shape length is equal to the length of the last dimension of the InputTensor shape.
  - Input parameter Const\_2: must be 1D, and the shape length is equal to the length of the last dimension of the InputTensor shape.

- Restrictions on the input ReduceMean:
  - The axes parameters of the two ReduceMean operators must be consistent, and the axes parameter must be consistent with the last dimension of the InputTensor dimension.
  - The keep\_dims parameters of the two ReduceMean operators must both be true.

- Restrictions on the input Sub:
  - The first parameter must be InputTensor.
  - The second parameter is the result of ReduceMean\_0, and the positions must not be swapped.

- Data type restriction: only FLOAT32 and FLOAT16 are supported.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
