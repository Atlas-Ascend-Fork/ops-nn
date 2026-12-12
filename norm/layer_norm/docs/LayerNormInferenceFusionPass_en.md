# LayerNormInferenceFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:30:22.238Z pushedAt=2026-11-25T07:56:35.592Z nl=2 -->

## Fusion Pattern

This fusion rule identifies and fuses small operators such as ReduceMean, SquaredDifference, Add, Rsqrt, Mul, and Sub into a LayerNorm operator.

- Scenario 1:

  ![](../../../docs/en/figures/layer_norm_inference_fusion_pass_1.png)

  **Fuse into**

  ![](../../../docs/en/figures/layer_norm_inference_fusion_pass_2.png)

## Constraints

- The scenario where an intermediate node is reused by other branches is not supported.
- Dynamic shape scenarios are not supported.
- Restrictions on the four input parameters:
  - The input parameter InputTensor supports ND, NCHW, and NHWC data formats. Its shape dimension is greater than or equal to 1, and the value of the last dimension of the shape cannot be 1.
  - The input parameter Const\_0 must be 1D, and the shape length is 1.
  - The input parameter Const\_1 must be 1D, and the shape length is equal to the length of the last dimension of the InputTensor shape.
  - The input parameter Const\_2 must be 1D, and the shape length is equal to the length of the last dimension of the InputTensor shape.

- Restrictions on the input ReduceMean:
  - The axes parameters of the two ReduceMean operators must be consistent, and the axes parameter must be consistent with the last dimension of the InputTensor.
  - The keep\_dims parameters of the two ReduceMean operators must both be true.

- Restrictions on the input Sub:
  - The first parameter must be Const\_2.
  - The second parameter must be the result of multiplying ReduceMean\_0 and Mul\_0, and the order cannot be swapped.

- Data type restriction: only FLOAT32 and FLOAT16 are supported.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
