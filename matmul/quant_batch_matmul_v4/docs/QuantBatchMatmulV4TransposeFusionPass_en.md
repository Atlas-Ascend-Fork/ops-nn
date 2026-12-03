# QuantBatchMatmulV4TransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:17:06.004Z pushedAt=2026-11-25T07:56:35.483Z nl=2 -->

## Fusion Pattern

<!-- npu="950" id1 -->
Fusion mode 1: Delete the Transpose/TransposeD nodes before the x2 and x2_scale inputs of the QuantBatchMatmulV4 operator from the graph, and write the transpose information to the transpose_x2 attribute of the QuantBatchMatmulV4 operator. See the following figure.

![Mode 1: Fuse the Transpose node before the fusion weight and scale](../../../docs/en/figures/quant_batch_matmul_v4_transpose_fusion_pass_1.png)

Fusion mode 2: Delete the Transpose/TransposeD node before the x2 input of the QuantBatchMatmulV4 operator and the Reshape node before the x2_scale input from the graph, and write the transpose information to the transpose_x2 attribute of the QuantBatchMatmulV4 operator. See the following figure.

![Mode 2: Fuse the Transpose node before the fusion weight and the Reshape node before scale](../../../docs/en/figures/quant_batch_matmul_v4_transpose_fusion_pass_2.png)

Fusion mode 3: Delete the Transpose/TransposeD node before the x2 input of the QuantBatchMatmulV4 operator and the Reshape node (including the Shape→Gather→Pack dynamic shape chain) before the x2_scale input from the graph, and write the transpose information to the transpose_x2 attribute of the QuantBatchMatmulV4 operator. See the following figure.

![Mode 3: Fuse the Transpose and Reshape nodes that contain a dynamic shape chain](../../../docs/en/figures/quant_batch_matmul_v4_transpose_fusion_pass_3.png)

> [!NOTE]
>
> This graph fusion only supports <term>Ascend 950PR&950DT products</term>.
<!-- end id1 -->

## Constraints

- This fusion rule cannot be disabled.
- The x2 input must be connected to a Transpose or TransposeD node. Otherwise, the fusion is not triggered.
- The input shapes of x1 and x2 must be 2D.
- The x1 data type only supports FLOAT8_E4M3FN, the x2 data type only supports FLOAT4_E2M1 and FLOAT32, and the output data type only supports BFLOAT16 and FLOAT16.
- The Reshape node before the x2_scale input must be a simple Reshape (a dimension of the input shape is 1) or a dynamic Reshape containing a Shape→Gather→Pack chain.
