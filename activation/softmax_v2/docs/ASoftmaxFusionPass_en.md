# ASoftmaxFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:43:41.455Z pushedAt=2026-11-25T07:56:35.187Z nl=2 -->

## Fusion Pattern

This rule processes SoftmaxV2 nodes marked with `need_fusion`. It flattens the trailing dimensions starting from a specified axis into a two-dimensional tensor. It then runs SoftmaxV2 on the last dimension of the two-dimensional tensor and restores the original shape. This conversion applies to Softmax use cases that require flattening by trailing dimensions. The [ONNX import plugin](../framework/softmax_onnx_plugin.cpp) in the repository sets `need_fusion=1` for registered ONNX 8-12 Softmax, with a default axis of 1. The registered 13-18 import logic does not set this mark, with a default axis of -1.

- Before conversion:

  ![SoftmaxV2 marked with need_fusion](../../../docs/en/figures/a_softmax_fusion_pass_1.png)

  **Converted to**

  ![Reshape, SoftmaxV2, Reshape replacement subgraph](../../../docs/en/figures/a_softmax_fusion_pass_2.png)

Let the input shape be `[d0, ..., d(r-1)]` and the axis after normalization be `a`. The target shape of the first Reshape is `[M, N]`, where `M` is the product of dimensions 0 through `a-1` and `N` is the product of dimension `a` through the last dimension. When `a=0`, `M=1`. The `axes` of the new SoftmaxV2 is `[1]`, and the second Reshape restores the original input shape. In the figure, Const_0 is `[M, N]` and Const_1 is the original input shape, serving as the shape inputs of Reshape_0 and Reshape_1 respectively.

For example, when the input shape is `[2, 3, 4]` and `axes=[1]`, the replacement subgraph is `Reshape([2, 12]) → SoftmaxV2(axes=[1]) → Reshape([2, 3, 4])`.

The new SoftmaxV2 keeps the `half_to_float` attribute of the original node. When the output description of the original node is read normally, the output data type and format follow that description. When `half_to_float=true` and the original output is FLOAT32, the restored shape still uses FLOAT32. If reading the original output description fails, the current implementation falls back to the input data type and format. The new node no longer sets the `need_fusion` mark.

## Constraints

- Input constraints:
  - The original SoftmaxV2 must have a non-zero integer `need_fusion` attribute. No conversion occurs when the attribute is missing or its value is 0.
  - The `need_fusion` mark must be set by the preceding import or processing flow. Do not add it arbitrarily to a normal single-axis Softmax, because after flattening the computation is Softmax over the entire trailing dimensions.

- Data format and shape constraints:
  - The input dimension must be greater than or equal to 3.
  - A static shape must be provided when using. Dynamic shapes are not uniformly filtered and may cause shape inference of the replaced graph to fail.
  - The input data type and format must satisfy the constraints of SoftmaxV2 and Reshape themselves.

- axes parameter constraints:
  - The `axes` attribute must exist and be non-empty. A single valid axis must be provided when using. Multiple axes or out-of-range axes are not supported.
  - A negative axis is normalized by adding the input dimension. The conversion is skipped when the axis after normalization is the last dimension.

- The replaced graph must be able to complete shape inference. The conversion fails when inference fails.

## Applicable Products

<!-- npu="A3" id1 -->
<term>Atlas A3 products</term>
<!-- end id1 -->

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id2 -->
