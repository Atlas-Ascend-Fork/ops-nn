# PReluGradFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:40:08.023Z pushedAt=2026-11-25T07:56:35.155Z nl=2 -->

## Fusion Pattern

This fusion splits the PReluGrad operator in the graph into two operators: PReluGradUpdate and PReluGradReduce. PReluGradUpdate computes dx based on dy, x, and weight, and outputs the intermediate result update. PReluGradReduce computes da based on dy, x, weight, and update. The graph structure before and after fusion is as follows.

![](../../../docs/en/figures/prelu_grad_fusion_pass.png)

## Constraints

- Structural constraints:
  - A PReluGrad operator exists in the graph, with dy, x, and weight as inputs and dx and da as outputs.
- Data type constraints:
  - The data types of dy, x, and weight must be consistent. FLOAT16, FLOAT32, and BFLOAT16 are supported.
- Data format and shape constraints:
  - The input data format is ND.
  - The shape of x is 2D\~8D.
  - weight is a scalar or a 1D tensor. Its element count is the same as the second dimension (channel count) of x, or is 1. A broadcast tensor with one fewer dimension than x is also supported. Its channel dimension is consistent with the second dimension of x, and its other dimensions are 1. For example, when x is 4D, weight can be [C,1,1].

## Applicable Products

<!-- npu="960" id2 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
