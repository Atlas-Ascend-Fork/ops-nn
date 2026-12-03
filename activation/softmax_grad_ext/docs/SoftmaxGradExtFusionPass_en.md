# SoftmaxGradExtFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:41:21.454Z pushedAt=2026-11-25T07:56:35.168Z nl=2 -->

## Fusion Pattern

This fusion combines the small operators Mul, ReduceSum, and Sub in the graph structure on the left of the following figure into the SoftmaxGradExt operator on the right.

![](../../../docs/en/figures/softmax_grad_ext_fusion_pass_1.png)

## Constraints

- Input constraints:
  - Mul\_1 The input of the node shares input0 with the first input of the Sub node.
  - Mul\_1 The input of the node shares input1 with the input of the Mul\_2 node.
  - The axis parameter of ReduceSum must be -1 or the last dimension.

- Data format and shape constraints:
  - The shapes of input0 and input1 must be 1D\~6D.
  - The data format of input0 and input1 is ND.
  - input2 can be a scalar or a tensor with the same shape as input0.

- Dynamic shape use cases are not supported.
- Data type constraints:
  - The data types of input0, input1, and input2 must be consistent.
  - The supported data types are FLOAT16, FLOAT32, and BFLOAT16.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
