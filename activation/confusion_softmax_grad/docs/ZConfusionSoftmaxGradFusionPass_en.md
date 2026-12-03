# ZConfusionSoftmaxGradFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:37:46.233Z pushedAt=2026-11-25T07:56:35.125Z nl=2 -->

## Fusion Pattern

This fusion rule identifies and fuses the subgraph composed of Mul, ReduceSum, and Sub into the ConfusionSoftmaxGrad operator. The formula is:

```text
mul = grad * x
sum = ReduceSum(mul, axes=[-1], keep_dims=true)
y = grad - sum
```

- Before fusion:

  ![Mul, ReduceSum, and Sub subgraph](../../../docs/en/figures/z_confusion_softmax_grad_fusion_pass_1.png)

  **After:**

  ![ConfusionSoftmaxGrad replacement subgraph](../../../docs/en/figures/z_confusion_softmax_grad_fusion_pass_2.png)

After fusion, the first input of the original Mul maps to `grad` of ConfusionSoftmaxGrad, the second input maps to `x`, and the `y` output of the fused node replaces the output of the original Sub. The fused node inherits the data type, format, shape, original format, and original shape of the original Sub output.

## Constraints

- Input and connection constraints:
  - The first input of Mul must reuse the same tensor `grad` as the first input of Sub, and the second input is `x`.
  - The second input of Sub must be the result of ReduceSum and cannot be swapped with the first input.
  - The number of output data edges of the original Sub must be 1. Otherwise, skip fusion.
  - The connections of internal nodes such as Mul and ReduceSum must follow the above pattern. External dependencies of the subgraph must not be lost after fusion.

- Data format and shape constraints:
  - The shapes of `grad` and `x` must be exactly the same. Inputs with different shapes cannot be matched through broadcasting. The inputs must be non-scalar.
  - The inputs and outputs of Mul must have known shapes. Skip fusion when a dimension contains `-1` or the rank is unknown (`{-2}`).
  - The last dimension of the Mul output cannot exceed 30000. Skip fusion when it exceeds this length.
  - According to the [ConfusionSoftmaxGrad operator definition](../op_graph/confusion_softmax_grad_proto.h), the input data format must be ND.

- ReduceSum parameter constraints:
  - `axes` must be a single-element INT32 or INT64 constant on input 1. Runtime-input axes do not support fusion.
  - The reduction axis must be a valid last dimension. Both `-1` and `rank-1` are supported. Out-of-range axes are not supported.
  - The axes constant can be shared by other nodes outside the subgraph. These external connections are preserved after fusion.
  - The `keep_dims` attribute must exist and be true.

- Data type constraints:
  - `grad` and `x` must have the same data type.
  - Only FLOAT16, FLOAT32, and BFLOAT16 data types are supported.

- The replacement graph must be able to complete shape inference. Fusion fails when inference fails.

## Applicable Products

<!-- npu="A3" id1 -->
<term>Atlas A3 products</term>
<!-- end id1 -->

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id2 -->
