# KlDivLossGrad

## Product Support

| Product                                                      | Supported |
| :----------------------------------------------------------- | :-------: |
| <term>Ascend 960DT products</term>                            |     √     |
| <term>Ascend 950PR&950DT products</term>                      |     √     |
| <term>Atlas A3 products</term>                                | ×     |
| <term>Atlas A2 products</term>                                | ×     |
| <term>Atlas 200I/500 A2 inference products</term>                       |     ×     |
| <term>Atlas inference products</term>                               |     ×     |
| <term>Atlas training products</term>                               |     ×     |

## Function Description

- Operator function: Computes the gradient of the KL divergence loss with respect to the input `input`.

- Computation formula:

  $$
  y = \begin{cases}
  -grad \times target, & log\_target = false \\
  -grad \times \exp(target), & log\_target = true
  \end{cases}
  $$

  Then scale by `reduction`:

  $$
  y = \begin{cases}
  y, & reduction = none \\
  y, & reduction = sum \\
  y / N_{total}, & reduction = mean \\
  y / N_{batch}, & reduction = batchmean
  \end{cases}
  $$

  Where:

  - $N_{total}$ is the total number of elements of `input`.
  - $N_{batch}$ is the size of the 0th dimension of `input` (batch size).
  - `grad` is the gradient input of the backward propagation.
  - `target` is the ground-truth label.
  - `y` is the computed output gradient.
  - `log_target` indicates whether `target` is already in log space.

## Parameter Description

| Parameter  | Input/Output/Attribute | Description                                                  | Data Type                | Format |
| :--------- | :--------------------- | :----------------------------------------------------------- | :----------------------- | :----- |
| grad       | Input                  | Gradient input of the backward propagation, corresponding to `grad` in the formula. | BFLOAT16, FLOAT16, FLOAT32   | ND     |
| input      | Input                  | Input tensor, the target for which the gradient is computed, corresponding to `input` in the formula. | BFLOAT16, FLOAT16, FLOAT32   | ND     |
| target     | Input                  | Ground-truth label, corresponding to `target` in the formula. | BFLOAT16, FLOAT16, FLOAT32   | ND     |
| y          | Output                 | Computed output gradient, corresponding to `y` in the formula. Its shape is the same as that of `input`. | BFLOAT16, FLOAT16, FLOAT32   | ND     |
| reduction  | Optional attribute     | Specifies the reduction to be applied to the output. The default value is "mean". Supports "none", "mean", "sum", and "batchmean". | STRING                   | -      |
| log_target | Optional attribute     | Specifies whether to convert `target` to log space. The default value is false. | BOOL                     | -      |

## Constraints

- The data format supports only ND.
- When the operator is called through the operator IR (GE graph mode or direct Kernel invocation), the data types of `grad`, `input`, `target`, and `y` must be the same, supporting only BFLOAT16, FLOAT16, and FLOAT; otherwise the tiling stage reports an error. When calling the aclnn API, the data type of `out` only needs to be in the supported list and convertible from the data type of `self`.
- The shape of `input` must be the same as the shape of `y`.
- The shapes of `input` and `target` must satisfy the broadcast relationship, and the shape of `grad` must be able to broadcast to the broadcast result of `input` and `target`. Otherwise, ACLNN_ERR_PARAM_INVALID (161002) is returned when calling the aclnn API.
- The ranks of `grad`, `input`, `target`, and `y` must not exceed 8.
- The `reduction` value range: the operator IR supports "none", "mean", "sum", and "batchmean"; the aclnn API supports integers 0, 1, 2, 3; other values return ACLNN_ERR_PARAM_INVALID (161002).
- When `reduction` is "mean" or "batchmean", `input` must not be an empty Tensor (containing a dimension with 0 elements); otherwise the tiling stage reports an error.
- Empty Tensor (containing zero-length dimensions or with a total element count of 0): when the operator is called through the operator IR (GE graph mode or direct Kernel invocation), a request whose `input` is an empty Tensor fails at the tiling stage (also when `reduction` is "none" or "sum") without dispatching device computation; when calling the aclnn API, the first-phase API returns ACLNN_SUCCESS with workspaceSize of 0 without dispatching device computation, and the content of `y` retains the pre-call memory content.
- Dynamic shape: the operator definition declares dynamic shape and dynamic rank support. Through the aclnn API, all input shapes must be determined; unknown dimensions are not accepted.
- When `log_target` is `true`, the computation contains `exp(target)`: on <term>Ascend 950PR&950DT products</term>, exp is computed in FP32 precision (input is first converted to FP32, result converted back to the input type), with an overflow threshold of approximately 88.72 (exp(target) is inf when target > ~88.72); whether the final output is inf depends on whether exp(target) x grad x scaling exceeds the output data type's representable range, not solely on the target input domain.
- Subnormal inputs participate in computation per IEEE 754 semantics, with intermediate computation performed in FLOAT precision.
- Deterministic computation: KlDivLossGrad defaults to a deterministic implementation.

## Usage

| Calling Method | Sample Code                                                 | Description                                                  |
| :------------- | :---------------------------------------------------------- | :----------------------------------------------------------- |
| aclnn API      | [test_aclnn_kl_div_loss_grad.cpp](examples/test_aclnn_kl_div_loss_grad.cpp) | Calls the KlDivLossGrad operator through the [aclnnKlDivBackward](docs/aclnnKlDivBackward_en.md) interface. |
| GE graph mode | -                                                           | Calls the KlDivLossGrad operator by composing the graph through the [operator IR](op_graph/kl_div_loss_grad_proto.h). |
