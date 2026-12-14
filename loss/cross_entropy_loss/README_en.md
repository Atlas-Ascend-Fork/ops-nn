# CrossEntropyLoss

English | [简体中文](./README.md)

## Applicable Products

| Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: computes the cross entropy loss of the input.
- Formula:

  When label_smoothing is 0, the cross entropy loss is computed as follows (x in the formula corresponds to the input `input`, and y corresponds to the input `target`):

  $$
  l_n = -weight_{y_n}*log\frac{exp(x_{n,y_n})}{\sum_{c=1}^Cexp(x_{n,c})}*1\{y_n\ !=\ ignore\_index \}
  $$

  $$
  loss=\begin{cases}\sum_{n=1}^N\frac{1}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignore\_index \}}l_n,&\text{if reduction = 'mean'} \\\sum_{n=1}^Nl_n,&\text {if reduction = 'sum'}\\\{l_0,l_1,...,l_{N-1}\},&\text{if reduction = 'none'}\end{cases}
  $$

  The log_prob is computed as follows:

  $$
  lse_n = log\sum_{c=1}^{C}exp(x_{n,c})
  $$

  $$
  logProb_{n,c} = x_{n,c} - lse_n
  $$

  When label_smoothing is not 0, the loss interpolates between the result above and the uniform-distribution smoothing term. The smoothing term is:

  $$
  smooth_n = -\sum_{c=1}^{C}weight_c*logProb_{n,c}*1\{y_n\ !=\ ignore\_index \}
  $$

  The loss under each reduction is:

  $$
  loss=\begin{cases}(1-label\_smoothing)*mean_n+\frac{label\_smoothing}{C}*\frac{\sum_{n=1}^Nsmooth_n}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignore\_index \}},&\text{if reduction = 'mean'} \\(1-label\_smoothing)*\sum_{n=1}^Nl_n+\frac{label\_smoothing}{C}*\sum_{n=1}^Nsmooth_n,&\text{if reduction = 'sum'}\\(1-label\_smoothing)*l_n+\frac{label\_smoothing}{C}*smooth_n,&\text{if reduction = 'none'}\end{cases}
  $$

  where $mean_n$ is the reduced result of the formula above when reduction = 'mean'.

  The zloss formula is (not implemented in the current version; provided only as the interface semantics):

  $$
  zloss_n = lse\_square\_scale\_for\_zloss *（lse_n）^2
  $$

  where N is the batch size and C is the number of classes.

## Parameters

Parameter names and their order are consistent with the operator definition (op_host/cross_entropy_loss_def.cpp): inputs, outputs, and then attributes.

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr><th>Parameter</th><th>Input/Output/Attribute</th><th>Description</th><th>Data Type</th><th>Data Format</th></tr>
</thead>
<tbody>
<tr><td>input</td><td>Input</td><td>Logits with shape [N,C], corresponding to x in the formula. N is the batch size and C is the number of classes.</td><td>FLOAT16, BFLOAT16, FLOAT32</td><td>ND</td></tr>
<tr><td>target</td><td>Input</td><td>Class label indices with shape [N], corresponding to y in the formula. The value range is [0,C); when ignore_index is specified, the value may also equal ignore_index.</td><td>INT32, INT64 (INT32 is supported only on <term>Ascend 950PR&950DT products</term>; only INT64 is supported on <term>Atlas A2/A3 products</term>)</td><td>ND</td></tr>
<tr><td>weight</td><td>Optional input</td><td>Per-class scaling weight with shape [C], corresponding to weight in the formula. Equivalent to all ones when not provided.</td><td>FLOAT32</td><td>ND</td></tr>
<tr><td>loss</td><td>Output</td><td>Loss result, corresponding to loss in the formula. The shape is [N] when reduction is none, and [1] when reduction is mean or sum.</td><td>Same as input</td><td>ND</td></tr>
<tr><td>log_prob</td><td>Output</td><td>logsoftmax result provided to the backward computation, corresponding to logProb in the formula, with the same shape as input, i.e. [N,C].</td><td>Same as input</td><td>ND</td></tr>
<tr><td>zloss</td><td>Output</td><td>Auxiliary loss, corresponding to zloss in the formula, with a fixed shape of [1]. The zloss feature is not implemented in the current version; this output is a reserved output of a fixed placeholder shape, the operator does not write its content, and its value is undefined.</td><td>Same as input</td><td>ND</td></tr>
<tr><td>lse_for_zloss</td><td>Output</td><td>Tensor provided to the backward computation in the zloss scenario, corresponding to lse in the formula, with a fixed shape of [1]. The zloss feature is not implemented in the current version; this output is a reserved output of a fixed placeholder shape, the operator does not write its content, and its value is undefined.</td><td>Same as input</td><td>ND</td></tr>
<tr><td>reduction</td><td>Optional attribute</td><td>Reduction mode of the loss. Valid values are none, mean, and sum. The default value is mean.</td><td>STRING</td><td>-</td></tr>
<tr><td>ignore_index</td><td>Optional attribute</td><td>Specifies the label value to be ignored. The default value is -100. The value of target is a non-negative class label in [0,C); therefore, when ignore_index is negative (including the default value -100), it never equals any target value, i.e. no sample is ignored; when it is non-negative, samples whose target equals this value are ignored.</td><td>INT</td><td>-</td></tr>
<tr><td>label_smoothing</td><td>Optional attribute</td><td>Smoothing amount when computing the loss. The value range is [0.0,1.0]. The default value is 0.0.</td><td>FLOAT</td><td>-</td></tr>
<tr><td>lse_square_scale_for_zloss</td><td>Optional attribute</td><td>Scale required by the zloss computation. The default value is 0.0. The zloss feature is not implemented in the current version; this attribute takes no effect and is not validated.</td><td>FLOAT</td><td>-</td></tr>
<tr><td>return_zloss</td><td>Optional attribute</td><td>Controls whether to return the zloss output. The default value is false. The zloss feature is not implemented in the current version; this attribute takes no effect.</td><td>BOOL</td><td>-</td></tr>
</tbody>
</table>

## Constraints

- target supports only class label indices, and probability inputs are not supported.
- input must be rank-2 of [N,C], and target must be rank-1 of [N] with dim 0 equal to dim 0 of input; when weight is provided, it must be rank-1 of [C]. Broadcasting is not supported.
- The data type of weight is fixed to FLOAT32 and does not change with the data type of input.
- The four outputs have the same data type as input; outputs are required to be contiguous tensors.
- On the <term>Ascend 950PR&950DT products</term>, when target is of the int32 type, the value of ignore_index must not be greater than 2147483647. Otherwise, validation fails.
- The zloss feature is not implemented in the current version: the attributes lse_square_scale_for_zloss and return_zloss take no effect (lse_square_scale_for_zloss is not validated and its value does not affect the result); the outputs zloss and lse_for_zloss are reserved outputs of placeholder shapes, must be passed in with the contract shape, but the operator does not write their content, and their values are undefined and must not be used as computation results.

### Empty Tensors and Zero-length Dimensions

- With the dynamic shape declaration (both DynamicShapeSupportFlag and DynamicRankSupportFlag are true), shape derivation does not reject inputs with N=0 or C=0. When N=0, loss is an empty tensor (shape [0]) if reduction is none, and log_prob is an empty tensor (shape [0,C]).
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, when N=0 (with C greater than 0 or equal to 0), the operator performs no actual computation, and loss[0] is NaN when reduction is mean and 0 when reduction is sum; when N is not 0 and C=0, error code 561002 is returned.
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, for inputs with N=0 or C=0, the behavior apart from the output shapes above is not covered by in-repo test cases, and callers should not rely on any specific behavior.
- None of these boundary inputs is covered by in-repo test cases.

### Dynamic Shape and Dynamic Rank

- The operator declares support for dynamic shape and dynamic rank (both DynamicShapeSupportFlag and DynamicRankSupportFlag are true).
- When the input has an unknown rank (-2), loss and log_prob are also derived as unknown rank; after concretization they must still satisfy the rank-2/rank-1 constraints above, otherwise shape derivation returns a validation failure.
- With dynamic shapes, reduction determines the shape of loss: [N] for none, and [1] for mean/sum.

### Numerical Behavior

- The computation is performed in FLOAT32 precision, and logsoftmax uses the numerically stable form of subtracting the maximum; FLOAT16 and BFLOAT16 inputs are first converted to FLOAT32 for computation, and the output is converted back to the input type.
- When the reduction is mean and the sum of valid weights is 0 (for example, all samples are ignored by ignore_index), the result is NaN (consistent with the divide-by-zero semantics).
- Other numerical boundaries (propagation of NaN/±Inf in input, behavior of N=0 or C=0) are not covered by in-repo test cases and are not declared here.

### Error and Rejection Conditions

The following conditions are validated by shape derivation and tiling. In GE graph mode a failure status is returned; in aclnn calls the corresponding error code is returned (see the Return Values section of [aclnnCrossEntropyLoss](docs/aclnnCrossEntropyLoss_en.md)).

| Rejection condition | Description |
| --- | --- |
| The data type of input is not in {FLOAT16, FLOAT32, BFLOAT16} | Data type validation failure |
| The data type of target is not in the supported range ({INT32, INT64} on <term>Ascend 950PR&950DT products</term>; {INT64} on <term>Atlas A2/A3 products</term>) | Data type validation failure |
| The data type of weight is not FLOAT32 | Data type validation failure |
| The rank of input is not 2, or the rank of target is not 1 | Shape validation failure |
| Dim 0 of target is not equal to dim 0 of input | Shape validation failure |
| Dim 0 of weight is not equal to dim 1 of input | Shape validation failure |
| N of input is not 0 while C is 0 | Shape validation failure |
| The shape of lossOut is inconsistent with reduction (should equal dim 0 of input when reduction is "none"; otherwise [1]) | Shape validation failure |
| When reduction is not "none", the element count of zlossOut is not 1 (an element count of 0 means this output is not needed and the check is skipped) | Shape validation failure |
| When target is of the int32 type, ignore_index is greater than 2147483647 (only on <term>Ascend 950PR&950DT products</term>) | Attribute value validation failure |
| reduction is not in {none, mean, sum} | Attribute value validation failure |
| label_smoothing is not in [0.0, 1.0] | Attribute value validation failure |

## Invocation Description

<table style="table-layout: fixed; width: 1000px">
<colgroup><col style="width: 180px"><col style="width: 220px"><col style="width: 600px"></colgroup>
<thead><tr><th>Invocation method</th><th>Sample code</th><th>Description</th></tr></thead>
<tbody>
<tr><td>aclnn API</td><td><a href="examples/test_aclnn_cross_entropy_loss.cpp">test_aclnn_cross_entropy_loss</a></td><td>Invoke the CrossEntropyLoss operator through the [aclnnCrossEntropyLoss](docs/aclnnCrossEntropyLoss_en.md) interface.</td></tr>
<tr><td>GE graph mode</td><td>-</td><td>Invoke the CrossEntropyLoss operator by building a graph through the <a href="op_graph/cross_entropy_loss_proto.h">operator IR</a>.</td></tr>
</tbody>
</table>
