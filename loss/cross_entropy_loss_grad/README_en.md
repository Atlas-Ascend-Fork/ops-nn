# CrossEntropyLossGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- **Operator function**: Backpropagation of aclnnCrossEntropyLoss.
- **Formula**:
  $$
  ignoreMask_{target(t)}=\begin{cases}
  1, &target(t) ≠ ignoreIndex \\
  0, &target(t) = ignoreIndex
  \end{cases}
  $$

  $$
  smoothLossGrad=\begin{cases}
  grad / sum(weight_{target}* ignoreMask) * labelSmoothing / C, &reduction = mean \\
  grad * labelSmoothing / C, &reduction = sum \\
  grad * labelSmoothing / C, &reduction = none
  \end{cases}
  $$

  $$
  lossOutGrad=\begin{cases}
  grad * (1-labelSmoothing) / sum(weight_{target}* ignoreMask) * ignoreMask, &reduction = mean \\
  grad * (1-labelSmoothing) * ignoreMask, &reduction = sum \\
  grad * (1-labelSmoothing) * ignoreMask, &reduction = none
  \end{cases}
  $$

  $$
  nllLossGrad = lossOutGrad * weight_{target}
  $$

  $$
  logSoftmaxGradLossOutSubPart = exp(logProb) * nllLossGrad
  $$

  $$
  predictionsGradLossOut_{ij}=\begin{cases}
  nllLossGrad_i, & j=target(i)  \\
  0, & j ≠ target(i)
  \end{cases}
  $$

  $$
  predictionsGradLossOut = logSoftmaxGradLossOutSubPart - predictionsGradLossOut
  $$

  $$
  smoothLossGrad = smoothLossGrad * ignoreMask
  $$

  $$
  logSoftmaxGradSmoothLoss = smoothLossGrad * weight
  $$

  $$
  predictionsGradSmoothLoss = exp(logProb) * sum(logSoftmaxGradSmoothLoss) - logSoftmaxGradSmoothLoss
  $$

  Output in the scenario without zloss:

  $$
  xGrad_{out} = predictionsGradLossOut + predictionsGradSmoothLoss
  $$

  zloss scenario:

  $$
  gradZ=\begin{cases}
  grad + gradZloss, & gradZloss is passed  \\
  grad, & gradZloss is not passed
  \end{cases}
  $$

  $$
  zlossGrad=\begin{cases}
  gradZ / sum(ignoreMask), & reduction = mean  \\
  gradZ, & reduction = sum \\
  gradZ, & reduction = none
  \end{cases}
  $$

  $$
  lseGrad = 2 * lseSquareScaleForZloss * lseForZloss * ignoreMask * zlossGrad
  $$

  $$
  zlossOutputGrad = exp(logProb) * lseGrad
  $$

  Output in the zloss scenario:

  $$
  xGrad_{out} = xGrad_{out} + zlossOutputGrad
  $$

## Parameters

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>Input</td>
      <td><ul>Gradient of the forward output loss, grad in the formula.</ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>logProb</td>
      <td>Input</td>
      <td><ul>logSoftmax computation result of the forward input, logProb in the formula.</ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>Input</td>
      <td><ul><li>Class indexes, target in the formula.</li><li>Value range is [0, C). When ignoreIndex is greater than or equal to 0, the value may also equal ignoreIndex.</li></ul></td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Optional input</td>
      <td><ul><li>Scale weight specified for each class, weight in the formula.</li><li>Default: all 1.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradZloss</td>
      <td>Optional input</td>
      <td><ul><li>Gradient of the forward output zloss, gradZloss in the formula.</li><li>Reserved parameter, currently takes no effect; passing it is not required.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lseForZloss</td>
      <td>Optional input</td>
      <td><ul><li>zloss-related input. If lse_square_scale_for_zloss is non-zero, the forward additionally outputs the lse_for_zloss intermediate result for the backward to compute lse, lseForZloss in the formula.</li><li>Reserved parameter, currently takes no effect; passing it is not required.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>Optional attribute</td>
      <td><ul><li>Specifies the reduction mode to apply to the output.</li><li>Default value: "mean".</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ignoreIndex</td>
      <td>Optional attribute</td>
      <td><ul><li>Specifies the ignored label value.</li><li>Default value: -100.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>labelSmoothing</td>
      <td>Optional attribute</td>
      <td><ul><li>Smoothing amount when computing the loss.</li><li>Value range is [0.0, 1.0]; 0.0 means no smoothing.</li><li>Default value: 0.0.</li><li>Operator attribute type is Float; the aclnn API takes a double parameter which is internally converted to float (the docs entry is DOUBLE).</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>lseSquareScaleForZloss</td>
      <td>Optional attribute</td>
      <td><ul><li>Scale required for the zloss computation.</li><li>Reserved parameter, currently takes no effect; passing 0.0 is sufficient.</li><li>Default value: 0.0.</li><li>Operator attribute type is Float; the aclnn API takes a double parameter which is internally converted to float (the docs entry is DOUBLE).</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td><ul>Gradient computation result, corresponding to out in the formula.</ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: target supports only INT64.
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: labelSmoothing supports only 0.0.

## Constraints

  - target supports only class label indexes, and probability inputs are not supported.
  - On <term>Ascend 950PR&950DT products</term>, when target is of the int32 type, the value of ignoreIndex must not be greater than 2147483647. Otherwise, validation fails.
  - The data types of grad, logProb, gradZloss, lseForZloss, and out must be the same.
  - The shape of weight must equal the second dimension of logProb (i.e., C); when not provided, it is treated as all ones.
  - ignoreIndex takes effect only when its value is greater than or equal to 0. When the value is negative, no row is masked, and the values of target must still fall within [0, C).
  - Reserved parameters currently take no effect: passing gradZloss, lseForZloss, or setting lseSquareScaleForZloss to a non-zero value does not change the computation result.
  - Empty tensor: when the element count of logProb is 0 (N is 0 or C is 0), the operator takes the empty-tensor early-return path, returning directly with out being an empty tensor of the same shape as logProb, without computation; gradLoss/target must satisfy their respective shape constraints (both are correspondingly empty tensors when N is 0) and do not participate in computation.
  - Non-contiguous tensor: all inputs support non-contiguous tensors; the operator internally converts them to contiguous memory for computation; the output must be a contiguous tensor.
  - Dynamic shape: <term>Ascend 950PR&950DT products</term> support unknown dimensions (-1) and unknown rank (-2) in input descriptions; after concretization, the shape constraints of each parameter in the parameter description must still be satisfied.
  - Value domain: inputs are required to be finite values. When grad, logProb, or weight contain inf, nan, or floating-point boundary values (such as the type maximum or minimum normal number), the output is not guaranteed to match the reference implementation.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_cross_entropy_loss_grad](examples/test_aclnn_cross_entropy_loss_grad.cpp) | Calls the CrossEntropyLossGrad operator through the [aclnnCrossEntropyLossGrad](docs/aclnnCrossEntropyLossGrad_en.md) interface. |
| GE graph mode  | - | Calls the CrossEntropyLossGrad operator by building a graph through the <a href="op_graph/cross_entropy_loss_grad_proto.h">operator IR</a>. |
