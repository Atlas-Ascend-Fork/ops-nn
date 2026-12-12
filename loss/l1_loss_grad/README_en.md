# L1LossGrad

English | [简体中文](./README.md)

## Applicable Products

| Product                                                      | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                           |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>                               |    √     |
| <term>Atlas A2 products</term>                               |    √     |
| <term>Atlas 200I/500 A2 inference products</term>            |    ×     |
| <term>Atlas inference products</term>                        |    √     |
| <term>Atlas training products</term>                         |    √     |

## Function

- Operator function: Computes the gradient of the L1 loss (mean absolute error) with respect to the input predict.

- Formula:

  $$
  y = sign(predict - label) \times grads
  $$

  where sign(x) denotes the sign function of x:
  $$
  sign(x) =\begin{cases}
  1,& x>0 \\
  0,& x=0 \\
  -1,& x<0
  \end{cases}
  $$

  reduction is inherited from the forward loss and specifies the reduction mode of the loss: 'mean' divides each gradient element by the total number of elements; 'none' and 'sum' perform no extra scaling. In all three modes, the output y retains the broadcast shape of grads, predict and label.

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
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>Input</td>
      <td><ul><li>Backward input gradient, grad in the formula.</li><li>The data type must satisfy the deduction rules with predict and label; the shape must satisfy the broadcast relationship (0-8 dimensions, 0 dimension means scalar). Non-contiguous tensors are supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>predict</td>
      <td>Input</td>
      <td><ul><li>Forward input tensor, predict in the formula.</li><li>The data type must satisfy the deduction rules with grad and label; the shape must satisfy the broadcast relationship (0-8 dimensions). Non-contiguous tensors are supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label</td>
      <td>Input</td>
      <td><ul><li>Ground truth label, label in the formula.</li><li>The data type must satisfy the deduction rules with grad and predict; the shape must satisfy the broadcast relationship (0-8 dimensions). Non-contiguous tensors are supported.</li></ul></td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Optional input</td>
      <td><ul><li>Per-class scaling weight, weight in the formula.</li><li>Default: all 1.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>Optional attribute</td>
      <td><ul><li>Specifies the reduction mode; the default value is "mean", valid values are "none", "mean", "sum".</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td><ul><li>Gradient computation result, y in the formula; the shape is the broadcast result of grad, predict, and label.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: data types support BFLOAT16, FLOAT16, FLOAT32.
- <term>Atlas inference products</term>, <term>Atlas training products</term>: data types support FLOAT16, FLOAT32; BFLOAT16 is not supported.


## Constraints

### Parameter Name Mapping

The aclnn interface parameter names of this operator differ from the operator prototype (IR) port names. The mapping is as follows:

| aclnn interface parameter name | IR port name | Description |
|:---|:---|:---|
| gradOutput | grads | Backward gradient input |
| self | predict | Predicted value |
| target | label | Real label |
| gradInput | y | Output gradient |

### Paths and Product Support Scope

- This operator delivers two invocation paths: graph mode (REG_OP(L1LossGrad)) and aclnn direct invocation (aclnnL1LossBackward). The "Applicable Products" above is the support scope of the aclnn path.
- The kernel binary covers the same product lines as the "Applicable Products" table (see COMPUTE_UNITS in op_kernel/CMakeLists.txt). The product × dtype support range follows the product differences of each parameter in "Parameters"; Atlas inference/training products degrade to FLOAT16 and FLOAT32 when used through the aclnn path.

### Data Type and Dimensions

- The data types of gradOutput, self, and target must satisfy the [mutual deduction relationship](../../docs/en/context/deduction_relationship.md). The deduction result must be within the supported data type range of the corresponding product and must be castable to the data type of gradInput; otherwise, 161002 is returned.
- The shapes of all inputs and outputs support 0-8 dimensions, where 0 dimension means a scalar input. More than 8 dimensions returns 161002.
- The reduction value ranges from 0('none'), 1('mean'), to 2('sum'). A value out of this range returns 161002.

### Empty Tensor

When any of gradOutput, self, and target is an empty tensor (including an axis with a length of 0), the two invocation paths behave differently. Confirm the actual path in use:

- aclnn path: aclnnL1LossBackwardGetWorkspaceSize returns success and workspaceSize is 0. No data is written to gradInput, and gradInput keeps the memory content before the invocation.
- Graph mode/kernel direct invocation path: The current implementation rejects empty tensor input and returns a failure in the tiling phase.

The difference above is the actual behavior of the current implementation. Do not assume that the two paths handle empty tensors consistently.

### inf/nan Input

The output behavior is undefined when the input contains inf or nan. This operator provides no guarantee.

### Dynamic Shape and Dynamic Rank

The operator registers the dynamic shape and dynamic rank capability flags (DynamicShapeSupportFlag and DynamicRankSupportFlag), but the public semantics of the dynamic dimension flag -1 and the dynamic rank flag -2 are undefined and not recommended to rely on.

### Data Format

- The data format only declares ND support.
- For the aclnn path, non-ND storage formats (such as FRACTAL_NZ and NCHW) are not rejected. A warning log is printed only in the FRACTAL_NZ scenario, and the precision of the computation result is not guaranteed.

### Non-contiguous Tensor

- aclnn path: Non-contiguous tensors are supported. Internally, the interface converts gradOutput, self, and target once each, writes back the output through ViewCopy, and gradInput can also be a non-contiguous tensor. The description about non-contiguous tensors in "Parameters" above applies only to this path.
- Graph mode (REG_OP)/kernel direct invocation path: The public contract does not declare non-contiguous tensor support, and the current kernel test cases cover only contiguous tensors. The non-contiguous support degree of this path is undefined.

### Deterministic Computation

- aclnnL1LossBackward is deterministic by default.

## Invocation Description

| Invocation method | Sample code                                                 | Description                                                  |
| :---------------- | :---------------------------------------------------------- | :----------------------------------------------------------- |
| aclnn API         | [test_aclnn_l1_loss_grad.cpp](examples/test_aclnn_l1_loss_grad.cpp) | Invokes the L1LossGrad operator through the [aclnnL1LossBackward](docs/aclnnL1LossBackward_en.md) interface. |
| GE graph mode     | -                                                           | Invokes the L1LossGrad operator by constructing a graph through the [operator IR](op_graph/l1_loss_grad_proto.h) (REG_OP(L1LossGrad)). |
