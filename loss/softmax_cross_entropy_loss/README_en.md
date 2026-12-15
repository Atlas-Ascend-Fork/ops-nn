# SoftmaxCrossEntropyLoss

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     ×    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>     |     ×    |

## Function

- Operator function: computes the categorical cross entropy loss (compatible with the ONNX SoftmaxCrossEntropyLoss operator). A numerically stable log_softmax is applied to scores, and the negative log-probability at the position indicated by labels is collected as the loss. Per-class weighting through weights, sample masking through ignore_index, and three reduction modes (none, sum, and mean) are supported. The log_softmax result log_prop is returned as well.

- Formula:

  Let scores be $x$ (shape $(D_0, \ldots, D_{k-2}, C)$, where the last dimension is the class dimension $C$ and the higher dimensions are flattened into the sample dimension $N$), labels be $y$ (shape $(D_0, \ldots, D_{k-2})$), and weights be $w$ (shape $[C]$). For the $n$-th sample:

  $$
  m_n = \max_{c} x_{n,c}
  $$

  $$
  s_n = \sum_{c=0}^{C-1}\exp(x_{n,c} - m_n)
  $$

  $$
  lse_n = m_n + \log s_n
  $$

  $$
  log\_prop_{n,c} = x_{n,c} - lse_n
  $$

  $$
  W_n = \mathbb{1}\{y_n \neq ignore\_index\} \cdot w_{y_n}
  $$

  $$
  l_n = -W_n \cdot log\_prop_{n,y_n}
  $$

  $$
  loss=\begin{cases}\{l_0, l_1, \ldots, l_{N-1}\}, & \text{if reduction = 'none'} \\ \sum_{n=0}^{N-1} l_n, & \text{if reduction = 'sum'} \\ \sum_{n=0}^{N-1} l_n \Big/ \sum_{n=0}^{N-1} W_n, & \text{if reduction = 'mean'}\end{cases}
  $$

  where $N$ is the number of samples and $C$ is the number of classes; when weights is not provided, $w$ is treated as all ones. A sample masked by ignore_index ($y_n = ignore\_index$) has $W_n=0$, so its loss is 0 and it is not counted in the denominator of the mean reduction.

## Parameters

Parameter names and their order are consistent with the operator definition (op_host/softmax_cross_entropy_loss_def.cpp): inputs, outputs, and then attributes.

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| scores | Input | Unnormalized logits, corresponding to $x$ in the formula, with shape $(D_0, \ldots, D_{k-2}, C)$. The last dimension is the class dimension $C$, and the higher dimensions are flattened into the sample dimension $N$. | FLOAT16, FLOAT32, BFLOAT16 | ND |
| labels | Input | Class index, corresponding to $y$ in the formula, with shape $(D_0, \ldots, D_{k-2})$, which is the same as the shape of scores with the last dimension removed. The value range is $[0, C)$; when ignore_index is specified, the value may also equal ignore_index. | INT32, INT64 | ND |
| weights | Optional input | Per-class weight, corresponding to $w$ in the formula, with shape $[C]$. Equivalent to all ones when not provided. The data type is the same as scores. | FLOAT16, FLOAT32, BFLOAT16 | ND |
| loss | Output | Loss result, corresponding to loss in the formula. The shape is the same as labels when reduction is none, and $[1]$ when reduction is mean or sum. | Same as scores | ND |
| log_prop | Output | log_softmax result, corresponding to log_prop in the formula, with the same shape as scores. | Same as scores | ND |
| ignore_index | Optional attribute | Specifies the label value to be masked. The default value is 0. The loss of a sample whose label equals this value is set to 0, and the sample is not counted in the denominator of the mean reduction. | INT | - |
| reduction | Optional attribute | Reduction mode of loss. Valid values are none, mean, and sum. The default value is mean. | STRING | - |

## Constraints

- The kernel of this operator is written in the PyPTO DSL (op_kernel/softmax_cross_entropy_loss.py), and the host-side tiling is written in AscendC and shares the PyPTO-generated tiling struct and tiling key with the kernel. The operator is registered only for ascend950; the kernel is not compiled for other products (the operator definition and aclnn interface are still delivered in the package, and a call on those products is rejected as unsupported).
- Only the ND format is supported for inputs and outputs. scores, weights, loss, and log_prop share the same data type, one of FLOAT16, FLOAT32, and BFLOAT16; labels supports INT32 and INT64, which can be freely combined with the data type of scores. DOUBLE declared in op_proto is not supported by the implementation in this repository and is rejected by the tiling-stage validation.
- scores must have at least 1 dimension, and its last dimension (the class dimension $C$) must be greater than 0; the rank of labels must equal the rank of scores minus 1, and each dimension of labels must equal the corresponding dimension of scores; when weights is provided, it must be 1-dimensional with shape $[C]$. Broadcasting is not supported.
- The shape and data type of the outputs are derived on the host side: log_prop has the same shape as scores; loss has the same shape as labels when reduction is none and the shape $[1]$ when reduction is mean or sum; loss and log_prop have the same data type as scores.
- Dynamic shape and dynamic rank are supported: when scores or labels has an unknown rank (-2), loss and log_prop are also derived as unknown rank; when either side of a corresponding dimension of labels, weights, and scores is an unknown dimension (-1), the equality comparison of that dimension is skipped. The specific shape relationship is validated by tiling as the fallback, and all dimensions of the input shapes must be determined at the tiling stage.
- Tiling validation fails when reduction is not one of {none, mean, sum}.
- The default value of ignore_index is 0 (consistent with op_proto), which differs from the default value -100 of PyTorch CrossEntropyLoss: when the attribute is not explicitly passed, samples whose label is 0 are masked. Take care when migrating from frameworks such as PyTorch.
- The value range of labels must be guaranteed by the caller: the operator does not validate the element values of labels at runtime, and the behavior of out-of-range values is undefined.
- The computation is performed in FLOAT32 precision, and log_softmax uses the numerically stable form of subtracting the maximum; FLOAT16 and BFLOAT16 inputs are first converted to FLOAT32 for computation, and the output is converted back to the input type.
- When the reduction mode is mean and the sum of valid weights is 0 (for example, all samples are masked by ignore_index), the result is NaN (consistent with the divide-by-zero semantics).
- This operator is delivered as a pre-compiled offline binary, and the build adaptation requires CMake 3.19 or later.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_softmax_cross_entropy_loss.cpp](./examples/test_aclnn_softmax_cross_entropy_loss.cpp) | Invoke the SoftmaxCrossEntropyLoss operator through the aclnnSoftmaxCrossEntropyLossGetWorkspaceSize and aclnnSoftmaxCrossEntropyLoss interfaces. |

Build, install, and run the sample:

```bash
bash build.sh --pkg --soc=ascend950 --ops=softmax_cross_entropy_loss -j16
./build_out/cann-ops-nn-*linux*.run
bash build.sh --run_example softmax_cross_entropy_loss eager cust --vendor_name=custom --soc=ascend950
```

The sample performs a built-in comparison against a double-precision float golden (loss and log_prop), and the expected output is `RESULT: PASS`.
