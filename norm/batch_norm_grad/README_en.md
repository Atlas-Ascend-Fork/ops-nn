# BatchNormGrad

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function Description

- Operator function: computes the gradients of BatchNorm for backpropagation, producing the gradient of input x and the gradients of scale and offset.
- Inputs y_backprop and x, and output x_backprop, support FLOAT, FLOAT16 and BF16; the remaining inputs and outputs are FLOAT.
- Computation formulas (`dy` denotes y_backprop, `γ` denotes scale, `m` denotes the number of elements in each channel, and `Σ_R` denotes the summation over all elements within the same channel):

  Training mode (is_training=true, `mean` is taken from reserve_space_1 and `rstd` from reserve_space_2):

  $$
  \hat{x} = (x - mean) \times rstd
  $$

  $$
  scale\_backprop = \sum_R dy \times \hat{x}, \qquad offset\_backprop = \sum_R dy
  $$

  $$
  x\_backprop = \gamma \times rstd \times \left(dy - \frac{\hat{x} \times scale\_backprop + offset\_backprop}{m}\right)
  $$

  Inference mode (is_training=false, `running_mean` is taken from reserve_space_1 and `running_var` from reserve_space_2):

  $$
  rstd = \frac{1}{\sqrt{running\_var + \epsilon}}
  $$

  $$
  x\_backprop = dy \times rstd \times \gamma, \qquad scale\_backprop = \sum_R dy \times (x - running\_mean) \times rstd, \qquad offset\_backprop = \sum_R dy
  $$

## Parameter Description

| Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| y_backprop | Input | Backpropagated gradient of the output. 4D in NCHW and NHWC formats and 5D in NCDHW and NDHWC formats; the ND format is not supported; empty tensors are not supported, and every dimension must be greater than 0. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| x | Input | Input of the forward computation. Its shape and data format are the same as those of y_backprop. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| scale | Input | Scale parameter of the forward computation. 1D tensor with a length equal to the number of channels C. | FLOAT | ND |
| reserve_space_1 | Input | Intermediate value saved by the BatchNorm forward pass, a 1D tensor with a length equal to the number of channels C: the saved mean of x in training mode, and the running mean of x in inference mode. | FLOAT | ND |
| reserve_space_2 | Input | Intermediate value saved by the BatchNorm forward pass, a 1D tensor with a length equal to the number of channels C: the saved inverse standard deviation of x in training mode, and the running variance of x in inference mode. | FLOAT | ND |
| reserve_space_3 | Optional input | Unused placeholder input reserved by the forward computation; not involved in calculations. | FLOAT | ND |
| x_backprop | Output | Gradient of input x. Its shape and data format are the same as those of x. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| scale_backprop | Output | Gradient of scale. 1D tensor with a length equal to the number of channels C. | FLOAT | ND |
| offset_backprop | Output | Gradient of offset. 1D tensor with a length equal to the number of channels C. | FLOAT | ND |
| reserve_space_4 | Output | Unused placeholder output (aligned with the TensorFlow operator FusedBatchNormGradV3), with a fixed 1-D zero-length shape {0}; contains no valid data. | FLOAT | ND |
| reserve_space_5 | Output | Unused placeholder output (aligned with the TensorFlow operator FusedBatchNormGradV3), with a fixed 1-D zero-length shape {0}; contains no valid data. | FLOAT | ND |
| epsilon | Attribute | Numerical stability parameter, default 1e-4. Used only in inference mode and not used in training mode; the operator does not validate its value. | FLOAT | - |
| data_format | Attribute | Retained for framework compatibility, default NHWC; allowed values are NHWC, NCHW, NDHWC and NCDHW. The operator does not determine the data layout based on this attribute; the actual layout is determined by the data format of y_backprop and x. | STRING | - |
| is_training | Attribute | Whether training mode is used, default true. | BOOL | - |
| output_mask | Attribute | Output mask, default {true, false, false}; in inference mode its length must be 3, and the three bits correspond to x_backprop, scale_backprop and offset_backprop in order. Valid only in inference mode, it determines whether x_backprop, scale_backprop and offset_backprop contain actual results; in training mode this attribute does not take effect. | LIST_BOOL | - |

## Constraint Description

- The preceding layer of this operator must be the BatchNorm operator.
- y_backprop, x and x_backprop must have the same number of dimensions, shape, and data format; the ND format, scalar (0D) inputs, and empty tensors are not supported.
- Data types: y_backprop, x and x_backprop must have the same data type; scale, reserve_space_1, reserve_space_2, reserve_space_3, scale_backprop and offset_backprop support only FLOAT32.
- reserve_space_3 is an optional input and is not involved in calculations.
- In inference mode, output_mask must have a length of 3. In training mode, output_mask does not take effect and its length is not validated.
- The operator does not validate the value of epsilon; epsilon is involved in calculations only in inference mode.
- The data layout is determined by the data format of y_backprop and x; the attribute data_format is not involved in layout determination.
- At graph compilation, `-1` is allowed to indicate an unknown dimension and `[-2]` to indicate an unknown rank; before execution, the shape must be concretized to satisfy the above constraints, and an unresolved negative dimension is rejected at the tiling stage.
- Inputs are declared as AutoContiguous: non-contiguous inputs are automatically converted by the framework to a contiguous layout before participating in the calculation.
- In the `Data Types` column of the product lists, only the AI Core of <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> lists bfloat16; the AI Core and AI CPU of Atlas A2/A3 list only float16 and float32.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | - | Invokes the BatchNormGrad operator by building a graph through the [operator IR](./op_graph/batch_norm_grad_proto.h) |
