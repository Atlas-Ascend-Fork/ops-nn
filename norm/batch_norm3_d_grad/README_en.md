# BatchNorm3DGrad

English | [简体中文](./README.md)

## Applicable Products

|Product | Support |
|---|---|
|<term>Ascend 960DT products</term>|√|
|<term>Ascend 950PR&950DT products</term>|√|
|<term>Atlas A3 products</term>|√|
|<term>Atlas A2 products</term>|√|
|<term>Atlas 200I/500 A2 inference products</term>|√|
|<term>Atlas inference products</term>|√|
|<term>Atlas training products</term>|√|

## Function

BatchNorm3DGrad computes the backward gradients of BatchNorm3D and outputs the input gradient, the scale gradient, the offset gradient, and auxiliary outputs.

The input supports 4D/5D tensors and the NCDHW/NCHW/NHWC/NDHWC formats.

## Parameters

|Parameter name|Input/Output/Attribute|Description|Data type|Data format|
|---|---|---|---|---|
|y_backprop|Input|Backpropagation gradient.|FLOAT16, FLOAT32|NCDHW, NCHW, NHWC, NDHWC|
|x|Input|Forward input.|FLOAT16, FLOAT32|NCDHW, NCHW, NHWC, NDHWC|
|scale|Input|Channel scaling coefficient.|FLOAT32|ND|
|reserve_space_1|Input|Mean saved in the forward pass.|FLOAT32|ND|
|reserve_space_2|Input|Reciprocal of the standard deviation or an equivalent statistic saved in the forward pass.|FLOAT32|ND|
|x_backprop|Output|Input gradient.|FLOAT16, FLOAT32|NCDHW, NCHW, NHWC, NDHWC|
|scale_backprop|Output|Scale gradient.|FLOAT32|ND|
|offset_backprop|Output|Offset gradient.|FLOAT32|ND|
|reserve_space_4|Output|Auxiliary output.|FLOAT32|ND|
|reserve_space_5|Output|Auxiliary output.|FLOAT32|ND|
|epsilon|Attribute|The default value is 0.0001.|FLOAT32|-|
|data_format|Attribute|The default value is NCDHW.|STRING|-|
|is_training|Attribute|The default value is true.|BOOL|-|

## Constraints

- The shape of `y_backprop` is the same as that of `x`.
- `scale`, `reserve_space_1`, and `reserve_space_2` are all 1D, with a length equal to C.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| Graph-mode invocation | [test_geir_batch_norm3d_grad](examples/test_geir_batch_norm3d_grad.cpp) | Calls the BatchNorm3DGrad operator by building a graph through [operator IR](op_graph/batch_norm3_d_grad_proto.h). |
