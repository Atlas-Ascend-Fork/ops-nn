# MaxPoolWithArgmaxV3

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>                   |     √    |
|  <term>Ascend 950PR&950DT products</term>                   |     √    |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>   |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>                   |     ×    |
|  <term>Atlas inference products</term>                           |     ×    |
|  <term>Atlas training products</term>                           |     ×    |

## Function

- Operator function: computes the 2D max pooling operation on the input data.

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x</td>
      <td>Input</td>
      <td>Input 3D or 4D tensor.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Size of the pooling window, with a length of 2, and all array elements must be greater than 0.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Stride of the sliding window, with a length of 2, and all array elements must be greater than 0.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>Attribute</td>
      <td>Number of layers padded on each edge, with a length of 2; each element must satisfy 0 <= pads[i] <= ksize[i] / 2.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Attribute</td>
      <td>Specifies the data type of the argmax output, supporting int32(3) or int64(9). The default value is int32(3).</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dilation</td>
      <td>Attribute</td>
      <td>Controls the element stride within the window, with a length of 2, and all array elements must be greater than 0. The default value is {1, 1}.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>Attribute</td>
      <td>Rounding method for computing the output shape. When true, ceil rounding is used; when false, floor rounding is used. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Attribute</td>
      <td>Data format, supporting "NCHW" or "NHWC". The default value is "NCHW".</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Pooled maximum value tensor, of the same type as the input x.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>argmax</td>
      <td>Output</td>
      <td>Index positions corresponding to the maximum values; the shape is the same as y.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- **Value range restrictions:**
  - x: the total number of elements must be greater than 0; input data formats support ND, NCHW, and NHWC.
  - data_format: for 3D inputs, NCHW is handled as CHW and NHWC as HWC.
  - The shapes of y and argmax must be the same, and the H and W dimensions of the output must be greater than 0.
  - When argmax is int32, H*W-1 of input x must not exceed INT32_MAX(2147483647); otherwise, use dtype=9(int64).

## Invocation Description

| Invocation method | Sample code                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_max_pool_with_argmax_v3](examples/arch35/test_aclnn_max_pool_with_argmax_v3.cpp) | Calls the MaxPoolWithArgmaxV3 operator through the [aclnnMaxPool2dWithIndices](../max_pool3d_with_argmax_v2/docs/aclnnMaxPool2dWithIndices_en.md) interface. |
| GE graph mode | [test_geir_max_pool_with_argmax_v3](examples/arch35/test_geir_max_pool_with_argmax_v3.cpp) | Calls the MaxPoolWithArgmaxV3 operator by building the graph through the [operator IR](op_graph/max_pool_with_argmax_v3_proto.h). |
