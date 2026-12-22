# AvgPoolGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
| <term>Ascend 960DT products</term>                     |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                     |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                             |    ×     |

## Function

- Description:
Backpropagation of 2D average pooling, which computes the input gradient of the forward propagation of 2D average pooling.

- Formula:
  - For the output gradient of forward average pooling, compute the gradient of the original input:

    $$
    out\_grad(i,j) = \frac{1}{divisor} \sum_{k \in pooling\_window} input\_grad(k)
    $$

    divisor is the pooling window size.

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
      <td>orig_input_shape</td>
      <td>Input</td>
      <td>Shape of the original input, describing the input dimensions of the forward AvgPool: [C,H,W] for NCHW or [H,W,C] for NHWC when 3D, and [N,C,H,W] for NCHW or [N,H,W,C] for NHWC when 4D.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_grad</td>
      <td>Input</td>
      <td>Gradient tensor of the average pooling output.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Size of the pooling window, with length 4 and values greater than 0.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Stride of the sliding window, with length 4 and values greater than 0.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>Attribute</td>
      <td>Type of the padding algorithm. "VALID" and "SAME" are supported.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Attribute</td>
      <td>Data format. "NCHW" and "NHWC" are supported. Default: "NHWC".</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out_grad</td>
      <td>Output</td>
      <td>Output gradient tensor, with the same shape as described by the orig_input_shape tensor.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- **Value range restrictions:**
  - orig_input_shape: must be a 1D tensor of length 3 or 4, describing the original input shape: [C,H,W] for NCHW or [H,W,C] for NHWC when 3D, and [N,C,H,W] for NCHW or [N,H,W,C] for NHWC when 4D.
  - input_grad: 3D or 4D tensor, supporting FLOAT16, FLOAT, and BFLOAT16 types.
  - ksize: length 4, must be greater than 0; for NCHW, ksize[0] and ksize[1] must be 1; for NHWC, ksize[0] and ksize[3] must be 1.
  - strides: length 4, must be greater than 0; for NCHW, strides[0] and strides[1] must be 1; for NHWC, strides[0] and strides[3] must be 1.
  - padding: only "VALID" and "SAME" are supported.
  - data_format: "NCHW" and "NHWC" are supported.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_avg_pool_grad.cpp](examples/arch35/test_geir_avg_pool_grad.cpp) | Invokes the AvgPoolGrad operator by constructing a graph with IR [AvgPoolGrad](op_graph/avg_pool_grad_proto.h). |
