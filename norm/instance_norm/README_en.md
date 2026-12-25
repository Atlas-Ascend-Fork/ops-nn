# InstanceNorm

English | [简体中文](./README.md)

## Applicable Products

| Product | Supported |
| :--- | :---: |
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: Performs Instance Normalization. Compared with [BatchNorm](../batch_norm_v3/README_en.md), InstanceNorm normalizes over the instances of each sample instead of the whole batch, which makes this function more suitable for processing data such as images.
- Formula:

  $$
  y = {{x-E(x)}\over\sqrt {Var(x) + ε}} * γ + β
  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 372px">
  <col style="width: 213px">
  <col style="width: 105px">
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
      <td><ul><li>Input data for the InstanceNorm computation, corresponding to `x` in the formula.</li><li>Empty tensors are supported. Only the reduction axes support the input value 0; the N dimension and C dimension must be greater than 0.</li><li>The data layout is determined by the data format of input x; the attribute data_format is not involved in layout determination.</li><li>NCHW/NHWC: the shape supports 4D.</li><li>NCDHW/NDHWC: the shape supports 5D.</li><li>ND: the shape supports 2 to 8 dimensions, where the 2nd dimension is fixed to the C axis.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td><ul><li>Empty tensors are not supported.</li><li>A 1D tensor, representing the scale factor (weight) for the InstanceNorm computation, corresponding to `γ` in the formula.</li><li>The data type is the same as x by default; if not, it is explicitly set to FLOAT32.</li><li>The shape is the same as the C axis of input x.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Input</td>
      <td><ul><li>Empty tensors are not supported.</li><li>A 1D tensor, representing the bias for the InstanceNorm computation, corresponding to `β` in the formula.</li><li>The data type and shape are the same as input gamma.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Optional attribute</td>
      <td><ul><li>Reserved for framework compatibility. Values: "NCHW", "NHWC", "NCDHW", "NDHWC", and "ND". The default value is NDHWC.</li><li>The operator does not use this attribute to determine the data layout; the actual layout is determined by the data format of input x.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>Value added to the variance to avoid division by zero. It corresponds to `ε` in the formula.</li><li>Default value: 1e-6.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td><ul><li>Empty tensors are supported.</li><li>Output result of InstanceNorm, corresponding to `y` in the formula.</li><li>The shape, data type, and data format are the same as those of input x.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>Output</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Mean of InstanceNorm, corresponding to `E(x)` in the formula.</li><li>The data type is the same as gamma.</li><li>The shape and input x satisfy a <a href="../../docs/en/context/broadcast_relationship.md">broadcast relationship</a> (the number of shape dimensions is the same as input x, the sizes of non-reduction axes are the same as input x, and the sizes of reduction axes are 1).</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>Output</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Variance of InstanceNorm, corresponding to `Var(x)` in the formula.</li><li>The data type and shape are the same as input mean.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

## Constraints

- Empty tensors are supported: only the reduction axes can be 0, and the N dimension (1st dimension) and C dimension must be greater than 0. The reduction axes are the 3rd dimension through the last dimension in NCHW, NCDHW, and ND formats (there is no reduction axis when ND is 2D), and the 2nd dimension through the second-to-last dimension in NHWC and NDHWC formats. When a reduction axis is 0, output y is an empty tensor, and outputs mean and variance are filled with NaN.
- The data format of the input x supports only NCHW, NHWC, NCDHW, NDHWC, and ND; other formats are rejected at the tiling stage.
- The number of dimensions is determined by the data format of input x: 4 for NCHW and NHWC, 5 for NCDHW and NDHWC, and 2 to 8 for ND. In NCHW, NCDHW, and ND formats, the 2nd dimension (index 1) is the channel dimension C; in NHWC and NDHWC formats, the last dimension is the channel dimension C.
- The number of dimensions, shape, data format, and data type of output y are the same as those of input x.
- gamma and beta are 1D tensors whose length equals the number of channels C; empty tensors are not supported.
- Data types: the data type of gamma is the same as that of x or is FLOAT32; beta has the same data type as gamma; mean and variance have the same data type as gamma.
- Outputs mean and variance have the same number of dimensions as x: the 1st dimension equals N, the channel dimension equals C, and all other dimensions are 1; empty tensors are not supported.
- Output mean is the mean over the reduction axes, and output variance is the biased variance (divided by the number of elements on the reduction axes, without Bessel's correction). Internal computation is performed in FLOAT32; when the output is converted to FLOAT16 or BFLOAT16, round-to-nearest-even is applied without saturation; the handling of subnormal numbers in the input is not guaranteed.
- The operator does not validate the value of epsilon; the caller must ensure that the value is valid.
- The data layout is determined by the data format of input x; the attribute data_format is not involved in layout determination.
- At graph compilation, `-1` is allowed to indicate an unknown dimension and `[-2]` to indicate an unknown rank; before execution, the shape must be concretized to satisfy the preceding constraints, and unresolved negative dimensions are rejected at the tiling stage.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_instance_norm](./examples/test_geir_instance_norm.cpp) | Calls the InstanceNorm operator by building a graph with the [operator IR](op_graph/instance_norm_proto.h). |
