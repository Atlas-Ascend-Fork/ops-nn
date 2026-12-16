# AvgPool3D

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| ---- | :----:|
|<term>Ascend 960DT products</term>|√|
|<term>Ascend 950PR&950DT products</term>|√|
|<term>Atlas A3 products</term>|√|
|<term>Atlas A2 products</term>|√|
|<term>Atlas 200I/500 A2 inference products</term>|×|
|<term>Atlas inference products</term>|×|
|<term>Atlas training products</term>|×|
|<term>Kirin X90 processor series products</term>|√|
|<term>Kirin 9030 processor series products</term>|√|

## Function

- Operator function: performs a 3D average pooling operation on the input tensor with the window $kD * kH * kW$ and the stride $sD * sH * sW$, where $k$ is kernelSize, denoting the size of the pooling window, and $s$ is stride, denoting the stride of the pooling operation.

- Formula:
  The relationships between the input input($N,C,D_{in},H_{in},W_{in}$), the output out($N,C,D_{out},H_{out},W_{out}$), the pooling stride ($stride$), and the pooling window size kernelSize($kD,kH,kW$) are

$$
D_{out}=\lfloor \frac{D_{in}+2*padding[0]-kernelSize[0]}{stride[0]}+1 \rfloor
$$

$$
H_{out}=\lfloor \frac{H_{in}+2*padding[1]-kernelSize[1]}{stride[1]}+1 \rfloor
$$

$$
W_{out}=\lfloor \frac{W_{in}+2*padding[2]-kernelSize[2]}{stride[2]}+1 \rfloor
$$

If `ceil_mode` is true, the floor function $\lfloor\cdot\rfloor$ in the preceding formulas is replaced by the ceiling function $\lceil\cdot\rceil$; on this basis, if:

$$
(D_{out} - 1) * stride[0] >= D_{in} + padding[0]
$$

then $D_{out}$ is decreased by 1, that is, the last window whose start position falls in the right padding area is removed, and the same rule applies to $H_{out}$ and $W_{out}$. Example: when the input width is 5, the window is 2, the stride is 2, and padding is 0, $W_{out}$ is 2 if `ceil_mode` is false, and $W_{out}$ is 3 if ceil_mode is true (the last window starting at position 4 is retained).

$$
out(N_i,C_i,d,h,w)=\frac{1}{K}\sum_{k=0}^{kD-1}\sum_{m=0}^{kH-1}\sum_{n=0}^{kW-1}input(N_i,C_i,stride[0]*d-padding[0]+k,stride[1]*h-padding[1]+m,stride[2]*w-padding[2]+n)
$$

where $K$ is the number of elements involved in the average calculation: when `count_include_pad` is true, $K$ is the number of elements in the pooling window that overlap the padded input (that is, $kD*kH*kW$ when `ceil_mode` is false); when `count_include_pad` is false, $K$ is the number of valid elements in the pooling window that are not padded; when `divisor_override` is not 0, $K$ is `divisor_override`.

## Parameters

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 500px">
  <col style="width: 250px">
  <col style="width: 200px">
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
      <td>Denotes the input tensor to be average-pooled, corresponding to input in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Denotes the pooling window size, corresponding to `kernelSize` in the formula.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Denotes the stride of the pooling operation, corresponding to `stride` in the formula.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>Attribute</td>
      <td>Denotes the number of layers of zero padding by pads along the D, H, and W directions of the input, corresponding to `padding` in the formula.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>Optional attribute</td>
      <td>Indicates that, when computing the output shape, the result is rounded down (False); otherwise it is rounded up.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>count_include_pad</td>
      <td>Optional attribute</td>
      <td>Indicates that the average computation includes zero padding (True); otherwise it does not include zero padding.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>divisor_override</td>
      <td>Optional attribute</td>
      <td>If specified, it is used as the divisor in the average computation; when the value is 0, this attribute does not take effect.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Optional attribute</td>
      <td>Input data format; "NDHWC" and "NCDHW" are supported.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the AvgPool3D computation, corresponding to `out` in the formula. The data type and data format must be consistent with `x`.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Kirin X90/Kirin 9030 processor series products: BFLOAT16 is not supported.

## Constraints

- divisor_override uses the INT type as the attribute input but is computed in FLOAT32 internally. If the absolute value of divisor_override is greater than 2^24 (16777216), it cannot be represented exactly and precision loss may occur.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation  | [test_aclnn_avgpool3d.cpp](examples/test_aclnn_avgpool3d.cpp) | Invokes the AvgPool3d operator through the [aclnnAvgPool3d](docs/aclnnAvgPool3d_en.md) interface. |
