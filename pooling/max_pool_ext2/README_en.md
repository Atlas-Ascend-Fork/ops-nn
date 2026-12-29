# MaxPoolExt2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                     |     √    |
| <term>Ascend 950PR&950DT products</term>                     |     √    |
| <term>Atlas A3 products</term>   |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    x     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                               |    ×     |

## Function

- Description:
For a 4-dimensional input tensor, performs the max pooling operation. Both the NHWC and NCHW data formats are supported, and both the SAME and VALID padding modes are supported.
- Formula:
  - When padding="SAME", the derivation formulas for the H and W dimensions in the shape of the out tensor are:

    $$
    [H_{out}, W_{out}]=[\lceil{\frac{H_{in}}{s_h}}\rceil, \lceil{\frac{W_{in}}{s_w}}\rceil]
    $$

  - When padding="VALID", the derivation formulas for the H and W dimensions in the shape of the out tensor are:

    $$
    [H_{out}, W_{out}]=[\lceil{\frac{H_{in} - k_h + 1}{s_h}}\rceil, \lceil{\frac{W_{in} - k_w + 1}{s_w}}\rceil]
    $$

    When k_h > H_in + 1 (or k_w > W_in + 1), the formula result is negative, and the corresponding output dimension is clamped to 0 (consistent with the max(0, ·) truncation in the Tiling implementation).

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
      <td>Input tensor with 4 dimensions, corresponding to x in the formula.</td>
      <td>FLOAT16, FLOAT, INT8, INT16, INT32, INT64, UINT8, UINT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor with the same dtype as x and 4 dimensions.</td>
      <td>FLOAT16, FLOAT, INT8, INT16, INT32, INT64, UINT8, UINT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Window size of max pooling, a list of length 4, corresponding to k_h and k_w in the formula.</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Strides of window movement, a list of length 4, corresponding to s_h and s_w in the formula.</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>Attribute</td>
      <td>Padding mode, with the value "SAME" or "VALID". The SAME mode means that the output size is the input size divided by the stride, rounded up; the VALID mode means that the output size is the input size minus the window size plus 1, divided by the stride, rounded up.</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Attribute</td>
      <td>Data format; "NHWC" or "NCHW" is supported, and the default value is "NHWC".</td>
      <td>String</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- **Value range restrictions:**
  - x: the input tensor must have 4 dimensions.
  - ksize: a list of length 4. In NHWC format, ksize[0]=1 and ksize[3]=1, and the spatial axes are ksize[1] (H) and ksize[2] (W); in NCHW format, ksize[0]=1 and ksize[1]=1, and the spatial axes are ksize[2] (H) and ksize[3] (W). The values of the spatial axes must be greater than 0. <!-- codespell:ignore ksize -->
  - strides: a list of length 4. In NHWC format, strides[0]=1 and strides[3]=1, and the spatial axes are strides[1] (H) and strides[2] (W); in NCHW format, strides[0]=1 and strides[1]=1, and the spatial axes are strides[2] (H) and strides[3] (W). The values of the spatial axes must be greater than 0.
  - padding: the value must be "SAME" or "VALID".
  - data_format: the value must be "NHWC" or "NCHW", and the default value is "NHWC".
  - The tensor format of input x and output y supports only ND (operator registration contract; see the Format declaration in op_host/max_pool_ext2_def.cpp); other formats (such as FRACTAL_NZ) are rejected by the operator host side.
  - The `data_format` attribute determines only the logical axis order (NHWC/NCHW) and does not change the ND storage contract of the tensor format; do not pass NCHW/NHWC as the storage format.
  - The dtype of output y is the same as the dtype of input x. The shape of output y is inferred by the operator based on the input shape and attributes (always 4-dimensional); the caller cannot set the output shape independently.
  - The REG_OP in the IR prototype [op_graph/max_pool_ext2_proto.h](./op_graph/max_pool_ext2_proto.h) additionally declares DOUBLE (FLOAT64) and QINT8 beyond the 8 dtypes in the parameter table (the graph-side prototype registration range is wider than the delivered implementation). The current Ascend 950PR&950DT products/Ascend 960DT products backend OpDef delivers only the dtypes in the parameter table; the two additional types have no corresponding implementation and no available kernel after graph-mode graph construction.
  - If required parameters (x, ksize, strides, padding) are missing, the framework rejects the request during graph construction or compilation, so the request does not reach the operator boundary. <!-- codespell:ignore ksize -->
- **Special value semantics (consistent with the default nan_prop behavior of the related max_pool_with_argmax operator):** NaN is ignored—NaN values in a window do not participate in the maximum comparison, and the maximum of the non-NaN values is used. If all values in a window are NaN, the result is -inf. Inf participates in the comparison normally; +0.0 and -0.0 are considered equal according to IEEE 754.
- **Dynamic shape description:** Dynamic shape inputs are supported. A single input dimension can be marked as -1 (unknown dimension), in which case the corresponding output dimension is inferred as -1. For an input with unknown rank, the output is handled as a 4-dimensional unknown shape.

## Invocation Description

<table><thead>
  <tr>
    <th>Invocation method</th>
    <th>Invocation sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>GE graph mode</td>
    <td><a href="./examples/test_geir_max_pool_ext2.cpp">test_geir_max_pool_ext2</a></td>
    <td>Operator IR definition: <a href="./op_graph/max_pool_ext2_proto.h">op_graph/max_pool_ext2_proto.h</a>. Build and run: ensure that CANN-toolkit and the compiled operator package are installed, and run <code>bash build.sh --run_example max_pool_ext2 graph</code> in the repository root directory (this compiles and executes the sample; input data is generated internally by the sample and covers all dtypes and static/dynamic shapes; the pass criterion is that the output exists and its count is correct). For details, see <a href="../../docs/en/invocation/quick_op_invocation.md">Operator Call</a>.</td>
  </tr>
</tbody>
</table>
