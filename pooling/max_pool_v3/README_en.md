# MaxPoolV3

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|<term>Ascend 960DT products</term>   |     √    |
|<term>Ascend 950PR&950DT products</term>   |     √    |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                     |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                             |    √     |

## Function

MaxPoolV3 performs 2D max pooling. The GE operator takes a 4D tensor. The aclnnMaxPool API accepts 3D or 4D tensors.

For `global_pooling=False` and `padding_mode="CALCULATED"`, apply the formula below to height and width separately. $L_{in}$ and $L_{out}$ are the input and output sizes on that axis. $k$ and $s$ are the corresponding entries of ksize and strides in data_format order. The batch and channel sizes are unchanged.

- For height, $(p_{start}, p_{end})$ is (top, bottom), the first two entries of pads.
- For width, $(p_{start}, p_{end})$ is (left, right), the last two entries of pads.

$$
L_{out} = \begin{cases}
\left\lfloor\frac{L_{in} + p_{start} + p_{end} - k}{s}\right\rfloor + 1 & \text{if ceil\_mode is False} \\
\left\lceil\frac{L_{in} + p_{start} + p_{end} - k}{s}\right\rceil + 1 & \text{if ceil\_mode is True}
\end{cases}
$$

When `ceil_mode=True`, subtract 1 from $L_{out}$ if $(L_{out}-1)s \ge L_{in}+p_{start}$. This discards a final window starting in or beyond the trailing padding.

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
      <td>4D input tensor.</td>
      <td>FLOAT16, BF16, FLOAT32, DOUBLE, INT32, INT64, UINT8, INT16, INT8, UINT16, QINT8</td>
      <td>ND, NHWC, NCHW</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Window size of max pooling, a list of length 4. ksize in the N and C dimensions must be 1, and ksize in the H and W dimensions must be greater than 0.</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Stride of the sliding window, a list of length 4. stride in the N and C dimensions must be 1.</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding_mode</td>
      <td>Attribute</td>
      <td>Specifies the padding mode. "SAME", "VALID", and "CALCULATED" are supported, and the default is "CALCULATED". "SAME" adds padding so that the output shape equals ceil(input shape / stride); "VALID" uses no padding; "CALCULATED" uses pads to compute the output shape.</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>Attribute</td>
      <td>Padding at the start and end positions along the spatial axes. Length 4, specifying the padding amounts of [top, bottom, left, right]. It takes effect only when padding_mode is "CALCULATED". Default value: {0,0,0,0}.</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Attribute</td>
      <td>Data format of inputs and outputs. "NHWC" and "NCHW" are supported, and the default is "NCHW".</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>global_pooling</td>
      <td>Attribute</td>
      <td>Whether to use global pooling. When True, ksize and pads are ignored, and both output H and W are 1. Default False.</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>Attribute</td>
      <td>Rounding mode for computing the output shape. True means rounding up, and False means rounding down. When padding_mode is "SAME" or "VALID", only False is supported. Default False.</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>4D output tensor, with the same data type and format as input x.</td>
      <td>FLOAT16, BF16, FLOAT32, DOUBLE, INT32, INT64, UINT8, INT16, INT8, UINT16, QINT8</td>
      <td>ND, NHWC, NCHW</td>
    </tr>
  </tbody></table>

## Constraints

On Ascend 950PR and 950DT, the ND descriptor uses the dimension order specified by `data_format`. DOUBLE and QINT8 are not supported on these products.

- **Value range restrictions:**
  - ksize: a list of length 4. ksize in the H and W dimensions must be greater than 0, and ksize in the N and C dimensions must be 1.
  - strides: a list of length 4. stride in the N and C dimensions must be 1, and stride in the H and W dimensions must be greater than 0.
  - padding_mode: the three modes "SAME", "VALID", and "CALCULATED" are supported.
  - pads: length 4, specifying the padding amounts by [top, bottom, left, right]. It takes effect only when padding_mode is "CALCULATED". Each pad must be nonnegative. The top and bottom pads together must not exceed the kernel height, and the left and right pads together must not exceed the kernel width. Fully padded windows yield negative infinity for floating-point types and the minimum representable value for integer types.
  - global_pooling: when True, both output H and W are 1, and ksize and pads are ignored.
  - ceil_mode: when padding_mode is "SAME" or "VALID", only False is supported.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface | [test_aclnn_max_pool](examples/test_aclnn_max_pool.cpp) | Calls the MaxPoolV3 operator through the [aclnnMaxPool](docs/aclnnMaxPool_en.md) interface. |
| GE graph mode | [test_geir_max_pool_v3](examples/test_geir_max_pool_v3.cpp) | Builds a graph using the [MaxPoolV3 IR definition](op_graph/max_pool_v3_proto.h). |

GE uses [top, bottom, left, right] for pads. The four-element aclnnMaxPool array uses [top, left, bottom, right].

### Running the examples on Ascend 950PR and 950DT

Source `set_env.sh` from the CANN installation directory, then run the following commands in `pooling/max_pool_v3/examples` on a system with device 0 available.

```bash
g++ -std=c++17 test_geir_max_pool_v3.cpp -I"$ASCEND_HOME_PATH/include" \
    -I"$ASCEND_OPP_PATH/built-in/op_proto/inc" -L"$ASCEND_HOME_PATH/lib64" \
    -lge_runner -lgraph -lgraph_base -o test_geir_max_pool_v3
./test_geir_max_pool_v3

g++ -std=c++17 test_aclnn_max_pool.cpp -I"$ASCEND_HOME_PATH/include" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -lopapi_nn -o test_aclnn_max_pool
./test_aclnn_max_pool
```

The GE example uses a 2 × 2 window and a stride of 2 on a [1, 1, 4, 4] input. It checks the output shape and values and prints `MaxPoolV3 passed: 6 8 14 16` on success. The aclnn example uses ceil mode and prints 16 values, starting with 5, 6, 8, and 9.
