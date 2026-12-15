# LRN

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 training products</term>   |     √    |
|  <term>Atlas A2 training products</term>   |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |    ×    |
|  <term>Atlas inference products</term>    |    ×    |
|  <term>Atlas training products</term>    |    ×    |

## Function

- Operator function: LRN (Local Response Normalization) performs across-channel (ACROSS_CHANNELS) normalization on a 4-D input, in NCHW or NHWC layout as specified by the data_format attribute.

- Computation formula:

$$
y_{n,c,h,w} = \frac{x_{n,c,h,w}}{\left(\text{bias} + \alpha \sum_{j \in \text{win}(c)} x_{n,j,h,w}^{2}\right)^{\beta}}
$$

Here, r denotes depth_radius, and the channel window win(c) = [max(0, c - r), min(C - 1, c + r)] is clipped at the channel boundaries.

## Parameters

| Parameter  | Input/Output/Attribute | Description | Data Type | Data Format |
| ------- | -------------- | ---- | -------- | -------- |
| x       | Input       | Input tensor in 4-D layout, NCHW or NHWC (as specified by data_format). | FLOAT16, FLOAT | NCHW, NHWC |
| depth_radius       | Attribute       | Channel window radius r. The value range is [0, 48], and the default value is 5. | INT64 | - |
| bias       | Attribute       | Additive constant of the normalization term. It must be greater than 0 (to keep the normalization term greater than 0), and the default value is 1.0. | FLOAT | - |
| alpha       | Attribute       | Scaling factor of the square sum over the channel window. It must be greater than 0, and the default value is 1.0. | FLOAT | - |
| beta       | Attribute       | Exponent of the normalization term. The default value is 0.5. | FLOAT | - |
| norm_region       | Attribute       | Normalization region. Only ACROSS_CHANNELS is supported, and the default value is ACROSS_CHANNELS. | STRING | - |
| data_format       | Attribute       | Data format of the input and output. NCHW and NHWC are supported, and the default value is NCHW. | STRING | - |
| y       | Output       | Output tensor. Its shape and data type are exactly the same as those of x. | FLOAT16, FLOAT | NCHW, NHWC |

## Constraints

  - x must be in 4-D layout, NCHW or NHWC as specified by data_format, and the shape and data type of y are exactly the same as those of x.
  - Only FLOAT16 and FLOAT are supported for x and y; BFLOAT16 is not supported.
  - bias and alpha must be greater than 0.
  - Intermediate values are computed in float32: when bias + alpha·Σx² exceeds the float32 range (about 3.4e38), the normalization term overflows and the result is invalid; y is 0 when beta is greater than 0, and NaN when beta is 0. For FLOAT (float32) inputs this happens once |x| exceeds about 1.8e19, where x² already overflows.

| Specification | Value | Description |
| ------- | ------- | ------- |
| depth_radius | 0~48 | The default value is 5. |
| Data type | FLOAT16, FLOAT | The data types of x and y must be the same. |
| norm_region | ACROSS_CHANNELS | - |
| data_format | NCHW, NHWC | The default value is NCHW. |

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode | [test_geir_lrn.cpp](examples/arch35/test_geir_lrn.cpp) | Invokes the LRN operator by constructing a graph with the [operator IR](op_graph/lrn_proto.h), one run in NCHW and one run in NHWC. |

When the operator is accessed from the TensorFlow original framework ([lrn_tf_plugin.cpp](framework/lrn_tf_plugin.cpp)), data_format is set to NHWC automatically on Ascend 950PR/950DT products and keeps the default NCHW on other products.
