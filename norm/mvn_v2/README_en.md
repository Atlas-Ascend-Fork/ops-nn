# MVNV2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| ---- | :----: |
| Ascend 960DT products       | √ |
| Ascend 950PR&950DT products | √ |
| Atlas A3 products | √ |
| Atlas A2 products | √ |
| Atlas 200I/500 A2 inference products | × |
| Atlas inference products | × |
| Atlas training products | × |

## Function

- Operator function: computes the mean and variance of the 4-D NCHW input tensor `x` along the axes specified by `axes` and performs normalization.

- Formula:

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

  `mean` and `var` are the mean and variance of `x` along `axes`, and `eps` is added directly to the standard deviation.

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | Input `x` in the formula, a 4-D NCHW tensor. Empty tensors are supported. | FLOAT16, FLOAT | NCHW |
| y | Output | Output `y` in the formula, with the same shape and data type as `x`. | FLOAT16, FLOAT | NCHW |
| eps | Optional attribute | `eps` in the formula, added to the standard deviation. The default value is `1e-9`. | FLOAT | - |
| axes | Optional attribute | List of reduction axes. The default value is `[0, 2, 3]`. Each element must be in the range [-4, 4); a negative value means `axis + 4`. | INT64 | - |

## Constraints

- `x` must be a 4-D tensor, and the shape and data type of `y` must be the same as those of `x`. Only FLOAT16 and FLOAT are supported, and the data format must be NCHW.
- If `axes` is not specified or is an empty list, the default value `[0, 2, 3]` is used. Duplicate axes are treated as a set, and the order does not affect the result.
- `eps` accepts negative values, NaN, and Inf, which are computed literally according to the formula.
- Empty tensors are supported: if any dimension of `x` is 0, an empty tensor of the same shape is returned directly without computation.
- Dynamic shapes are supported: a dimension may be `-1` in the graph and must be inferred as a concrete 4-D shape before execution.
- FLOAT16 inputs are promoted to FLOAT for internal computation, and the outputs are cast back to FLOAT16.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | Invokes the operator in the Graph Engine graph mode through the operator IR definition [op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h). |
