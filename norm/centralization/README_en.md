# Centralization

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | √ |

## Function

For each element of `x`, Centralization subtracts the corresponding mean computed over the axes specified by `axes`.

$$
y = x - \operatorname{mean}(x, \mathrm{axes})
$$

## Parameters

| Name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| `x` | Input | Tensor to center, with at least one dimension. | FLOAT, FLOAT16 | ND |
| `y` | Output | Centered tensor with the same shape and data type as `x`. | FLOAT, FLOAT16 | ND |
| `axes` | Optional attribute | List of reduction axes. Each axis must be in `[-rank(x), rank(x))`. Repeated axes count once. GE graphs use the last axis by default when this attribute is omitted. | LIST_INT | - |

When `axes=[]` is passed explicitly, the output is zero for each finite input element and NaN for each NaN or infinite input element.

## Constraints

- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> with CANN 9.3.0, online compilation (JIT) accepts inputs with up to eight dimensions. Use the precompiled operator for inputs with nine or more dimensions. For inputs with 26 or more dimensions, also specify the full input shape when building the graph.
- To run a static graph with an input of 26 or more dimensions, call `CompileGraph`, then pass an empty output vector to `RunGraphWithStreamAsync` so GE allocates and returns the output tensor with its full shape. The tensor descriptor returned by synchronous `ge::Session::RunGraph` preserves only the first 25 dimension sizes.
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> support empty tensors and dynamic graphs. All input dimensions must be known at execution time. With CANN 9.3.0, an input whose rank is first determined at execution must have fewer than 25 dimensions.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| GE graph | [test_geir_centralization](examples/test_geir_centralization.cpp) | Build the graph with `ge::op::Centralization`. |
| TensorFlow graph | - | Use the custom op `Centralization` and pass `axes` as a list-of-integers attribute. |
