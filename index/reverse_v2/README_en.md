# ReverseV2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |

## Function

- Operator function: Reverses (inverts the order of) the specified dimensions of an n-dimensional tensor. For the formula and constraints, see the interface document [aclnnFlip](docs/aclnnFlip_en.md).

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | The tensor to be reversed. | INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, FLOAT16, FLOAT32, DOUBLE, BFLOAT16, BOOL, COMPLEX64, COMPLEX128 | ND |
| `axis` | Input | The dimensions to be reversed. | INT32, INT64 | ND |
| `y` | Output | The reversed tensor. Its shape and data type are the same as those of `x`. | Same as the data type of `x` | ND |

## Constraints

- This operator supports the AI Core implementation and the AI CPU implementation:
  - Atlas A2 and Atlas A3 products: when the data type of x or y is FLOAT32, FLOAT16, INT32, INT16, or INT64, the AI Core implementation is used. Other supported data types use the AI CPU implementation.
  - Ascend 950PR&950DT and Ascend 960DT products: when the data type of x or y is COMPLEX128, only the AI CPU implementation is used. Other supported data types use the AI Core implementation.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_flip](examples/test_aclnn_flip.cpp) | Invokes the ReverseV2 operator through the [aclnnFlip](docs/aclnnFlip_en.md) API. |
| GE graph mode | [test_geir_reverse_v2](examples/test_geir_reverse_v2.cpp) | Invokes the ReverseV2 operator by building a graph through the [operator IR](op_graph/reverse_v2_proto.h). |
