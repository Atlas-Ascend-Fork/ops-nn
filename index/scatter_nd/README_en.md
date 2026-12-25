# ScatterNd

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √  |
| <term>Ascend 950PR&950DT products</term>                          |    √  |
| <term>Atlas A3 products</term>    |    √    |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×   |

## Function

Operator function: copies the data of data to out, and at the same time updates the data in out at the specified indices according to updates.

When using the aclnn API with valid parameter shapes, non-empty data is still copied in full to out if updates is an empty tensor. When data is empty, out is empty.

## Parameters


| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| data | Input | aclTensor on the Device side, with the data type consistent with updates and out, and the shape satisfying 1<=rank(data)<=8. Supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md). | FLOAT16, FLOAT, BOOL, BFLOAT16 | ND |
| indices | Input | aclTensor on the Device side, with the data types supporting INT32 and INT64. 1<=indices.shape[-1]<=rank(data), and 2<=rank(indices)<=8. Supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md). | INT32, INT64 | ND |
| updates | Input | aclTensor on the Device side, with the data type consistent with data and out. The shape requires rank(updates)=rank(data)+rank(indices)-indices.shape[-1]-1, and satisfies 1<=rank(updates)<=8. Supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md). | FLOAT16, FLOAT, BOOL, BFLOAT16 | ND |
| out | Output | aclTensor on the Device side, with the data type consistent with data and out, and the shape consistent with data. Supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md). | FLOAT16, FLOAT, BOOL, BFLOAT16 | ND |

The [data format](../../docs/en/context/data_format.md) ND is supported.

- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: the data types FLOAT16, FLOAT, BOOL, and BFLOAT16 are supported.

## Constraints

None

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface | [test_aclnn_scatter_nd](examples/arch35/test_aclnn_scatter_nd.cpp) | Calls the ScatterNd operator through the [aclnnScatterNd](docs/aclnnScatterNd_en.md) interface. |
| GE graph mode | [test_geir_scatter_nd](examples/arch35/test_geir_scatter_nd.cpp) | Invokes the ScatterNd operator by building a graph through the [operator IR](./op_graph/scatter_nd_proto.h). |
