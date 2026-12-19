# ScatterUpdate

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |

## Function

- Operator function: Uses the element values in the index tensor as indices and copies the elements in source to the corresponding positions of selfRef along the specified axis dim. For details, see the interface document [aclnnIndexCopy&aclnnInplaceIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy_en.md).

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `var` | Input/Output | The tensor to be updated, which is `selfRef` in the interface document. | FLOAT16, FLOAT32, BFLOAT16, INT32, INT64, INT8, UINT8, UINT32, UINT64, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT8_E8M0, HIFLOAT4 | ND |
| `indices` | Input | The indices of the positions to be updated, which is `index` in the interface document. | INT32, INT64 | ND |
| `updates` | Input | The update data, which is `source` in the interface document. The data type is the same as that of `var`. | Same as the data type of `var` | ND |
| `use_locking` | Optional attribute | Whether to lock the update. The default value is `false`. | BOOL | - |

- <term>Ascend 960DT products</term>: The data types of `var` and `updates` also support HIFLOAT4.

## Constraints

- <term>Ascend 960DT products</term>: When the data type of `var` and `updates` is HIFLOAT4, the product of the sizes of the dimensions of `var` other than dimension 0 must be even, and `updates` cannot be a scalar.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_index_copy](examples/test_aclnn_index_copy.cpp) | Invokes the ScatterUpdate operator through the [aclnnIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy_en.md) API. |
| aclnn API | [test_aclnn_inplace_index_copy](examples/test_aclnn_inplace_index_copy.cpp) | Invokes the ScatterUpdate operator through the [aclnnInplaceIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy_en.md) API. |
| GE graph mode | [test_geir_scatter_update](examples/test_geir_scatter_update.cpp) | Invokes the ScatterUpdate operator by building a graph through the [operator IR](op_graph/scatter_update_proto.h). |
