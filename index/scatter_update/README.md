# ScatterUpdate

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

- 算子功能：将index张量中元素值作为索引，针对指定轴dim，把source中元素复制到selfRef的对应位置上。接口说明参见[aclnnIndexCopy&aclnnInplaceIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy.md)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `var` | 输入/输出 | 待更新的张量，对应接口文档中的`selfRef`。 | FLOAT16、FLOAT32、BFLOAT16、INT32、INT64、INT8、UINT8、UINT32、UINT64、FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT8_E8M0、HIFLOAT4 | ND |
| `indices` | 输入 | 更新位置的下标，对应接口文档中的`index`。 | INT32、INT64 | ND |
| `updates` | 输入 | 更新的数据，对应接口文档中的`source`，数据类型与`var`一致。 | 与`var`的数据类型一致 | ND |
| `use_locking` | 可选属性 | 是否对更新加锁，默认值为`false`。 | BOOL | - |

- <term>Ascend 960DT系列产品</term>：`var`、`updates`的数据类型额外支持HIFLOAT4。

## 约束说明

- <term>Ascend 960DT系列产品</term>：`var`、`updates`的数据类型为HIFLOAT4时，`var`除第0维外各维大小的乘积必须为偶数，`updates`不能是标量。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_index_copy](examples/test_aclnn_index_copy.cpp) | 通过[aclnnIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy.md)接口调用ScatterUpdate算子。 |
| aclnn API | [test_aclnn_inplace_index_copy](examples/test_aclnn_inplace_index_copy.cpp) | 通过[aclnnInplaceIndexCopy](docs/aclnnIndexCopy&aclnnInplaceIndexCopy.md)接口调用ScatterUpdate算子。 |
| GE图模式 | [test_geir_scatter_update](examples/test_geir_scatter_update.cpp) | 通过[算子IR](op_graph/scatter_update_proto.h)构图方式调用ScatterUpdate算子。 |
