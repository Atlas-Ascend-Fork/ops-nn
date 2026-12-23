# ReverseV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

- 算子功能：对n维张量的指定维度进行翻转（倒序）。计算公式和约束参见接口文档[aclnnFlip](docs/aclnnFlip.md)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 待翻转的张量。 | INT8、UINT8、INT16、UINT16、INT32、UINT32、INT64、UINT64、FLOAT16、FLOAT32、DOUBLE、BFLOAT16、BOOL、COMPLEX64、COMPLEX128 | ND |
| `axis` | 输入 | 指定翻转的维度。 | INT32、INT64 | ND |
| `y` | 输出 | 翻转后的张量，shape和数据类型与`x`一致。 | 与`x`的数据类型一致 | ND |

## 约束说明

- 本算子支持AI Core实现和AI CPU实现：
  - Atlas A2系列产品、Atlas A3系列产品：x、y的数据类型为FLOAT32、FLOAT16、INT32、INT16、INT64时走AI Core实现，其余支持的数据类型走AI CPU实现。
  - Ascend 950PR&950DT系列产品、Ascend 960DT系列产品：x、y的数据类型为COMPLEX128时仅走AI CPU实现，其余支持的数据类型走AI Core实现。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_flip](examples/test_aclnn_flip.cpp) | 通过[aclnnFlip](docs/aclnnFlip.md)接口调用ReverseV2算子。 |
| GE图模式 | [test_geir_reverse_v2](examples/test_geir_reverse_v2.cpp) | 通过[算子IR](op_graph/reverse_v2_proto.h)构图方式调用ReverseV2算子。 |
