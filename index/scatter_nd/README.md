# ScatterNd

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √  |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    √    |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

算子功能：拷贝data的数据至out，同时在指定indices处根据updates更新out中的数据。

通过aclnn接口调用时，在满足参数shape约束的前提下，data非空且updates为空Tensor时仍将data完整拷贝至out；data为空Tensor时，out为空Tensor。

## 参数说明


| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| data | 输入 | Device侧的aclTensor，数据类型与updates、out一致，shape满足1<=rank(data)<=8。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。 | FLOAT16、FLOAT、BOOL、BFLOAT16 | ND |
| indices | 输入 | Device侧的aclTensor，数据类型支持INT32、INT64。1<=indices.shape[-1]<=rank(data)，且2<=rank(indices)<=8。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。 | INT32、INT64 | ND |
| updates | 输入 | Device侧的aclTensor，数据类型与data、out一致。shape要求rank(updates)=rank(data)+rank(indices)-indices.shape[-1]-1，且满足1<=rank(updates)<=8。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。 | FLOAT16、FLOAT、BOOL、BFLOAT16 | ND |
| out | 输出 | Device侧的aclTensor，数据类型与data、out一致，shape与data一致。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。 | FLOAT16、FLOAT、BOOL、BFLOAT16 | ND |

[数据格式](../../docs/zh/context/data_format.md)支持ND。

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：数据类型支持FLOAT16、FLOAT、BOOL、BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_scatter_nd](examples/arch35/test_aclnn_scatter_nd.cpp) | 通过[aclnnScatterNd](docs/aclnnScatterNd.md)接口方式调用ScatterNd算子。 |
| 图模式调用 | [test_geir_scatter_nd](examples/arch35/test_geir_scatter_nd.cpp) | 通过[算子IR](./op_graph/scatter_nd_proto.h)构图方式调用ScatterNd算子。 |
