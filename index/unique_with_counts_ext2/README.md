# UniqueWithCountsExt2

## 功能说明

沿指定维度将输入张量分成切片，按字典序排序后去重，统计每个切片的出现次数。可选择返回反向索引。

例如，输入为`[3, 1, 3, 2]`，沿第0维去重并启用反向索引时，输出为`y=[1, 2, 3]`、`idx=[1, 3, 0]`、`count=[1, 1, 2]`、`inverse_idx=[2, 0, 2, 1]`。

## 参数说明

| 参数名 | 类别 | 说明 |
| --- | --- | --- |
| x | 输入 | 待去重的ND张量。AICPU支持BOOL、FLOAT16、BFLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64。 |
| axis | 输入 | 包含一个INT32或INT64值的张量。取值范围为`[-rank(x), rank(x))`。 |
| y | 输出 | 去重后的张量，数据类型与x一致，仅指定维度的长度变为唯一切片数。 |
| idx | 输出 | 每个唯一切片在原输入中首次出现的位置。 |
| count | 输出 | 每个唯一切片的出现次数。 |
| inverse_idx | 输出 | 每个输入切片在y中的位置。关闭反向索引时长度为0。 |
| out_idx | 可选属性 | 指定idx、count和inverse_idx的类型，支持INT32、INT64，默认为INT64。 |
| sorted | 可选属性 | 默认为false。为兼容保留，两种取值均按字典序排序。 |
| return_inverse | 可选属性 | 是否返回反向索引，默认为false。 |

## 约束说明

输入张量的维数至少为1。调用 `aclnnUniqueDim` 时，除 axis 指定的维度外，其他维度的长度必须大于 0。已有 GE 图直接调用内核时保留空切片行为。若选中轴非空且其他维度为 0，沿第 0 维去重得到 0 组，沿其他维度去重得到 1 组。

## 调用说明

- 通过[aclnnUniqueDim](docs/aclnnUniqueDim.md)调用，参见[单算子样例](examples/test_aclnn_unique_dim.cpp)。接口对外返回去重结果、反向索引和出现次数。
