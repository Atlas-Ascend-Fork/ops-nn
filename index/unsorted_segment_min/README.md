# UnsortedSegmentMin

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：分段计算输入tensor的最小值。
- 计算公式：
    $$
    output[i]={\min}_{j...}data[j...]
    $$
    min返回元素 *j*... 中的最小值，其中segment_ids[*j*...]==*i*。
- 用例：

  输入tensor $data = \begin{bmatrix} [1&2&3] \\ [4&5&6] \\ [4&2&1] \end{bmatrix}$,
  分段索引tensor $segment\_ids = [0, 1, 1]$,
  $num\_segments= 2$，

  输出tensor $output = \begin{bmatrix} [1&2&3] \\ [4&2&1] \end{bmatrix}$
  - `segment_ids`不需要排序；分段索引，指示当前分段的值归属于哪个段
  - `segment_ids`不需要覆盖整个有效范围内所有值
  - `segment_ids`如果给定ID i为空，则输出data类型的最大值
  - `segment_ids`如果给定ID i为负值，则该值将被删除并且不会参与最小值计算
  - `num_segments`是scalar，代表输出的分段个数，应该大于等于实际分段的个数

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| data | 输入 | 输入数据 | FLOAT32、INT32、INT64、BFLOAT16、FLOAT16、UINT32、UINT64 | ND |
| segment_ids | 输入 | 分段索引 | INT32、INT64 | ND |
| num_segments | 输入 | 分段个数 | INT32、INT64 | ND |
| value | 输出 | 输出值信息 | FLOAT32、INT32、INT64、BFLOAT16、FLOAT16、UINT32、UINT64 | ND |

## 约束说明

**data**：

- 维度至少1（rank >=1）。

**segment_ids**：

- 必须是INT32或INT64类型。
- 形状必须是data.shape的前缀。
- 值必须 >= 0且 < num_segments。

**num_segments**：

- 必须是INT32或INT64类型，且 > 0。
- 应等于或大于最大segment_id + 1。

## 调用说明

  | 调用方式   | 样例代码           | 说明                                         |
  | ---------------- | --------------------------- | --------------------------------------------------- |
  | 图模式调用 | [test_geir_unsorted_segment_min](examples/test_geir_unsorted_segment_min.cpp) | 通过[算子IR](op_graph/unsorted_segment_min_proto.h)构图方式调用UnsortedSegmentMin算子。 |
