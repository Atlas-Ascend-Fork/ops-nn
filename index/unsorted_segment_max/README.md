# UnsortedSegmentMax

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

- 算子功能：分段计算输入tensor的最大值。
- 计算公式：

$$
y[i] = {\max}_{j...} x[j...]
$$
*max* 返回元素 *j*... 中的最大值，其中 *segment_ids*[*j*...]==*i*。

- 用例：

  输入tensor $x = \begin{bmatrix} [1&2&3] \\ [4&5&6] \\ [4&2&1] \end{bmatrix}$,
  分段索引tensor $segment\_ ids = [0, 1, 1]$,
  $num\_ segments= 2$，

  输出tensor $y = \begin{bmatrix} [1&2&3] \\ [4&5&6] \end{bmatrix}$
  - `segment_ids`不需要排序；分段索引，指示当前分段的值加到哪个段上
  - `segment_ids`不需要覆盖整个有效范围内所有值
  - `segment_ids`如果给定ID i为空，则输出与输入`x`数据类型对应的最小值
  - `segment_ids`如果给定ID i为负值，则该值将被删除并且不会添加到段结果中
  - `num_segments`是scalar，代表输出的分段个数，应该大于等于实际分段的个数

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 输入张量，即公式中的x。 | FLOAT32、INT32、INT64、BFLOAT16、FLOAT16、UINT32、UINT64 | ND |
| segment_ids | 输入 | 分段索引，即公式中的segment_ids，指示x中每个元素所属的分段。 | INT32、INT64 | ND |
| num_segments | 输入 | 分段个数，决定输出y第0维的大小。 | INT32、INT64 | ND |
| y | 输出 | 输出张量，即公式中的y，第i个分段内所有元素的最大值。 | FLOAT32、INT32、INT64、BFLOAT16、FLOAT16、UINT32、UINT64 | ND |

## 约束说明

**x**：

  * 必须与segment_ids形状兼容（x.dim_size(0) == segment_ids.NumElements()）。
  * 维度至少1（rank >=1）。

**segment_ids**：

  * 形状必须是x.shape的前缀（即segment_ids.shape是x.shape[:segment_ids.rank]的子集）。
  * 值必须 >= 0且 < num_segments（负值被忽略）。

**num_segments**：

  * 必须大于0。
  * 应等于或大于最大segment_id + 1。

## 调用说明

  | 调用方式   | 样例代码           | 说明                                         |
  | ---------------- | --------------------------- | --------------------------------------------------- |
  | 图模式调用 | [test_geir_unsorted_segment_max](examples/test_geir_unsorted_segment_max.cpp) | 通过[算子IR](op_graph/unsorted_segment_max_proto.h)构图方式调用UnsortedSegmentMax算子。 |
