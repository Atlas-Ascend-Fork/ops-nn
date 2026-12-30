# SparseSlice

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：按切片起点`start`和切片大小`size`对稀疏张量进行切片。输入稀疏张量由坐标`indices`、取值`values`和稠密形状`shape`描述；算子保留落在切片范围内的坐标及其取值，输出切片后的坐标`y_indices`、取值`y_values`和稠密形状`y_shape`。
- 计算公式：

  $$
  \text{y\_shape}[d] = \max(\min(\text{shape}[d], \text{start}[d] + \text{size}[d]) - \text{start}[d], 0)
  $$

  $$
  S = \{i \mid \forall d,\ \text{start}[d] \le \text{indices}[i][d] < \text{start}[d] + \text{size}[d]\}
  $$

  $$
  \text{y\_indices} = \{\text{indices}[i] - \text{start} \mid i \in S\},\qquad
  \text{y\_values} = \{\text{values}[i] \mid i \in S\}
  $$

  其中`y_indices`中的坐标相对切片起点`start`计算，输出顺序与输入中的坐标顺序一致。

## 参数说明

<table style="table-layout: fixed; width: 1200px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 300px">
    <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>稀疏张量的坐标，shape为[n, rank]，其中n为输入元素个数，rank为坐标维度。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输入</td>
      <td>稀疏张量的取值，shape为[n]，第i项与indices第i行对应。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、UINT8、INT8、INT16、INT32、INT64、BOOL、UINT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>输入</td>
      <td>稀疏张量的稠密形状，shape为[rank]，各元素为非负整数。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>输入</td>
      <td>各维切片的起始位置，shape为[rank]。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>输入</td>
      <td>各维切片的长度，shape为[rank]。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_indices</td>
      <td>输出</td>
      <td>切片后保留坐标，shape为[m, rank]，其中m由计算得到，为切片后保留的元素个数。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_values</td>
      <td>输出</td>
      <td>切片后保留的取值，shape为[m]，数据类型与values一致。</td>
      <td>与values一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_shape</td>
      <td>输出</td>
      <td>切片后稀疏张量的稠密形状，shape为[rank]。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 所有输入参数均为必选，数据格式仅支持ND。
- `indices`必须为2维，第二维`rank`范围为[1, 24]。
- `values`必须为1维，且第0维长度与`indices`第0维一致；`shape`、`start`、`size`必须为1维，长度均为`rank`。
- `y_indices`和`y_values`的输出shape由计算得到，调用方需为其分配足够的输出空间；`y_shape`的shape与`shape`一致。
- 若`start[d] + size[d]`超过`shape[d]`，该维按`shape[d]`截断；若截断后长度不大于0，则`y_shape[d]`为0，输出为空稀疏张量。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| 图模式 | [test_geir_sparse_slice](examples/test_geir_sparse_slice.cpp) | 通过[算子IR](op_graph/sparse_slice_proto.h)构图方式调用SparseSlice算子。 |
