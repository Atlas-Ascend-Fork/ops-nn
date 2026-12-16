# SparseSegmentSumGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>   |    ×     |
| <term>Atlas A2系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：SparseSegmentSumGrad是SparseSegmentSum的反向传播算子，用于计算稀疏分段求和操作的梯度。

- 计算公式：

$$
output[i] = \sum_{j : indices[j] = i} grad[segment\_ids[j]]
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>输出梯度张量，shape为(N, d1, d2, ...)</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>1-D索引张量，指向原始数据行</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>segment_ids</td>
      <td>输入</td>
      <td>1-D分段标识张量，指向grad行</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output_dim0</td>
      <td>输入</td>
      <td>标量，原始数据的第一维大小</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>输入数据的梯度，shape为(output_dim0, d1, d2, ...)</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- grad必须为至少1维张量（rank ≥ 1）。
- indices和segment_ids必须为1-D且长度相同。
- indices中的值必须在 [0, output_dim0) 范围内。
- segment_ids中的值必须在 [0, grad.shape[0]) 范围内。
- output_dim0必须为非负的编译期常量标量。
- 多个segment指向同一indices时使用确定性gather-add累加（每个输出由单线程顺序累加，无atomic操作）。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE图模式 | [test_geir](./examples/arch35/test_geir_sparse_segment_sum_grad.cpp)   | 通过[算子IR](./op_graph/sparse_segment_sum_grad_proto.h)构图方式调用SparseSegmentSumGrad算子。 |
