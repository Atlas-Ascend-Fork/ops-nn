# LinearIndexV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √   |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √   |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能：将多维数组 / 矩阵的元素位置映射为单一整数的索引方式。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>stride</td>
      <td>输入</td>
      <td>步长。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices_list</td>
      <td>输入</td>
      <td>索引列表。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value_size</td>
      <td>输入</td>
      <td>值的大小。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输出</td>
      <td>待输出的索引。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：stride、value_size的数据类型仅支持INT32。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn接口内部调用 | - | LinearIndexV2通过l0op接口（`op_api/linear_index_v2.h`中的`l0op::LinearIndexV2`）被索引类aclnn l2接口（如aclnnIndexPutV2、aclnnIndexAdd）在`GetWorkspaceSize`阶段内部调用，用于把多维索引换算成一维索引。本算子无独立对外aclnn单算子接口。 |
