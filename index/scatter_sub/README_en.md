# ScatterSub

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √     |
| <term>Ascend 950PR&950DT products</term>                          |    √     |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: subtracts the values in updates from var element by element at the positions specified by indices and updates var in place. It is compatible with the TensorFlow operator ScatterSub.
- Formula:

  $$
  \text{output}[\text{indices}[j]] = \text{var}[\text{indices}[j]] - \text{updates}[j]
  $$

  - var is a tensor with P dimensions.
  - indices is a tensor with Q dimensions, and its shape is [d_0, ..., d_{Q-1}]. Each element is an index into the first dimension of var.
  - The shape of updates is the shape of indices concatenated with the dimensions of var except the first dimension, that is, [d_0, ..., d_{Q-1}, var.shape[1], ..., var.shape[P-1]].
  - j traverses all dimensions of indices. When multiple indices point to the same position of var, the subtraction is performed one by one at that position.
  - updates also supports a scalar tensor, that is, a tensor with 0 dimensions, or a tensor with 1 dimension and only 1 element. In this case, all positions specified by indices subtract this scalar.
  - Example:

    When the input var is [[1, 2], [3, 4], [5, 6]], indices is [2, 0], and updates is [[10, 11], [20, 21]], the computation result of the operator is [[-19, -19], [3, 4], [-5, -5]].

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
    <thead>
      <tr>
        <th>Parameter name</th>
        <th>Input/Output/Attribute</th>
        <th>Description</th>
        <th>Data type</th>
        <th>Data format</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>var</td>
        <td>Input</td>
        <td>Tensor to be updated, corresponding to var in the formula.</td>
        <td>INT32, UINT8, INT8, FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>Input</td>
        <td>Index tensor, corresponding to indices in the formula. Each element is an index into the first dimension of var.</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>updates</td>
        <td>Input</td>
        <td>Tensor of update values, corresponding to updates in the formula. It is subtracted from var at the positions specified by indices. The shape is the shape of indices concatenated with the dimensions of var except the first dimension. A scalar tensor is also supported.</td>
        <td>INT32, UINT8, INT8, FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>var</td>
        <td>Output</td>
        <td>Updated tensor, with the same shape and data type as the input var.</td>
        <td>INT32, UINT8, INT8, FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>use_locking</td>
        <td>Attribute</td>
        <td>Whether to use a lock to protect the update. The default value is false. This attribute does not take effect.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## Constraints

- The data type of updates must be the same as that of var.
- The number of dimensions of updates must equal the number of dimensions of indices plus the number of dimensions of var minus 1. The first Q dimensions (Q is the number of dimensions of indices) of updates must be consistent with the shape of indices, and the remaining dimensions must be consistent with the shape of var except the first dimension. This constraint is not required when updates is a scalar tensor.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | [test_geir_scatter_sub](./examples/test_geir_scatter_sub.cpp) | Calls the ScatterSub operator by building a graph through the [operator IR](./op_graph/scatter_sub_proto.h). |
