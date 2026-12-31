# ScatterNdAdd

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

- Operator function: adds the values in updates to var at the positions specified by indices and updates var in place. It is compatible with the TensorFlow operator ScatterNdAdd.
- Formula:

  $$
  \text{output}[\text{indices}[j]] = \text{var}[\text{indices}[j]] + \text{updates}[j]
  $$

  - var is a tensor with P dimensions.
  - indices is an integer tensor with Q dimensions, and its shape is [d_0, ..., d_{Q-2}, K], where 0 < K <= P. K is the length of the last dimension of indices, which indicates that one index corresponds to the first K dimensions of var.
  - updates is a tensor with Q-1+P-K dimensions, and its shape is [d_0, ..., d_{Q-2}, var.shape[K], ..., var.shape[P-1]].
  - j traverses the first Q-1 dimensions of indices. When multiple indices point to the same position of var, the corresponding updates are accumulated at that position.
  - Example:

    The input var is:

    &emsp;&emsp;[[1, 2],

    &emsp;&emsp;&nbsp;[3, 4],

    &emsp;&emsp;&nbsp;[5, 6]]

    indices is [[1], [2], [1]], and updates is:

    &emsp;&emsp;[[10, 11],

    &emsp;&emsp;&nbsp;[20, 21],

    &emsp;&emsp;&nbsp;[30, 31]]

    The computation result of the operator is:

    &emsp;&emsp;[[1, 2],

    &emsp;&emsp;&nbsp;[43, 46],

    &emsp;&emsp;&nbsp;[25, 27]]

    The length of the last dimension of indices is 1, which indicates that the index applies to the 0th dimension of var. Two indices in indices point to row 1 of var, and the corresponding updates are accumulated on this row.
  - Notes:

    - When indices or updates is an empty tensor, no update is performed, and the output is the same as the input var.
    - When the data type of var is BOOL, the update takes the maximum value, which is equivalent to a logical OR.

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
        <td>Tensor to be updated, corresponding to var in the formula. The number of dimensions must be not less than the length of the last dimension of indices.</td>
        <td>BOOL, COMPLEX128, COMPLEX64, DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>Input</td>
        <td>Index tensor, corresponding to indices in the formula. It specifies the positions of var to which updates are added. The length K of the last dimension indicates that one index corresponds to the first K dimensions of var.</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>updates</td>
        <td>Input</td>
        <td>Tensor of update values, corresponding to updates in the formula. It is added to var at the positions specified by indices. The shape is indices.shape[:-1] concatenated with var.shape[K:].</td>
        <td>BOOL, COMPLEX128, COMPLEX64, DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>var</td>
        <td>Output</td>
        <td>Updated tensor, with the same shape and data type as the input var.</td>
        <td>BOOL, COMPLEX128, COMPLEX64, DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>use_locking</td>
        <td>Attribute</td>
        <td>Whether to use a lock to protect the update. The default value is false. The attribute is not read by the tiling or kernel code, so its value does not affect the computation result.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## Constraints

- The AI Core implementation requires var not to be an empty tensor (the number of elements must be greater than 0). The AI CPU implementation allows an empty var: when an indexed dimension has size 0, it succeeds if indices is empty and returns an out-of-bounds error otherwise; when a non-indexed trailing dimension has size 0, it succeeds after validating indices.
- The value range of K, the length of the last dimension of indices, is [1, 8]; the AI Core implementation currently supports K in [1, 7], while the AI CPU implementation supports K in [1, 8] and K not greater than the number of dimensions of var.
- The number of dimensions of var must be not less than K, the length of the last dimension of indices.
- The data types of var, updates, and the output var must be the same.
- When the position converted from an index to the first K dimensions of var is out of range, the AI CPU implementation returns an error; when the AI Core implementation enables the support_out_of_bound_index mode, the updates corresponding to this index do not participate in the computation.
- The INT8, UINT8, INT16, UINT16, UINT32, UINT64, DOUBLE, COMPLEX64, and COMPLEX128 data types are supported only by the AI CPU implementation.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | [test_geir_scatter_nd_add](./examples/test_geir_scatter_nd_add.cpp) | Calls the ScatterNdAdd operator by building a graph through the [operator IR](./op_graph/scatter_nd_add_proto.h). |
