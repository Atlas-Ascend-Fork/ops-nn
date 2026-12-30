# SparseSlice

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: Slices a sparse tensor by the slice start `start` and slice size `size`. The input sparse tensor is described by coordinates `indices`, values `values`, and dense shape `shape`. The operator keeps the coordinates within the slice range together with their values, and outputs the sliced coordinates `y_indices`, values `y_values`, and dense shape `y_shape`.
- Calculation formula:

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

  The coordinates in `y_indices` are relative to the slice start `start`, and the output order is the same as the input coordinate order.

## Parameters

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
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>Coordinates of the sparse tensor, with shape [n, rank], where n is the number of input elements and rank is the coordinate dimension.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Input</td>
      <td>Values of the sparse tensor, with shape [n]. The i-th element corresponds to row i of indices.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, UINT8, INT8, INT16, INT32, INT64, BOOL, UINT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>Input</td>
      <td>Dense shape of the sparse tensor, with shape [rank]. All elements are non-negative integers.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>Input</td>
      <td>Slice start position for each dimension, with shape [rank].</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>Input</td>
      <td>Slice length for each dimension, with shape [rank].</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_indices</td>
      <td>Output</td>
      <td>Coordinates kept after slicing, with shape [m, rank], where m is computed and equals the number of elements kept after slicing.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_values</td>
      <td>Output</td>
      <td>Values kept after slicing, with shape [m]. The data type is the same as values.</td>
      <td>Same as values</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_shape</td>
      <td>Output</td>
      <td>Dense shape of the sliced sparse tensor, with shape [rank].</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## Constraints

- All input parameters are required, and only the ND data format is supported.
- `indices` must be 2-D, and its second dimension `rank` must be in the range [1, 24].
- `values` must be 1-D, and its dimension 0 must equal dimension 0 of `indices`. `shape`, `start`, and `size` must be 1-D and have length `rank`.
- The output shapes of `y_indices` and `y_values` are computed at runtime; the caller must allocate sufficient output space. The shape of `y_shape` is the same as that of `shape`.
- If `start[d] + size[d]` exceeds `shape[d]`, that dimension is clamped to `shape[d]`. If the resulting length is not greater than 0, `y_shape[d]` is 0 and the output is an empty sparse tensor.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| Graph mode | [test_geir_sparse_slice](examples/test_geir_sparse_slice.cpp) | Calls the SparseSlice operator by constructing a graph through the [operator IR](op_graph/sparse_slice_proto.h). |
