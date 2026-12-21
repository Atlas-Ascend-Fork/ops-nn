# IndexPutV2

English | [简体中文](./README.md)


## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √    |
| <term>Ascend 950PR&950DT products</term>                          |    √    |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×   |

## Function

`IndexPutV2` uses `indexed_sizes` to select the axes to index and `indices` to locate the elements to update. It updates `x` in place by replacing selected elements with the corresponding elements of `value` or adding those values. Other elements remain unchanged.

Let $p$ be a selected position and $v$ the corresponding element of `value`.

- When `accumulate=false`, $x[p] = v$.
- When `accumulate=true`, $x[p] = x[p] + v$ for numeric types. For BOOL, the update uses logical OR ($x[p] = x[p] \vee v$).

## Parameters

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 280px">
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
      </tr></thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>Required input</td>
        <td>Tensor to update.</td>
        <td>INT64, INT32, FLOAT, FLOAT16, BFLOAT16, INT8, UINT8, BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>value</td>
        <td>Required input</td>
        <td>Updates of the same data type as the input <code>x</code>.</td>
        <td>INT64, INT32, FLOAT, FLOAT16, BFLOAT16, INT8, UINT8, BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indexed_sizes</td>
        <td>Required input</td>
        <td>One-dimensional mask of zeros and ones in the axis order of <code>x</code>.</td>
        <td>INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indexed_strides</td>
        <td>Required input</td>
        <td>One-dimensional tensor of strides in elements, with the same shape as <code>indexed_sizes</code>.</td>
        <td>INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>Dynamic input</td>
        <td>List of index tensors. All tensors in the list use the same data type.</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x</td>
        <td>Required output</td>
        <td>Updated <code>x</code> with the same shape, data type, and storage as the input <code>x</code>.</td>
        <td>INT64, INT32, FLOAT, FLOAT16, BFLOAT16, INT8, UINT8, BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>accumulate</td>
        <td>Optional attribute</td>
        <td>Defaults to <code>false</code> for replacement. Set to <code>true</code> for accumulation.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## Constraints

### Indexed axes and index values

- `x` has at most 8 dimensions. The length of `indexed_sizes` must not exceed the rank of `x`. The mask must contain at least one `1` and its values must be available at tiling time.
- In `indexed_sizes`, a `1` selects an axis to index and a `0` preserves an axis. The list `indices` must contain exactly one tensor for each `1` in the mask. Supply the tensors in increasing axis order without placeholders for preserved axes. Omitted trailing axes are preserved. An explicit `0` is recommended for each such axis.
- For an indexed axis of length `D`, each index must be in `[-D, D)`. A negative index is interpreted by adding `D`, so `-1` selects the last position on the axis. Check the bounds before calling the operator.

### Shapes of indices and updates

- The GEIR and Kernel paths do not support an empty `x` (self), an empty `value`, an empty index tensor, or an empty `indices` list.
- Before calling the operator, broadcast all tensors in `indices` to the same shape `B` and expand `value` to the full shape of the selected region.
  - For consecutive indexed axes, replace those axes in the shape of `x` with `B`, leaving the other axes in place.
  - For separated indexed axes, put `B` first, followed by all preserved axes in their original order.

For `x.shape=(3, 4, 5)`, the following examples show the required input shapes.

| `indexed_sizes` | Selection | Shape of each index tensor | Shape of `value` |
| --- | --- | --- | --- |
| `[0, 1, 0]` | `x[:, i, :]` | `(2,)` | `(3, 2, 5)` |
| `[1, 0, 1]` | `x[i, :, j]` | `(2, 3)` | `(2, 3, 4)` |

In the second example, if the original shapes of `i` and `j` are `(2, 1)` and `(1, 3)`, expand both to `(2, 3)` before the call.

### Update behavior and storage layout

- INT8 and UINT8 support only `accumulate=false`.
- If multiple updates target the same position, replacement does not guarantee a write order. Accumulation includes all updates to that position. The order of floating-point additions can affect rounding.
- The operator computes addresses from the shape or view strides of `x`. The `indexed_strides` input cannot override these strides. A view must have a nonnegative storage offset and one stride per logical dimension.
- If `x`, `value`, or an index tensor is non-contiguous, `x` and each index tensor must have 1 to 4 dimensions. Otherwise, make the inputs contiguous before the call.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_index_put_v2](examples/arch35/test_aclnn_index_put_v2.cpp) | Calls the IndexPutV2 operator through the [aclnnIndexPutImpl](./docs/aclnnIndexPutImpl_en.md) interface. |
| GEIR invocation | [IndexPutV2 950 example](./examples/test_geir_index_put_v2.cpp) | Builds and runs the IndexPutV2 operator on Ascend 950PR&950DT products. See the [IndexPutV2 REG_OP prototype](op_graph/index_put_v2_proto.h). In the repository root, run `bash build.sh --run_example index_put_v2 graph --soc=ascend950` to compile and run the sample. |
