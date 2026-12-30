# UniqueDim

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

- Operator function: Removes duplicate slices of input tensor `x` along the specified dimension `dim`, outputs the deduplicated tensor `y`, and optionally outputs the inverse index `idx` of each input slice in `y` and the count `count` of each unique slice.
- Calculation formula:

  Let the slices of input tensor `x` along dimension `dim` be $X_i$, and let the unique slices sorted in ascending order be $Y_k$:

  $$
  Y_k = \operatorname{Unique}(X_i,\ \text{dim})
  $$

  $$
  \text{idx}[i] = k \quad \text{when}\ X_i = Y_k
  $$

  $$
  \text{count}[k] = \sum_{i} \mathbf{1}[X_i = Y_k]
  $$

  Floating-point slices are compared in total order: finite values are sorted in ascending order with NaNs after finite values; slices containing NaN are not deduplicated; -0.0 and +0.0 are treated as equal.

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
      <td>x</td>
      <td>Input</td>
      <td>Input tensor to deduplicate. It is split along dimension dim into slices for comparison and deduplication.</td>
      <td>UINT8, INT8, UINT16, INT16, UINT32, INT32, UINT64, INT64, DOUBLE, FLOAT, FLOAT16, BFLOAT16, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Deduplicated tensor. It has the same rank as x, with the dim dimension replaced by the number of unique slices numOut.</td>
      <td>Same as x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>idx</td>
      <td>Output</td>
      <td>Inverse index of input slices. When return_inverse is true, its shape is [numInp]; when false, it is a [1] placeholder output with undefined content.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>Output</td>
      <td>Number of occurrences of each unique slice in the input. When return_counts is true, its shape is [numOut]; when false, it is a [1] placeholder output with undefined content.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>Attribute</td>
      <td>Dimension for deduplication. The default is 0. Negative indices are normalized; currently the graph-mode infershape only accepts dim=0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sorted</td>
      <td>Attribute</td>
      <td>Whether to sort the deduplicated result. The default is true. The current implementation always outputs the result in ascending order; this attribute does not change the sorting behavior.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>return_inverse</td>
      <td>Attribute</td>
      <td>Whether to output the inverse index idx. The default is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>return_counts</td>
      <td>Attribute</td>
      <td>Whether to output the occurrence count of each unique slice. The default is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- The rank of input `x` must not exceed 8, and only the ND data format is supported for all tensors. numInp is the number of input slices (that is, the length of x along dimension dim), and numOut is the number of unique slices after deduplication.
- `sorted` defaults to true. The current implementation always outputs the result in ascending order. Slices containing NaN are not deduplicated, and NaNs are ordered after finite values. -0.0 and +0.0 are treated as equal.
- Output shapes: `y` has the same rank as `x`, with the dim dimension equal to the number of unique slices numOut. `idx` has shape [numInp] when return_inverse is true and a [1] placeholder output otherwise. `count` has shape [numOut] when return_counts is true and a [1] placeholder output otherwise.
- When `x` is an empty tensor or the size of dimension `dim` is 0, the outputs are empty tensors.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| Graph mode | - | No standalone graph construction sample is provided in this repository; the UniqueDim operator can be invoked through the [operator definition](op_host/unique_dim_def.cpp). |
