# ScatterAddWithAxis

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Atlas A2 products</term> | √ |

## Function

Adds elements of `updates` to `var` along the given axis. For each coordinate of `indices`, replace its component on the specified axis with the index value at that coordinate to obtain the destination. Repeated indices accumulate in order. All other elements of `var` remain unchanged.

For example, `var = [10, 20, 30]`, `indices = [1, 1, -1]`, `updates = [1, 2, 3]`, and `axis = 0` produce `[10, 23, 33]`.

## Parameters

The table lists the types supported by the graph operator prototype. Let $r$ be the rank of `var` and $n$ the size of the specified axis.

| Name | Kind | Description | Data type | Format |
| --- | --- | --- | --- | --- |
| `var` | Input | Tensor to update. | FLOAT16, BFLOAT16, FLOAT, INT32, INT8, UINT8 | ND |
| `indices` | Input | Values must be in $[-n,n)$. Negative indices wrap once by adding $n$. Any out-of-range index raises an error before the output is written. | INT32, INT64 | ND |
| `updates` | Input | Values to add. Must have the same type as `var`. | FLOAT16, BFLOAT16, FLOAT, INT32, INT8, UINT8 | ND |
| `axis` | Required attribute | Axis in $[-r,r)$. Negative axes are normalized by adding $r$. | INT | - |
| `var` | Output | Has the same shape and data type as the input `var`. Shared storage allows in-place updates. With separate storage, the input remains unchanged. | FLOAT16, BFLOAT16, FLOAT, INT32, INT8, UINT8 | ND |

## Constraints

- All three inputs must have the same rank. In every dimension, the size of `indices` must be at most that of `updates`.
- In every dimension except the specified axis, the size of `indices` must be at most that of `var`.
- Integer sums wrap at the bit width of `var`. For example, adding 1 to the maximum INT32 value yields the minimum INT32 value.

## Invocation

| Mode | Example | Description |
| --- | --- | --- |
| Graph | [test_geir_scatter_add_with_axis](./examples/test_geir_scatter_add_with_axis.cpp) | Uses the [operator prototype](./op_graph/scatter_add_with_axis_proto.h) to check a negative axis, negative indices, and repeated indices. |
