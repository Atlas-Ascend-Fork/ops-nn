# ScatterNonAliasingAdd

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: ScatterNonAliasingAdd performs a "copy first, then scatter-accumulate" operation. The operator copies the entire input tensor x to output y, and then accumulates the values in updates to the corresponding positions of y according to the multi-dimensional index positions specified by indices. Output y does not share memory with input x (Non-Aliasing).

- Formula:

$$
y = \text{copy}(x)
$$
$$
y[\text{indices}[i]] \mathrel{+}= \text{updates}[i], \quad i = 0, 1, \ldots, N-1
$$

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
      <td>x</td>
      <td>Input</td>
      <td>Source tensor. The output is its copy with updates scattered and accumulated.</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>Multi-dimensional index tensor, with rank(indices) ≥ 1 and shape[-1] = K ≤ rank(x). It specifies the scatter target positions.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>Input</td>
      <td>Tensor of update values to be accumulated, with shape = indices.shape[:-1] + x.shape[K:] and dtype = x.dtype.</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor, with shape = x.shape and dtype = x.dtype.</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Output y does not share memory with input x (Non-Aliasing), and y is an independently allocated tensor.
- All inputs and outputs use FORMAT_ND (contiguous storage), and non-contiguous tensors are not supported.
- The rank of indices must be greater than or equal to 1 and less than or equal to 8, and the last dimension indicates the index depth K. An indices tensor with rank > 8 is rejected by the CANN platform dynamic wrapper pre-check (RANK_LIMIT=8) with E80012.
- The rank of x must be less than or equal to 8.
- The dtype of updates must be the same as x.
- The shape of updates must be indices.shape[:-1] + x.shape[K:]. When the result is a scalar, updates can be a scalar with shape () or a single-element tensor with shape (1,).
- Empty tensors are supported: when x contains a zero dimension (x has zero elements), output y is an empty tensor with the same shape; when any dimension in indices.shape[:-1] is 0 (the number of scatter rows N is 0), output y is a full copy of x.
- Repeated indices are accumulated multiple times in the order of indices; when afterAxis=1 and the number of scatter rows N is large, the SIMT atomic-add path is used and the floating-point accumulation order may vary; other paths are deterministic.
- Each index value in indices must satisfy 0 ≤ index < x.shape[dim]. Negative indices and out-of-bounds indices are not supported. The operator does not validate index validity. You must ensure that the indices are valid; otherwise, the result is undefined.
- Static shape, dynamic shape, and dynamic rank are supported: at graph compile time, -1 indicates an unknown dimension and -2 indicates an unknown rank. Output y inherits the shape and rank of x; at run time, dimensions are resolved to concrete values and then validated against the constraints above.
- When the dtype, format, rank, K, or shape constraints above are not satisfied, the operator returns a failure during graph construction, compilation, or tiling and does not execute the kernel. The specific error code depends on the stage at which the rejection occurs.

## Implementation Notes

- The primary path uses SIMD (DMA data movement + vector register computation, `op_kernel/arch35/scatter_non_aliasing_add_simd.h`): target slots are partitioned across cores, each core exclusively owns its target range without cross-core contention, and scatter accumulation follows the original row order of indices. FLOAT16 accumulates in on-chip UB fp32 slots and is rounded to fp16 once on write-back; the SIMD path does not use a GM workspace. FLOAT/INT32 accumulate directly on the output.
- The SIMT implementation is kept as the fallback path (`op_kernel/arch35/scatter_non_aliasing_add_simt.h`): tiling automatically switches to SIMT when 64-bit offsets are required (total elements, per-core elements, scatter rows N, update elements per row, or the products N×K and N×update elements per row exceed the INT32 range) or when the platform UB size is less than 160 KB.
- When afterAxis<=64 and the number of scatter rows N>=65536, the SIMT atomic-add path is used (asc_atomic_add partitioned by update rows), avoiding per-row DMA and synchronization overhead for large numbers of small rows: FLOAT/INT32 accumulate atomically directly on the output; FLOAT16 accumulates atomically on a GM fp32 workspace (extra workspace required, enabled when total elements <= 256M) and rounds to fp16 once at the end, avoiding NaN/Inf from intermediate fp16 overflow.

## Invocation Description

The operator does not provide a standalone aclnn API and supports only GE graph mode invocation.

| Invocation method | Sample code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode | [test_geir_scatter_non_aliasing_add](examples/arch35/test_geir_scatter_non_aliasing_add.cpp) | Invoke the ScatterNonAliasingAdd operator through the [operator IR](op_graph/scatter_non_aliasing_add_proto.h) API. |

Sample input: x is [3, 2] FLOAT32 (all elements are 1), indices is [2, 1] INT32 (values [[0], [2]]), updates is [2, 2] FLOAT32 (all elements are 1), and the output y is [3, 2] FLOAT32 (values [[2, 2], [1, 1], [2, 2]]). In the repository root, run `bash build.sh --run_example scatter_non_aliasing_add graph --soc=ascend950` to compile and run the sample.
