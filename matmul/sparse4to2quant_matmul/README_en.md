# Sparse4to2QuantMatmul

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| --- | --- |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |

## Function

- Operator function: Performs quantized matrix multiplication with a right matrix compressed using 4:2 sparsity, dequantizes the result, and adds an optional bias.
- Formula:

  $$
  y = (x @ W) \odot x\_scale \odot sparse\_weight\_scale + bias
  $$

  $W$ is the logical right matrix represented by the sparse weights and indices. $@$ denotes matrix multiplication, and $\odot$ denotes elementwise multiplication with broadcasting.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| x | Input | Left matrix. | INT8 | ND |
| sparse_weight | Input | Compressed sparse right matrix. Corresponds to `sparseWeight` in the aclnn API. | INT8 | FRACTAL_NZ |
| index | Input | Indices generated when compressing the right matrix. | UINT8 | ND |
| x_scale | Input | Dequantization scale of the left matrix. Corresponds to `xScale` in the aclnn API. | FLOAT32 | ND |
| sparse_weight_scale | Input | Dequantization scale of the right matrix. Corresponds to `sparseWeightScale` in the aclnn API. | FLOAT32 | ND |
| bias | Optional input | Bias added after dequantization. Treated as zero if omitted. | BFLOAT16 | ND |
| y | Output | Result, corresponding to `out` in the aclnn API. | BFLOAT16 | ND |
| dtype | Attribute | Output data type. Only BFLOAT16 is supported. The aclnn API obtains this value from `out`. | INT64 | - |

## Constraints

- For an input `x` of shape `[M, K]`, the output shape is `[M, N]`. Both `M` and `N` must be in `[1, INT32_MAX]`, and `K` must be in `[1, 65535]`.
- Use the matching `sparseWeight` and `index` buffers returned by [aclnnTransSparse4to2Para](docs/aclnnTransSparse4to2Para_en.md). Keep all padding in both buffers. The logical shapes are `[N, ceil(K / 8) * 4]` and `[N, ceil(K / 8)]`, respectively.
- When creating the `aclTensor` objects, set the storage format to `FRACTAL_NZ` for `sparseWeight` and `ND` for `index`. Use the 4D `StorageShape` returned by the compression API for each tensor. The matrix multiplication API does not rearrange the data.
- Empty tensors are not supported.
- Non-contiguous tensors are not supported.

## Invocation Description

| Invocation method | Sample code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_sparse4to2quant_matmul](examples/test_aclnn_sparse4to2quant_matmul.cpp) | Call [aclnnSparse4to2QuantMatmulWeightNz](docs/aclnnSparse4to2QuantMatmulWeightNz_en.md). |
