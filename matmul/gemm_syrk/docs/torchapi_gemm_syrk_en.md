# gemm_syrk

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Description

- API function:

  It implements the symmetric rank-k update (syrk, referring to the cublas `syrk`) computation and updates the symmetric matrix C in place. The underlying `aclnnGemmSyrk` API is encapsulated, binding c as both the input and output of the operator (the same device buffer). The computation result is written back completely to the entire symmetric matrix (both the upper and lower triangles are written). When transpose_x is True, a is stored in the transposed (k, m) layout, corresponding to the OP_T semantics of the cublas syrk.

- Formula (transpose_x = False, where a is (…, m, k) with 2-6 dimensions and batch axes at the front):

  <div>
  C = α × (A @ A<sup>T</sup>) + β × C
  </div>

  When transpose_x = True, a is stored in the transposed (…, k, m) layout:

  <div>
  C = α × (A<sup>T</sup> @ A) + β × C
  </div>

## Prototype

```python
cann_ops_nn.gemm_syrk(a, c, *, alpha=None, beta=None, transpose_x=False,
                     fill_mode="full") -> Tensor
```

## Parameters

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>a</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Input matrix A, corresponding to A in the formula. When transpose_x is True, it is stored in the transposed (k, m) layout, where m is the last dimension of a. The data type must be consistent with c. Non-contiguous tensors are supported.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(…, m, k) with 2-6 dimensions and batch axes at the front; (…, k, m) when transpose_x=True</td>
    </tr>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Symmetric matrix C, corresponding to C in the formula. It is updated in place: the computation result is written back directly to the memory of this tensor. The last two dimensions are equal and equal to the m axis of a, and the batch axes are consistent with a (broadcasting is not supported). Non-contiguous tensors are supported.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(…, m, m) (consistent with the batch axes of a)</td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling coefficient of the matrix multiplication result, corresponding to α in the formula. The default value is 1.0 when it is None.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling coefficient of C, corresponding to β in the formula. The default value is 1.0 when it is None.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_x</td>
        <td>bool</td>
        <td>Optional</td>
        <td>Whether to interpret a in the transposed layout. When True, a is stored as (k, m), and C = alpha * (A^T @ A) + beta * C is computed. The default value is False.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>fill_mode</td>
        <td>str</td>
        <td>Optional</td>
        <td>Output region mode: "full" (complete symmetric matrix)/"up" (upper triangle)/"low" (lower triangle). Currently, only "full" is supported. The default value is "full".</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Return Value

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>Output Name</th>
    <th>Output Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Symmetric matrix C after the in-place update (that is, the input c itself, the same tensor object). The computation result is written back completely to the entire symmetric matrix.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(…, m, m) (consistent with the batch axes of a)</td>
    </tr>
</tbody>
</table>

## Constraints

- This API supports inference scenarios.
- The data types of a and c must be consistent (float16, bfloat16, or float32). Only the ND data format is supported, and the dimensions range from 2 to 6.
- The Cube computation precision of float32 input follows the global hf32 configuration: `torch_npu.npu.matmul.cube_math_type` is used first; when it is not set, USE_HF32 (enabled) or KEEP_DTYPE (disabled, in which case float32 input is not supported) is selected according to `torch.npu.matmul.allow_hf32`. This API does not provide the per-operator `cube_math_type` parameter.
- c must be a square matrix with the m axis consistent with a (when transpose_x is True, m is the last dimension of a), and the batch axes are consistent with a (in-place update does not support broadcasting).
- When the k axis is 0 or alpha is 0, the API automatically routes to the element-wise computation C = beta * C without entering the matmul computation path.
- fill_mode currently supports only "full"; "up"/"low" are reserved values and are not implemented yet.
- It is recommended that input c be a symmetric matrix: when beta is not 0, the symmetry of the output matrix depends on the symmetry of input c.
- Non-contiguous tensors are supported, and no additional contiguous operation is required.
- When the product of the m axis or batch axes is 0, the API returns success directly without starting the Kernel.
- The value ranges of each m and k dimension and the multi-dimensional batch product are [0, 2147483647].

## Deterministic Computation

Deterministic computation is supported by default (each output tile is accumulated by a single Mmad chain in a fixed order, without atomic operations or K-split reduction).

## Examples

- Single-operator mode call (eager):

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a = torch.randn(m, k, dtype=torch.float16).npu()
  c = torch.randn(m, m, dtype=torch.float16).npu()
  c = 0.5 * (c + c.t())  # Symmetrize the input

  alpha, beta = 1.0, 1.0
  # In-place update: the return value is the input c itself
  c = cann_ops_nn.gemm_syrk(a, c, alpha=alpha, beta=beta)
  print("result: ", c)
  ```

- Transposed input call (transpose_x):

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a_t = torch.randn(k, m, dtype=torch.float16).npu()  # Transposed (k, m) storage
  c = torch.randn(m, m, dtype=torch.float16).npu()
  c = 0.5 * (c + c.t())

  # C = alpha * (A^T @ A) + beta * C, where A is the transposed storage represented by a_t
  c = cann_ops_nn.gemm_syrk(a_t, c, transpose_x=True)
  print("result: ", c)
  ```
