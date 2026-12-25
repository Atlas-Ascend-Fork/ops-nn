# gemm_syrk

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:12:40.147Z pushedAt=2026-11-25T07:56:35.439Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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

## Function

- Description:

  Implements symmetric rank-k update (syrk, refer to cublas `syrk`) computation. Updates the symmetric matrix C in place: the underlying wrapper
  `aclnnGemmSyrk` binds c as both the input and output of the operator (the same device buffer). By default, fill_mode="full" writes the complete symmetric matrix; when fill_mode="up"/"low", only the target triangle (including the diagonal) is written, and the other side keeps its original values. When transpose_x is True, a is stored in the transposed
  (k, m) layout, corresponding to the OP_T semantics of cublas syrk.

- Formula (transpose_x = False, a is (..., m, k), 2-6 dimensions, preceded by batch axes):

  <div>
  C = α × (A @ A<sup>T</sup>) + β × C
  </div>

  When transpose_x = True, a is stored as the transposed (..., k, m):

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
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>a</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Input matrix A, corresponding to A in the formula. When transpose_x is True, it is stored as the transposed (k, m), where m is the last dimension of a. The data type must be consistent with c. Supports non-contiguous tensors.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(..., m, k), 2-6 dimensions, preceded by batch axes; (..., k, m) when transpose_x=True</td>
    </tr>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Symmetric matrix C, corresponding to C in the formula. In-place update: the computation result is directly written back to the memory of this tensor. The last two dimensions are equal and equal to the m axis of a, and the batch axes are consistent with a (broadcasting is not supported). Supports non-contiguous tensors.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(..., m, m) (consistent with the batch axes of a)</td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling factor of the matrix multiplication result, corresponding to α in the formula. Defaults to 1.0 when it is None.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling factor of C, corresponding to β in the formula. Defaults to 1.0 when it is None.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_x</td>
        <td>bool</td>
        <td>Optional</td>
        <td>Whether to interpret a in the transposed layout. When True, a is stored as (k, m), and C = alpha * (A^T @ A) + beta * C is computed. Defaults to False.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>fill_mode</td>
        <td>str</td>
        <td>Optional</td>
        <td>Output region mode: "full" (complete symmetric matrix) / "up" (upper triangle, including the diagonal) / "low" (lower triangle, including the diagonal); when "up"/"low" is used, the unwritten triangle keeps its original values. Defaults to "full".</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Return Values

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
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>The symmetric matrix C after the in-place update (that is, the input c itself, the same tensor object). When fill_mode="full", the complete symmetric matrix is written back; when "up"/"low", only the target triangle (including the diagonal) is written.</td>
        <td>float16, bfloat16, float32 (HF32/FP16)</td>
        <td>(..., m, m) (consistent with the batch axes of a)</td>
    </tr>
</tbody>
</table>

## Constraints

- This API supports use in inference scenarios.
- The data types of a and c must be consistent (float16, bfloat16, or float32). Only the ND data format is supported, and the dimension is 2-6.
- The Cube computation precision of float32 input follows the global hf32 configuration: `torch_npu.npu.matmul.cube_math_type` is used first; if it is not set, USE_HF32 (enabled) or KEEP_DTYPE (disabled, in which case float32 input is not supported) is selected according to `torch.npu.matmul.allow_hf32`. This API does not provide a per-operator `cube_math_type` parameter.
- c must be a square matrix and its m axis must be consistent with a (when transpose_x is True, m is the last dimension of a), and the batch axes must be consistent with a (in-place update does not support broadcasting).
- When the k axis is 0 or alpha is 0, the API automatically routes to element-wise computation C = beta * C and does not enter the matmul computation path; this degraded path supports only fill_mode="full".
- fill_mode supports "full"/"up"/"low"; "up"/"low" writes only the target triangle (including the diagonal), and the unwritten triangle keeps its original values.
<!-- npu="960,950" id8 -->
- Supports DAV_3510 (Ascend 950PR/950DT, MIX 1 AIC:2 AIV) and DAV_9201 (Ascend 960DT products, MIX 1 AIC:1 AIV); on 9201, up/low is written in a single fixpipe full output without split-M.
<!-- end id8 -->
- When the input is FLOAT32 and the global Cube computation precision is USE_FP16, fill_mode does not support "up"/"low" (FP16 down-precision writeback of the whole tensor would corrupt the original values of the unwritten triangle). Use HF32 instead.
- It is recommended that the input c be a symmetric matrix: when beta is not 0, the symmetry of the output matrix depends on the symmetry of the input c.
- Non-contiguous tensors are supported, and no additional contiguous conversion is required.
- When the product of the m axis or the batch axes is 0, the API directly returns success and does not launch the Kernel.
- The value range of each dimension of m, k, and the multi-dimensional batch product is [0, 2147483647].

## Deterministic Computation

Deterministic computation is supported by default (each output tile is accumulated by a single Mmad chain in a fixed order, with no atomic operations and no split-K reduction).

## Examples

- Single-operator mode call (eager)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a = torch.randn(m, k, dtype=torch.float16).npu()
  c = torch.randn(m, m, dtype=torch.float16).npu()
  c = 0.5 * (c + c.t())  # Symmetrize the input.

  alpha, beta = 1.0, 1.0
  # In-place update: the return value is the input c itself.
  c = cann_ops_nn.gemm_syrk(a, c, alpha=alpha, beta=beta)
  print("result: ", c)
  ```

- Transposed input call (transpose_x)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a_t = torch.randn(k, m, dtype=torch.float16).npu()  # Transposed (k, m) storage.
  c = torch.randn(m, m, dtype=torch.float16).npu()
  c = 0.5 * (c + c.t())

  # C = alpha * (A^T @ A) + beta * C, where A is the transposed storage represented by a_t.
  c = cann_ops_nn.gemm_syrk(a_t, c, transpose_x=True)
  print("result: ", c)
  ```
