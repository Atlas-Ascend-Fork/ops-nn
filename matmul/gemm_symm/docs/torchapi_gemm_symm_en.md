# gemm_symm

## Applicable Products

<!-- npu="960" id11 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Not supported
<!-- end id5 -->

## Function

- Description:

  Symmetric matrix multiplication API. `is_inplace` selects one of two symmetric modes (the inplace mode corresponds to cublas `symm`):

  - `is_inplace=False` (output-symmetric): computes `Y = α × (A @ B) + β × C` and writes the result to the independent output `Y` (a new tensor); `c` is not modified. The caller guarantees that `A @ B` and `C` are symmetric.
  - `is_inplace=True` (default, input-symmetric): `side` determines which operand is the symmetric matrix. With `side="left"` (default), `a` is the symmetric matrix (only the `fill_mode` triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and `b` is dense, computing `C_out = α × (A_sym @ B) + β × C`; with `side="right"` (temporarily not supported), `b` is the symmetric matrix (only the `fill_mode` triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and `a` is dense, computing `C_out = α × (A @ B_sym) + β × C`. The result is written back into `c` in place and `c` itself (the same Tensor object) is returned.

<!-- npu="950" id12 -->
- <term>Ascend 950PR&950DT products</term>: Supports inplace and non-inplace modes.
<!-- end id12 -->
<!-- npu="960" id14 -->
- <term>Ascend 960DT products</term>: Supports inplace mode only.
<!-- end id14 -->

- Formula:

  `is_inplace=False` (`a` is `(..., m, k)`, `b` is `(..., k, m)`, 2-3 dimensions):

  $$
  Y = \alpha \times (A @ B) + \beta \times C
  $$

  `is_inplace=True` (2-6 dimensions):

  - `side="left"` (default; `a` is the symmetric matrix, `b` is dense):

    $$
    C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
    $$

  - `side="right"` (temporarily not supported; `b` is the symmetric matrix, `a` is dense):

    $$
    C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
    $$

  `side` supports only `"left"` (`"right"` is temporarily not supported).

## Prototype

```python
cann_ops_nn.gemm_symm(a, b, c, *, alpha=1.0, beta=1.0,
                     transpose_a=False, transpose_b=False,
                     is_inplace=True, fill_mode="up", side="left",
                     cube_math_type=0) -> Tensor
```

> Note: with `is_inplace=True`, `c` is the in-place input/output buffer: it is modified and the same tensor `c` is returned. There is a single external interface `cann_ops_nn.gemm_symm` (backed by `torch.ops.cann_ops_nn.gemm_symm`); internally it routes to the matching aclnn implementation according to `is_inplace` (`is_inplace=True` routes to `InplaceGemmSymm`; `is_inplace=False` uses the non-inplace implementation).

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
        <td>Left matrix A in the formula.<br>non-inplace: <code>(..., m, k)</code> when <code>transpose_a=False</code>, and stored transposed as <code>(..., k, m)</code> when <code>transpose_a=True</code>;<br>inplace: symmetric matrix when <code>side="left"</code> (only the triangle selected by <code>fill_mode</code> including the diagonal is valid; the mirrored triangle may hold arbitrary data), dense matrix when <code>side="right"</code> (temporarily not supported); <code>transpose_a</code> has no effect and is ignored. Supports non-contiguous tensors.</td>
        <td>float16, bfloat16; float32 for inplace (HF32)</td>
        <td>non-inplace: 2-3 dimensions; inplace: 2-6 dimensions with leading batch axes</td>
    </tr>
    <tr>
        <td>b</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Right matrix B in the formula.<br>non-inplace: <code>(..., k, m)</code> when <code>transpose_b=False</code>, and stored transposed as <code>(..., m, k)</code> when <code>transpose_b=True</code>;<br>inplace: dense matrix when <code>side="left"</code>, symmetric matrix when <code>side="right"</code> (only the triangle selected by <code>fill_mode</code> including the diagonal is valid; the mirrored triangle may hold arbitrary data; temporarily not supported); stored transposed when <code>transpose_b=True</code>. The data type must be consistent with a. Supports non-contiguous tensors.</td>
        <td>float16, bfloat16; float32 for inplace (HF32)</td>
        <td>Same dimension count as a; batch axes consistent with a</td>
    </tr>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Residual matrix C in the formula.<br>non-inplace: <code>(..., m, m)</code>, not modified in place; when <code>beta</code> is 0 C is not read but must still be passed;<br>inplace: <code>(..., m, n)</code>, the in/out buffer updated in place; the result is written back to this Tensor and the same Tensor object is returned; batch axes consistent with a (no broadcasting). Supports non-contiguous tensors.</td>
        <td>float16, bfloat16; float32 for inplace (HF32)</td>
        <td>non-inplace: <code>(..., m, m)</code>; inplace: <code>(..., m, n)</code></td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling factor of the matrix multiplication result, corresponding to α in the formula. Defaults to 1.0.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Scalar</td>
        <td>Optional</td>
        <td>Scaling factor of C, corresponding to β in the formula. Defaults to 1.0.</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_a</td>
        <td>bool</td>
        <td>Optional</td>
        <td>Whether to interpret a in the transposed layout. non-inplace: when True, a is stored as <code>(..., k, m)</code>; inplace: ignored. Defaults to False.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_b</td>
        <td>bool</td>
        <td>Optional</td>
        <td>Whether to interpret b in the transposed layout. non-inplace: when True, b is stored as <code>(..., m, k)</code>; inplace: when True, b is stored as <code>(..., n, m)</code> and interpreted as <code>(..., m, n)</code>. Defaults to False.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>is_inplace</td>
        <td>bool</td>
        <td>Optional</td>
        <td>Whether to accumulate in place: <code>True</code> (default, input-symmetric, updated in place into c) or <code>False</code> (output-symmetric). Defaults to <code>True</code>.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>fill_mode</td>
        <td>str</td>
        <td>Optional</td>
        <td>non-inplace: only <code>"full"</code> is supported;<br>inplace: <code>"up"</code> (upper triangle, including the diagonal) or <code>"low"</code> (lower triangle, including the diagonal), selecting the valid triangle of a. Defaults to <code>"up"</code>.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>side</td>
        <td>str</td>
        <td>Optional</td>
        <td>non-inplace: only <code>"out"</code> is supported;<br>inplace: <code>"left"</code> (default) means <code>a</code> is the symmetric matrix (<code>A_sym @ B</code>); <code>"right"</code> means <code>b</code> is the symmetric matrix (<code>A @ B_sym</code>, temporarily not supported).</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>cube_math_type</td>
        <td>int</td>
        <td>Optional</td>
        <td>Cube computation precision mode, range <code>0-4</code>, default <code>0</code>. For non-inplace with float16/bfloat16 inputs the output dtype is kept (<code>0</code>), <code>4</code> keeps the fp32 product through Fixpipe and other values cast to the output dtype; for inplace, float16/bfloat16 ignore this value (keep input dtype), while float32 accepts only <code>1</code> or <code>3</code> (HF32 compute, fp32 accumulate/output) and rejects other values.</td>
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
        <td>y / c</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>non-inplace: a new tensor Y (c is not modified);<br>inplace: the input c itself (same Tensor object), updated in place to C_out.</td>
        <td>Same as a</td>
        <td>non-inplace: <code>(..., m, m)</code>; inplace: <code>(..., m, n)</code></td>
    </tr>
</tbody>
</table>

## Constraints

- This API supports use in inference scenarios.
- The data types of a, b, c (and the output) must be consistent; FLOAT16 and BFLOAT16 are supported, and `is_inplace=True` additionally supports FLOAT32 (HF32 compute; `cube_math_type` must be `1` or `3`). Only the ND data format is supported. Non-contiguous tensors are supported.
- Mode parameter constraints: `is_inplace=False` supports only `side="out"` and `fill_mode="full"`; `is_inplace=True` supports only `side="left"` and `fill_mode="up"`/`"low"`; `side` selects which operand is symmetric (`left`: `a`; `right`: `b`). Python defaults are `is_inplace=True`, `side="left"` and `fill_mode="up"`; non-inplace mode must explicitly pass `is_inplace=False`, `side="out"` and `fill_mode="full"`. `side="right"` is temporarily not supported.
- `is_inplace=False`: only 2 or 3 dimensions are supported; m is in `[1, INT32_MAX]`, k and batch are in `[0, INT32_MAX]`. When k is 0 or α is 0, no matrix multiplication is performed and the output is `β × C` (all zeros when β is 0). `y` is an independent output and c is not updated in place; the caller must guarantee `A @ B` is symmetric, and when β is not 0 the symmetry of the output also depends on C being symmetric.
- `is_inplace=True`: 2-6 dimensions with leading batch axes; `side="left"` makes `a` symmetric and `b` dense, `side="right"` makes `b` symmetric and `a` dense (temporarily not supported); `transpose_a` is ignored and `transpose_b` takes effect (b is stored as `(..., n, m)`). `c` is required and updated in place. When m, n, or batch is 0 it is an empty-tensor no-op; α = 0 yields `β × C`; β = 0 does not read C (NaN/Inf in C does not propagate).
- Inplace mode: m, n, and the batch-axis product must be in `[0, INT32_MAX]`.
- The batch axes of c must be consistent with those of a (neither in-place update nor residual update supports broadcasting).

## Deterministic Computation

Deterministic computation is supported by default (each output block is accumulated by a single Mmad chain in a fixed order, with no atomic operations and no split-K reduction).

## Examples

- non-inplace mode (single-operator eager)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a = torch.randn(m, k, dtype=torch.float16).npu()
  b = torch.randn(k, m, dtype=torch.float16).npu()
  c = torch.randn(m, m, dtype=torch.float16).npu()

  # non-inplace mode: Y = alpha * (A @ B) + beta * C into a new tensor (side="out", fill_mode="full" must be explicit).
  y = cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, is_inplace=False, fill_mode="full", side="out")
  print("result: ", y)
  ```

- inplace mode (single-operator eager, updated in place into c)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, n = 128, 64
  a = torch.randn(m, m, dtype=torch.float16).npu()
  a = 0.5 * (a + a.t())  # symmetrize the input; only the fill_mode triangle is valid
  b = torch.randn(m, n, dtype=torch.float16).npu()
  c = torch.randn(m, n, dtype=torch.float16).npu()

  # C_out = alpha * (sym(A) @ B) + beta * C, written back into c; the return value is c itself.
  c = cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, is_inplace=True, fill_mode="up", side="left")
  print("result: ", c)
  ```

- inplace mode with transpose_b (b stored as `(n, m)`)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, n = 128, 64
  a = torch.randn(m, m, dtype=torch.float16).npu()
  a = 0.5 * (a + a.t())
  b_t = torch.randn(n, m, dtype=torch.float16).npu()  # transpose_b=True: stored as (n, m)
  c = torch.randn(m, n, dtype=torch.float16).npu()

  c = cann_ops_nn.gemm_symm(a, b_t, c, is_inplace=True, fill_mode="up", transpose_b=True)
  print("result: ", c)
  ```
