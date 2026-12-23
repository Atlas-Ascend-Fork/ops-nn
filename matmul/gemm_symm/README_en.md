# GemmSymm

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| ---- | :----:|
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: `GemmSymm` exposes two symmetric-matrix multiply modes on the same aclnn interface through `is_inplace`:
  - `is_inplace=False` (output-symmetric): computes `Y = alpha * (A @ B) + beta * C` into the independent output `y`. The caller guarantees that `A @ B` is symmetric; `c` must also be symmetric when `beta` is nonzero.
  - `is_inplace=True` (default, input-symmetric, cublas `symm`): `side` determines which operand is the symmetric matrix. With `side="left"` (default), `a` is the symmetric matrix (only the `fill_mode` triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and `b` is dense, computing `C_out = alpha * (A_sym @ B) + beta * C`; with `side="right"` (temporarily not supported), `b` is the symmetric matrix (only the `fill_mode` triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and `a` is dense, computing `C_out = alpha * (A @ B_sym) + beta * C`. The result is written back into `c` in place; the aclnn output `y` must be `nullptr`.

- <term>Ascend 950PR&950DT products</term>: Supports inplace and non-inplace modes.
- <term>Ascend 960DT products</term>: Supports inplace mode only.

- Formula:

  - `is_inplace=False` (`a` is `(..., m, k)` and `b` is `(..., k, m)`, rank 2-3):

    $$
    Y = \alpha \times (A @ B) + \beta \times C
    $$

    When `transpose_a=true`, `a` is stored as `(..., k, m)`; when `transpose_b=true`, `b` is stored as `(..., m, k)`. Transposes change only the input layout; the output is always `(..., m, m)`.

  - `is_inplace=True` (rank 2-6 with leading batch axes):

    - `side="left"` (default; `a` is the symmetric matrix, `b` is dense):

      $$
      C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
      $$

    - `side="right"` (temporarily not supported; `b` is the symmetric matrix, `a` is dense):

      $$
      C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
      $$

    `side` supports only `"left"` (`"right"` is temporarily not supported); when `transpose_b=true`, `b` is stored as `(..., n, m)`; `fill_mode` is `"up"`/`"low"` and selects the valid upper/lower triangle of the symmetric matrix (`a` for `side="left"`, `b` for `side="right"`).

- Implementation:
  - The non-inplace mode uses the CATLASS symmetric GEMM kernel (headers under `op_kernel/arch35/catlass`, no external catlass dependency) and writes the full symmetric matrix; each diagonal block is stored once and each off-diagonal pair `(m, n)`/`(n, m)` uses the same product.
  - The inplace mode is implemented in `matmul/inplace_gemm_symm/` with the Blaze `MatmulSymm` assembly: work items are `(row panel i, N chunk nc)` tiles; the A side fetches only the stored triangle and reuses L1 data, the AIV diagonal prologue builds symmetric diagonal images in workspace, and the epilogue performs the in-place `alpha * acc + beta * C` update.
  - Short-circuit paths: in non-inplace mode, `k == 0` or `alpha == 0` skips the matmul and outputs `beta * C`; in inplace mode, `m`, `n`, or batch product equal to 0 is an empty-tensor no-op, `alpha == 0` outputs `beta * C`, and `beta == 0` does not read `c`. In non-inplace mode aclnn may pass `c = nullptr` only when `beta == 0` (the torch interface requires `c`).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| ---- | ---- | ---- | ---- | ---- |
| a | Input | non-inplace: left matrix A, `(..., m, k)` (`(..., k, m)` when `transpose_a=true`); inplace: symmetric matrix when `side="left"` (only the `fill_mode` triangle valid), dense matrix when `side="right"` (temporarily not supported). | FLOAT16, BFLOAT16, FLOAT32 (inplace only, HF32) | ND |
| b | Input | non-inplace: right matrix B, `(..., k, m)` (`(..., m, k)` when `transpose_b=true`); inplace: dense matrix when `side="left"`, symmetric matrix when `side="right"` (only the `fill_mode` triangle valid; temporarily not supported). | Same as a | ND |
| c | Input/Output | Residual matrix C. non-inplace: `(..., m, m)`, not modified in place; required by the torch interface, while aclnn may pass `nullptr` when `beta == 0`; inplace: required `(..., m, n)`, used as the in/out buffer and updated in place. | Same as a | ND |
| y | Output | Result matrix Y. non-inplace: independent output `(..., m, m)`; inplace: must be `nullptr`, result written back into `c`. | Same as a | ND |
| alpha | Attribute | Scaling factor of the matmul result. Default 1.0. | FLOAT | - |
| beta | Attribute | Scaling factor of C. Default 1.0. | FLOAT | - |
| transpose_a | Attribute | non-inplace: whether `a` is interpreted as transposed; inplace: ignored. Default false. | BOOL | - |
| transpose_b | Attribute | Whether `b` is interpreted as transposed. Default false. | BOOL | - |
| is_inplace | Attribute | Whether to accumulate in place: `True` (default, input-symmetric, updates `c` in place) or `False` (output-symmetric). | BOOL | - |
| fill_mode | Attribute | Only `"full"` is supported when `is_inplace=False`; when `is_inplace=True`, `"up"` (default) or `"low"` selects the valid triangle of the symmetric matrix (`a` for `side="left"`, `b` for `side="right"`). | STRING | - |
| side | Attribute | Only `"out"` is supported when `is_inplace=False`; when `is_inplace=True`, `"left"` (default) means `a` is symmetric (`A_sym @ B`), and `"right"` means `b` is symmetric (`A @ B_sym`, temporarily not supported). | STRING | - |
| cube_math_type | Attribute | Cube computation precision mode, range 0-4; in non-inplace mode FLOAT16/BFLOAT16 should use 0 (`4` keeps the product in fp32 through Fixpipe); in inplace mode 16-bit inputs ignore this value and FLOAT32 supports only 1 or 3. | INT | - |

## Constraints

- Data types: non-inplace mode supports FLOAT16 and BFLOAT16; inplace mode additionally supports FLOAT32 (HF32 compute, `cube_math_type` must be 1 or 3, with fp32 accumulation and output). All of a, b, c, and y must share the same dtype within one call; only the ND format is supported; the torch API supports non-contiguous tensors.
- Dimensions and ranges: non-inplace mode supports rank 2-3 only, with m in `[1, INT32_MAX]` and k and batch in `[0, INT32_MAX]`; inplace supports rank 2-6 with leading batch axes, and the batch axes must match across inputs (no broadcasting), with m, n, and every batch-axis product in `[0, INT32_MAX]`.
- Mode parameter constraints: `is_inplace=False` supports only `side="out"` and `fill_mode="full"`; `is_inplace=True` supports only `side="left"` (`"right"` is temporarily not supported) and `fill_mode="up"`/`"low"`; `side` selects which operand is symmetric (`left`: `a`; `right`: `b`). In inplace mode, `transpose_a` is ignored and `transpose_b` takes effect. Python defaults are `is_inplace=True`, `side="left"` and `fill_mode="up"`; non-inplace mode must explicitly pass `is_inplace=False`, `side="out"` and `fill_mode="full"`.
- In non-inplace mode, the caller must guarantee that `A @ B` (after `transpose_a`/`transpose_b`) is symmetric; when `beta != 0`, the output symmetry also depends on `c` being symmetric.
- Graph mode: not supported yet.

## Invocation Description

<table><thead>
  <tr>
    <th>Invocation method</th>
    <th>Invocation sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn invocation</td>
    <td><a href="./examples/arch35/test_aclnn_gemm_symm.cpp">test_aclnn_gemm_symm</a><br><a href="./examples/arch35/test_aclnn_gemm_symm_inplace.cpp">test_aclnn_gemm_symm_inplace</a></td>
    <td>Two-phase interface: <code>aclnnGemmSymmGetWorkspaceSize</code> + <code>aclnnGemmSymm</code>, with the mode parameter selecting inplace or non-inplace mode. For the prototype and parameters, refer to <a href="./docs/aclnnGemmSymm_en.md">aclnnGemmSymm</a>.</td>
  </tr>
  <tr>
    <td>torch invocation</td>
    <td><a href="./docs/torchapi_gemm_symm_en.md">torchapi_gemm_symm</a></td>
    <td><code>cann_ops_nn.gemm_symm(a, b, c, *, alpha=1.0, beta=1.0, transpose_a=False, transpose_b=False, is_inplace=True, fill_mode="up", side="left", cube_math_type=0)</code>. In inplace mode, <code>c</code> is updated in place and returned; this is the only external interface.</td>
  </tr>
  <tr>
    <td>Graph-mode invocation</td>
    <td>-</td>
    <td>Not supported yet (see Constraints).</td>
  </tr>
</tbody>
</table>

## Directory Structure

```text
gemm_symm/
├── CMakeLists.txt
├── op_api/                               # unified aclnn interface (inplace/non-inplace) and l0op
├── op_host/                              # OpDef and non-inplace mode infer-shape
├── op_kernel/arch35/                     # non-inplace mode CATLASS kernel
├── docs/                                 # aclnn/torchapi documentation
├── examples/arch35/                      # aclnn invocation examples (inplace/non-inplace)
├── torch_extension/                      # torch extension (gemm_symm)
└── tests/                                # UT/ST
```

The standalone inplace operator implementation (tiling/kernel) is located in `matmul/inplace_gemm_symm/`.
