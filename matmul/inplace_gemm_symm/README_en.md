# InplaceGemmSymm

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

- Operator function: in-place matrix multiplication, computing `C_out = alpha * (A_sym @ B) + beta * C`. `side` determines which operand is symmetric: `side="left"` (default) makes `a` symmetric (only the `fill_mode` triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and `b` dense; `side="right"` (temporarily not supported) makes `b` symmetric and `a` dense. `c` is both input and output (in/out buffer), and the result is written back into `c` in place.
- Formula:

  $$
  C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
  $$

  `side` supports only `"left"` (A<sub>sym</sub> on the left; `"right"` is temporarily not supported); `fill_mode` is `"up"` (default)/`"low"` and selects the valid triangle of the symmetric matrix (`a` for `side="left"`, `b` for `side="right"`). When `transpose_b=true`, `b` is stored as `(..., n, m)` and interpreted as `(..., m, n)`.

- Implementation: based on the Blaze `MatmulSymm` assembly (MIX: 1 AIC : 2 AIV on DAV_3510, 1 AIC : 1 AIV on DAV_9201/9202). Work items are `(row panel i, N chunk nc)` tiles; the A side fetches only the stored triangle and reuses L1 data (NZ/ZN dual view), the AIV diagonal prologue builds symmetric diagonal images in workspace, and the epilogue performs the in-place `alpha * acc + beta * C` update.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| ---- | ---- | ---- | ---- | ---- |
| a | Input | Symmetric matrix when `side="left"` (only the triangle selected by `fill_mode` is valid), dense matrix when `side="right"` (temporarily not supported). | FLOAT16, BFLOAT16, FLOAT32 (HF32) | ND |
| b | Input | Dense matrix when `side="left"`, symmetric matrix when `side="right"` (only the triangle selected by `fill_mode` is valid; temporarily not supported); stored transposed when `transpose_b=true`. | Same as a | ND |
| c | Input/Output | Dense matrix `(..., m, n)`, used as the in/out buffer and updated in place. | Same as a | ND |
| y | Output | Result output aliasing the `c` buffer. | Same as a | ND |
| alpha | Attribute | Scale of A<sub>sym</sub> @ B. Default 1.0. | FLOAT | - |
| beta | Attribute | Scale of C. Default 1.0. | FLOAT | - |
| transpose_a | Attribute | Ignored. Default false. | BOOL | - |
| transpose_b | Attribute | When true, `b` is stored transposed as `(..., n, m)` and interpreted as `(..., m, n)`. Default false. | BOOL | - |
| symm_type | Attribute | Internal GE attribute fixed to `"inplace"`; keeps the attribute order aligned across OpDef/L0/Host/Kernel ST and is not exposed externally. | STRING | - |
| op_impl_mode | Attribute | Cube compute mode; FLOAT32 uses HF32, 16-bit inputs keep their dtype. | INT | - |
| side | Attribute | `"left"` (default) means `a` is symmetric (`A_sym @ B`); `"right"` means `b` is symmetric (`A @ B_sym`, temporarily not supported). | STRING | - |
| fill_mode | Attribute | Valid triangle of the symmetric matrix: `"up"` (default) or `"low"` (`a` for `side="left"`, `b` for `side="right"`). | STRING | - |

## Constraints

- <term>Ascend 950PR&950DT products</term>: Supported (DAV_3510, MIX 1:2).
- <term>Ascend 960DT products</term>: Supported (DAV_9201/9202, MIX 1:1).
- a, b, c, and y must share the same dtype; FLOAT16, BFLOAT16, and FLOAT32 are supported. FLOAT32 uses the HF32 cube mode (fp32 accumulation and output). Only the ND (non-FRACTAL_NZ) format is supported.
- Supports rank 2-6 with leading batch axes; m, n, and the batch product must be in `[0, INT32_MAX]`, and the batch axes must match across inputs (no broadcasting).
- `side` supports only `"left"`; `fill_mode` only supports `"up"`/`"low"`; `transpose_a` is ignored and `transpose_b` takes effect.
- Short-circuit paths: when m, n, or the batch product is 0, it is an empty-tensor no-op; alpha == 0 outputs `beta * C` (all zeros without reading c when beta == 0); beta == 0 does not read c, so NaN/Inf in c does not propagate.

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
    <td>-</td>
    <td>No standalone public aclnn interface; called internally by <a href="../gemm_symm/docs/aclnnGemmSymm_en.md">aclnnGemmSymm</a> in inplace mode.</td>
  </tr>
  <tr>
    <td>torch invocation</td>
    <td>-</td>
    <td>Called internally by <a href="../gemm_symm/docs/torchapi_gemm_symm_en.md">gemm_symm</a> through <code>gemm_symm_inplace</code> when <code>is_inplace=True</code>.</td>
  </tr>
  <tr>
    <td>Graph-mode invocation</td>
    <td>-</td>
    <td>Not supported yet.</td>
  </tr>
</tbody>
</table>

## Directory Structure

```text
inplace_gemm_symm/
├── CMakeLists.txt
├── op_api/                              # l0op interface
├── op_host/
│   ├── inplace_gemm_symm_def.cpp        # OpDef registration
│   └── op_tiling/                       # standalone tiling and arch35 strategies
├── op_kernel/arch35/                    # Blaze kernel (MIX: 3510 1:2 / 9201 1:1)
└── tests/                               # ST
```
