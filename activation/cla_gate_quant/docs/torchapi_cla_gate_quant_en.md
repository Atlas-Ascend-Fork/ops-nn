# cla_gate_quant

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

  This fused operator applies head-wise gate weighting and merging to the two paths of the CLA (Cross-Layer Attention) and performs dual-axis dynamic block quantization. It is registered through the Torch Extension mechanism and encapsulates the underlying `aclnnClaGateQuant` API. It first applies the Sigmoid gate to the Attention outputs of the Global/CLA and Local/SWA branches separately and merges them with weighting, then reshapes the merged result to `[T, K]` (`K = N × D`) and performs block-based dynamic quantization along the K axis (`[1,32]` block, row-wise) and the T axis (`[32,1]` block, col-wise), outputting low-precision FP8/FP4 tensors and the corresponding E8M0 scale factors.

- Computation flow:

  1. Apply the two head-wise Sigmoid gates: `s_g = sigmoid(global_gate_logits)`, `s_l = sigmoid(local_gate_logits)`;
  2. Merge the gates: `merged = s_g * global_attn + s_l * local_attn`;
  3. Define the logical matrix before quantization: `X = reshape(merged, [T, K])`, where `K = N × D`;
  4. Perform row-wise quantization (along the K axis, `[1,32]` block) to obtain `row_data` and `row_scale`;
  5. When `dual_axis_flag=True`, additionally perform col-wise quantization (along the T axis, `[32,1]` block) to obtain `col_data` and `col_scale`; when `dual_axis_flag=False`, `col_data`/`col_scale` return empty tensors.

## Prototype

```python
cann_ops_nn.cla_gate_quant(
    global_attn,
    local_attn,
    global_gate_logits,
    local_gate_logits,
    *,
    dst_type=None,
    round_mode="rint",
    scale_alg=1,
    input_attn_layout="TND",
    dual_axis_flag=False,
) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

| Parameter | Parameter Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| `global_attn` | Tensor | Required | Attention output `O_g` of the Global/CLA branch. | `torch.float16`, `torch.bfloat16` | 3-dimension `[T, N, D]` |
| `local_attn` | Tensor | Required | Attention output `O_l` of the Local/SWA branch, with the same shape as `global_attn`. | `torch.float16`, `torch.bfloat16` | 3-dimension `[T, N, D]` |
| `global_gate_logits` | Tensor | Required | Value before the Sigmoid of the Global gate, `z_g`, with the same dtype as `global_attn`. | `torch.float16`, `torch.bfloat16` | 2-dimension `[T, N]` |
| `local_gate_logits` | Tensor | Required | Value before the Sigmoid of the Local gate, `z_l`, with the same shape as `global_gate_logits`. | `torch.float16`, `torch.bfloat16` | 2-dimension `[T, N]` |
| `dst_type` | int | Optional | Torch dtype encoding of the target quantization type. See the `dst_type Encoding Description` section below. Passing `None` is equivalent to `24` (`torch.float8_e4m3fn`). A value of the torch.dtype type is also supported. | - | - |
| `round_mode` | str | Optional | Rounding mode. FP8 supports only `"rint"`; FP4 supports `"rint"`, `"round"`, and `"floor"`. The default value is `"rint"`. | - | - |
| `scale_alg` | int | Optional | Scale computation method, where `1` is cuBLAS and `0` is OCP. FP4 supports only `0`. The default value is `1`. | - | - |
| `input_attn_layout` | str | Optional | Layout of the input `global_attn`/`local_attn`. Currently, only `"TND"` is supported. The default value is `"TND"`. | - | - |
| `dual_axis_flag` | bool | Optional | When `True`, dual-axis quantization is performed (both row and col results are output). When `False`, single-axis quantization is performed (only row-wise is output, and the col output is an empty tensor). The default value is `False`. | - | - |

### dst_type Encoding Description

| `dst_type` | Corresponding Type | Source | Type Sent to GE/ACL |
| --- | --- | --- | --- |
| `23` | `torch.float8_e5m2` | PyTorch native dtype int value | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2`(35) |
| `24` | `torch.float8_e4m3fn` | PyTorch native dtype int value | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN`(36) |
| `296` | `torch_npu.float4_e2m1fn_x2` | torch_npu extended dtype encoding | `DT_FLOAT4_E2M1` / `ACL_FLOAT4_E2M1`(40) |
| `297` | `torch_npu.float4_e1m2fn_x2` | torch_npu extended dtype encoding | `DT_FLOAT4_E1M2` / `ACL_FLOAT4_E1M2`(41) |

Note: `None` is normalized to `24` (`torch.float8_e4m3fn`). In the graph mode (TorchAir) path, `convert_cla_gate_quant` converts the torch dtype encodings in the preceding table to GE dtype attrs. In the ACLNN path, the corresponding `aclDataType` is converted and then the underlying API is called.

## Return Value

| Parameter | Parameter Type | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- |
| `row_data` | Tensor | Row-wise (K direction) quantization data `P_i`. | For FP8, `torch.float8_e5m2`/`torch.float8_e4m3fn`; for FP4, packed and stored in `torch.uint8` on the torch side (2 FP4 values occupy 1 byte). | For FP8, `[T, K]`; for FP4, `[T, K/2]` |
| `row_scale` | Tensor | E8M0 scale factor of each `[1,32]` group in the row-wise quantization. The factors are stored in pairs in the last dimension, with even pads filled with 0. | `torch.uint8` (raw E8M0 value) | `[T, ceil(K/64), 2]` |
| `col_data` | Tensor | Col-wise (T direction) quantization data `P_j`; an empty tensor when `dual_axis_flag=False`. | Same as `row_data` | Dual-axis: same as `row_data`; single-axis: `[0]` |
| `col_scale` | Tensor | E8M0 scale factor of each `[32,1]` group in the col-wise quantization, with even pads filled with 0; an empty tensor when `dual_axis_flag=False`. | `torch.uint8` (raw E8M0 value) | Dual-axis: `[ceil(T/64), K, 2]`; single-axis: `[0]` |

Here, `T = global_attn.shape[0]`, `N = global_attn.shape[1]`, `D = global_attn.shape[2]`, and `K = N × D`.

## Constraints

- This API supports single-operator mode and TorchAir graph mode.
- `global_attn`, `local_attn`, `global_gate_logits`, and `local_gate_logits` must be NPU tensors.
- `global_attn`/`local_attn` must be 3-dimensional tensors with identical shapes, in the form of `[T, N, D]`; `N ∈ [1,128]`, and `D ∈ {128, 256}`.
- `global_gate_logits`/`local_gate_logits` must be 2-dimensional tensors in the form of `[T, N]`, with the same dtype as `global_attn`/`local_attn`.
- When `dst_type` is FP4 (`296`/`297`), `K = N × D` must be divisible by 4, and `scale_alg` must be `0`.
- The FP8 output types (`23`/`24`) support only `round_mode="rint"`.
- When `dual_axis_flag=False`, `col_data`/`col_scale` are empty tensors and the underlying API does not access these outputs; the row outputs are bitwise identical to those of the dual-axis mode.
- `round_mode` must be one of `"rint"`, `"round"`, and `"floor"`; `scale_alg` must be `0` or `1`.
- `input_attn_layout` supports only `"TND"`.

## Deterministic/Batch Consistency

- Deterministic computation:
  - Deterministic computation is supported by default: the core partitioning, the in-core reduction order, and the quantization block division are fixed, so the same input produces the same output.

- Batch consistency:
  - Single-axis implements batch consistency by default. Dual-axis supports it by default when the T axis is a multiple of 64; otherwise, it is not supported.

## Call Notes

- Single-operator mode call (dual-axis FP8 quantization):

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  t, n, d = 8, 24, 256
  global_attn = torch.randn(t, n, d, dtype=torch.bfloat16).npu()
  local_attn = torch.randn(t, n, d, dtype=torch.bfloat16).npu()
  global_gate_logits = torch.randn(t, n, dtype=torch.bfloat16).npu()
  local_gate_logits = torch.randn(t, n, dtype=torch.bfloat16).npu()

  row_data, row_scale, col_data, col_scale = cann_ops_nn.cla_gate_quant(
      global_attn,
      local_attn,
      global_gate_logits,
      local_gate_logits,
      dst_type=24,          # torch.float8_e4m3fn
      round_mode="rint",
      scale_alg=1,
      input_attn_layout="TND",
      dual_axis_flag=True,
  )
  ```

- Single-axis FP4 quantization (`col_data`/`col_scale` are empty tensors):

  ```python
  row_data, row_scale, col_data, col_scale = cann_ops_nn.cla_gate_quant(
      global_attn,
      local_attn,
      global_gate_logits,
      local_gate_logits,
      dst_type=296,         # torch_npu.float4_e2m1fn_x2
      round_mode="rint",
      scale_alg=0,
      input_attn_layout="TND",
      dual_axis_flag=False,
  )
  ```

- Graph mode (TorchAir) call:

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn

  class Model(torch.nn.Module):
      def forward(self, global_attn, local_attn, global_gate_logits, local_gate_logits):
          row_data, row_scale, _, _ = cann_ops_nn.cla_gate_quant(
              global_attn,
              local_attn,
              global_gate_logits,
              local_gate_logits,
              dst_type=24,
              dual_axis_flag=False,
          )
          return row_data, row_scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  model(global_attn, local_attn, global_gate_logits, local_gate_logits)
  ```
