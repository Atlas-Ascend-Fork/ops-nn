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

- API functions:

  A fused operator that merges the two head-wise weighted gates of CLA (Cross-Layer Attention) and performs dual-axis dynamic block quantization. It is registered through the Torch Extension mechanism and encapsulates the underlying `aclnnClaGateQuant` API. The Attention outputs of the Global/CLA branch and the Local/SWA branch are each gated by Sigmoid and merged with weights. The merged result is then reshaped to `[T, K]` (`K = N × D`), and block-based dynamic quantization is performed along the K axis (`[1,32]` block, row-wise) and the T axis (`[32,1]` block, col-wise), producing low-precision FP8/FP4 tensors and the corresponding E8M0 scaling factors.

- Computation process:

  1. Two head-wise Sigmoid gates: `s_g = sigmoid(global_gate_logits)` and `s_l = sigmoid(local_gate_logits)`.
  2. Gate merging: `merged = s_g * global_attn + s_l * local_attn`.
  3. Logical matrix before quantization: `X = reshape(merged, [T, K])`, where `K = N × D`.
  4. Row-wise quantization (K axis, `[1,32]` block) produces `row_data` and `row_scale`.
  5. When `dual_axis_flag=True`, col-wise quantization (T axis, `[32,1]` block) additionally produces `col_data` and `col_scale`. When `dual_axis_flag=False`, `col_data`/`col_scale` return empty tensors.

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

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `global_attn` | Tensor | Required | Attention output `O_g` of the Global/CLA branch. | `torch.float16`, `torch.bfloat16` | 3D `[T, N, D]` |
| `local_attn` | Tensor | Required | Attention output `O_l` of the Local/SWA branch. Its shape is the same as that of `global_attn`. | `torch.float16`, `torch.bfloat16` | 3D `[T, N, D]` |
| `global_gate_logits` | Tensor | Required | Pre-Sigmoid value `z_g` of the global gate. Its dtype is the same as that of `global_attn`. | `torch.float16`, `torch.bfloat16` | 2D `[T, N]` |
| `local_gate_logits` | Tensor | Required | Pre-Sigmoid value `z_l` of the local gate. Its shape is the same as that of `global_gate_logits`. | `torch.float16`, `torch.bfloat16` | 2D `[T, N]` |
| `dst_type` | int | Optional | Torch dtype encoding of the target quantization type. For details, see `dst_type encoding` below. Passing `None` is equivalent to `24` (`torch.float8_e4m3fn`). A `torch.dtype` type is also accepted. | - | - |
| `round_mode` | str | Optional | Rounding mode. FP8 supports only `"rint"`. FP4 supports `"rint"`, `"round"`, and `"floor"`. The default value is `"rint"`. | - | - |
| `scale_alg` | int | Optional | Scale computation method. `1` indicates cuBLAS, and `0` indicates OCP. FP4 supports only `0`. The default value is `1`. | - | - |
| `input_attn_layout` | str | Optional | Layout format of the input `global_attn`/`local_attn`. Currently, only `"TND"` is supported. The default value is `"TND"`. | - | - |
| `dual_axis_flag` | bool | Optional | `True` indicates dual-axis quantization (both row and col results are output). `False` indicates single-axis quantization (only row-wise output, with col outputs as empty tensors). The default value is `False`. | - | - |

### dst_type Encoding

| `dst_type` | Corresponding Type | Source | Type Dispatched to GE/ACL |
| --- | --- | --- | --- |
| `23` | `torch.float8_e5m2` | Native PyTorch dtype int value | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2`(35) |
| `24` | `torch.float8_e4m3fn` | Native PyTorch dtype int value | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN`(36) |
| `296` | `torch_npu.float4_e2m1fn_x2` | torch_npu extension dtype encoding | `DT_FLOAT4_E2M1` / `ACL_FLOAT4_E2M1`(40) |
| `297` | `torch_npu.float4_e1m2fn_x2` | torch_npu extension dtype encoding | `DT_FLOAT4_E1M2` / `ACL_FLOAT4_E1M2`(41) |

Note: `None` is normalized to `24` (`torch.float8_e4m3fn`). In graph mode (TorchAir), `convert_cla_gate_quant` converts the torch dtype encodings in the table above to the GE dtype attribute. In the ACLNN path, the encodings are converted to the corresponding `aclDataType`, and the underlying API is called.

## Return Value

| Parameter | Type | Description | Data Type | Shape |
| --- | --- | --- | --- | --- |
| `row_data` | Tensor | Row-wise (K axis) quantized data `P_i`. | For FP8: `torch.float8_e5m2`/`torch.float8_e4m3fn`. For FP4: packed and stored as `torch.uint8` on the torch side (two FP4 values occupy one byte). | For FP8: `[T, K]`. For FP4: `[T, K/2]` |
| `row_scale` | Tensor | E8M0 scaling factor of each row-wise `[1,32]` group. Values are stored in pairs in the last dimension, with even padding set to 0. | `torch.uint8` (original E8M0 value) | `[T, ceil(K/64), 2]` |
| `col_data` | Tensor | Col-wise (T axis) quantized data `P_j`. It is an empty tensor when `dual_axis_flag=False`. | Same as `row_data` | Dual-axis: same as `row_data`. Single-axis: `[0]` |
| `col_scale` | Tensor | E8M0 scaling factor of each col-wise `[32,1]` group, with even padding set to 0. It is an empty tensor when `dual_axis_flag=False`. | `torch.uint8` (original E8M0 value) | Dual-axis: `[ceil(T/64), K, 2]`. Single-axis: `[0]` |

Here, `T = global_attn.shape[0]`, `N = global_attn.shape[1]`, `D = global_attn.shape[2]`, and `K = N × D`.

## Constraints

- This API supports single-operator calling and TorchAir graph mode calling.
- `global_attn`, `local_attn`, `global_gate_logits`, and `local_gate_logits` must be NPU tensors.
- `global_attn`/`local_attn` must be 3D tensors with the same shape `[T, N, D]`, where `N ∈ [1,128]` and `D ∈ {128, 256}`.
- `global_gate_logits`/`local_gate_logits` must be 2D tensors `[T, N]` with the same dtype as `global_attn`/`local_attn`.
- When `dst_type` is FP4 (`296`/`297`), `K = N × D` must be divisible by 4, and `scale_alg` must be `0`.
- FP8 output types (`23`/`24`) support only `round_mode="rint"`.
- When `dual_axis_flag=False`, `col_data`/`col_scale` are empty tensors, and the underlying API does not access these outputs. The row output is bit-identical to that in dual-axis mode.
- `round_mode` must be one of `"rint"`, `"round"`, and `"floor"`. `scale_alg` must be `0` or `1`.
- `input_attn_layout` supports only `"TND"`.

## Determinism/Batch Consistency

- Deterministic computation:
  - Deterministic computation is supported by default. The core splitting scheme, intra-core reduction order, and quantization block division are fixed. The same input produces the same output.

- Batch consistency:
  - Single-axis mode supports the default batch consistency implementation. Dual-axis mode supports it by default only when the T axis is a multiple of 64. Otherwise, it is not supported.

## Calling Instructions

- Single-operator calling (dual-axis FP8 quantization):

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

- Graph mode (TorchAir) calling:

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
