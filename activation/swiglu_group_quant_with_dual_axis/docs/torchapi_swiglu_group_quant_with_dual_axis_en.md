# swiglu_group_quant_with_dual_axis

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:45:38.262Z pushedAt=2026-11-25T07:56:35.210Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description:

  Fuses Clipped-SwiGLU activation, optional per-token `weight` multiplication, and MX FP8 quantization in **both directions**,
  returning five outputs in a single call. The underlying implementation encapsulates `aclnnSwigluGroupQuantWithDualAxis`.

- Calculation Process:

  1. Evenly split the last dimension of `x` into the front half `A` and the back half `B`. When `clamp_limit > 0`, set
     `A' = min(A, limit)` and `B' = clamp(B, -limit, limit)`; when `clamp_limit = -1.0`, set `A'=A` and `B'=B`.
     Compute the SwiGLU variant: `F = A' * sigmoid(alpha * A') * (B' + bias)`.
     When `alpha=1.0`, `bias=0.0`, and `clamp_limit=-1.0`, it reduces to the standard SwiGLU.
  2. The activation result is first rounded back to `x.dtype`, denoted as `F_T = R_T(F)`. When `weight` is not empty, apply per-token weighting and round again:
     `u = R_T(F_T * weight[t])`; otherwise, `u = F_T`.
  3. The first output is quantized along the last dimension (axis -1): every 32 elements within each token row share one scale, producing `y1` and `mxscale1`.
  4. The second output is quantized along the row direction (axis -2): when `group_index` is not empty, quantization follows group boundaries; within each group, every 32 rows and every column share one scale;
     when `group_index` is empty, all rows are grouped into blocks, producing `y2` and `mxscale2`.
  5. When `output_origin=True`, the activation `y_origin` before weight multiplication is also returned; otherwise, a placeholder tensor with shape `[0]` is returned.

> The quantized values of the first output are **byte-for-byte consistent** with those of `swiglu_group_quant(..., quant_mode=5)` (both reuse the same MX kernel),
> so the first-output results of the training side (this API) and the inference side (single-axis `quant_mode=5`) are aligned.

## Prototype

```python
cann_ops_nn.swiglu_group_quant_with_dual_axis(
    x,
    weight=None,
    group_index=None,
    *,
    dst_type=292,
    quant_mode=1,
    clamp_limit=-1.0,
    output_origin=False,
    alpha=1.0,
    bias=0.0,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | SwiGLU input. The last dimension is evenly split into the front half A and the back half B. Non-contiguous tensors are supported. | `torch.float16`, `torch.bfloat16` | 2 dimensions `[T, 2H]`, `2H >= 64` and divisible by 64 |
| `weight` | Tensor | Optional | Per-token weight. When not empty, it is multiplied onto the activation result; after weighting, the result is rounded back to the dtype of `x` before quantization. **Supported only in the group use case**. Non-contiguous tensors are supported. | `torch.float16`, `torch.bfloat16`, `torch.float32` | 1-8 dimensions, with the number of elements equal to `T` |
| `group_index` | Tensor | Optional | **Cumulative group-end indices (cumsum semantics; each element value is the row index of a group end)**. Used only for the grouped quantization of the second path, not for output truncation. Elements are non-negative and non-decreasing, and the last element equals `T`; adjacent equal elements indicate empty groups. If not provided, the non-group mode is used. Non-contiguous tensors are supported. | `torch.int64` | 1 dimension `[G]`, non-empty |
| `dst_type` | int | Optional | Target quantization type. Torch encoding: `291`=`float8_e5m2`, `292`=`float8_e4m3fn` (default `292`); the implementation is also compatible with ACLNN/GE encodings `35`=`FLOAT8_E5M2` and `36`=`FLOAT8_E4M3FN`. | - | - |
| `quant_mode` | int | Optional | Quantization mode. **Only `1` is supported** (dual-axis MX FP8). | - | - |
| `clamp_limit` | float | Optional | Clamp threshold for Clipped-SwiGLU. Default `-1.0` indicates disabled; when enabled, the value must be a finite positive number. | - | - |
| `output_origin` | bool | Optional | Whether to return the activation `y_origin` before weight multiplication. Default `False`. | - | - |
| `alpha` | float | Optional | Scaling factor for the Sigmoid input. Default `1.0`; must be a finite positive number. | - | - |
| `bias` | float | Optional | Bias for the linear branch. Default `0.0`; must be a finite number. | - | - |

### quant_mode and dst_type

This API supports only `quant_mode=1` (dual-axis MX FP8). The corresponding output types are as follows:

| `quant_mode` | Meaning | Supported `dst_type` values | torch dtype of `y1`/`y2` | torch dtype of `mxscale1`/`mxscale2` |
| --- | --- | --- | --- | --- |
| `1` | Dual-axis MX FP8 | `35`, `36`, `291`, `292` | `torch.float8_e5m2` or `torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |

#### dst_type Encoding Description

| `dst_type` | Corresponding Type | Source | Type Delivered to GE/ACL | Applicable `quant_mode` |
| --- | --- | --- | --- | --- |
| `291` | `torch_npu.float8_e5m2`, same semantics as `torch.float8_e5m2` | torch_npu extension dtype encoding | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `1` |
| `292` | `torch_npu.float8_e4m3fn`, same semantics as `torch.float8_e4m3fn` | torch_npu extension dtype encoding | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `1` |
| `35` | `torch_npu.float8_e5m2`, same semantics as `torch.float8_e5m2` | ACL/GE dtype encoding | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `1` |
| `36` | `torch_npu.float8_e4m3fn`, same semantics as `torch.float8_e4m3fn` | ACL/GE dtype encoding | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `1` |

Note: `291`/`292` are torch_npu extension dtype encodings, and `35`/`36` are ACLNN/GE dtype encodings. They are semantically consistent and interchangeable. Unlike single-axis `swiglu_group_quant`, this API does not accept PyTorch native dtype encodings (`23`/`24`), and does not involve FP4 (`296`/`297`) or HiFloat8 (`290`) encodings. graph_convert converts the torch dtype encodings in the preceding table to GE dtype attrs, and the ACLNN path converts the corresponding encodings to `aclDataType` before calling the underlying API.

## Return Values

| Parameter | Type | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- |
| `y1` | Tensor | Quantization output of the first path (-1 axis). | Consistent with `dst_type` (`float8_e5m2` / `float8_e4m3fn`) | `[T, H]` |
| `mxscale1` | Tensor | Quantization scale of the first path. The last dimension holds at most two adjacent 32-element block scales. Unused padding positions are not guaranteed to be valid values. | `torch.float8_e8m0fnu` | `[T, ceil(ceil(H/32)/2), 2]` |
| `y2` | Tensor | Quantization output of the second path (-2 axis). | Consistent with `dst_type` | `[T, H]` |
| `mxscale2` | Tensor | Quantization scale of the second path. Slot0/slot1 of the last dimension correspond to at most two adjacent 32-row block scales. In the group scenario, physical positions reserved for group boundaries may be present; unused reserved slots are not guaranteed to be valid values. | `torch.float8_e8m0fnu` | group: `[floor(T/64) + G, H, 2]`; non-group: `[ceil(T/64), H, 2]` |
| `y_origin` | Tensor | Activation before multiplying by weight (including the clamp/alpha/bias effects). | Same as `x` | `[T, H]` when `output_origin=True`, `[0]` placeholder otherwise |

where `H = x.shape[-1] / 2` and `G = group_index.numel()`. Unused padding or reserved positions in `mxscale1`/`mxscale2` are not part of the valid results. Callers should not rely on their contents.

## Constraints

- This API can be called in single-operator mode and TorchAir graph mode.
- `x`, `weight`, and `group_index` must be NPU Tensors; optional Tensors can be set to `None`.
- `x` only supports 2D `[T, 2H]`, where `2H >= 64` and is evenly divisible by 64.
- `quant_mode` supports only `1`; `dst_type` supports Torch encodings `291` (`float8_e5m2`) and `292` (`float8_e4m3fn`), and is compatible with ACLNN/GE encodings `35` and `36`.
- `weight` is allowed only when `group_index` is provided; the number of elements must equal `T`. Passing `weight` in the non-group use case will be rejected.
- Element values of `group_index` are validated during device execution: invalid values (negative, decreasing, out-of-bounds, or the last element not equal to `T`)
  trigger a device execution exception; an asynchronous call may report the failure only at a subsequent `torch.npu.synchronize()`;
  all outputs are unusable after the failure. The parameter validation phase checks only the data type, dimension count, and element count, and does not guarantee valid element values.
- `clamp_limit = -1.0` disables Clamp; otherwise, it must be a finite positive number. `alpha` must be a finite positive number, and `bias` must be finite.
- This API supports forward computation only; autograd is not supported.
- Supports deterministic computation by default.
- `x`, `weight`, and `group_index` all support non-contiguous tensor.

## Deterministic Computation

Supports deterministic computation by default.

## Calling Instructions

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  x = torch.randn(8, 512, dtype=torch.float16).npu()
  y1, mx_scale1, y2, mx_scale2, y_origin = cann_ops_nn.swiglu_group_quant_with_dual_axis(
      x,
      dst_type=292,
      clamp_limit=7.0,
      alpha=1.702,
      bias=1.0,
      output_origin=True,
  )
  ```

- group use case (provides cumulative group end indices and per-token weights):

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  x = torch.randn(128, 768, dtype=torch.bfloat16).npu()
  group_index = torch.tensor([32, 64, 96, 128], dtype=torch.int64).npu()
  weight = torch.rand(128, dtype=torch.float32).npu()

  y1, mx_scale1, y2, mx_scale2, y_origin = cann_ops_nn.swiglu_group_quant_with_dual_axis(
      x,
      weight=weight,
      group_index=group_index,
      dst_type=292,
      clamp_limit=7.0,
      alpha=1.702,
      bias=1.0,
  )
  ```

- Call in graph mode (torchair):

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn

  class Model(torch.nn.Module):
      def forward(self, x, group_index):
          y1, mx_scale1, y2, mx_scale2, _ = cann_ops_nn.swiglu_group_quant_with_dual_axis(
              x,
              group_index=group_index,
              dst_type=292,
              clamp_limit=7.0,
              alpha=1.702,
              bias=1.0,
          )
          return y1, mx_scale1, y2, mx_scale2

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(128, 768, dtype=torch.bfloat16).npu()
  group_index = torch.tensor([32, 64, 96, 128], dtype=torch.int64).npu()
  y1, mx_scale1, y2, mx_scale2 = model(x, group_index)
  ```
