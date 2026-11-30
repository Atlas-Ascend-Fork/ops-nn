# swiglu_group_quant_with_dual_axis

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

  A fused operator that combines Clipped-SwiGLU activation, optional per-token `weight` multiplication, and MX FP8 quantization in **two directions**. Five results are returned in one call. The underlying `aclnnSwigluGroupQuantWithDualAxis` API is encapsulated.

- Computation process:

  1. Split the last dimension of `x` evenly into two parts: `A` and `B`. When `clamp_limit > 0`, set `A' = min(A, limit)` and `B' = clamp(B, -limit, limit)`. When `clamp_limit = -1.0`, set `A'=A` and `B'=B`. Compute the variant SwiGLU: `F = A' * sigmoid(alpha * A') * (B' + bias)`. When `alpha=1.0`, `bias=0.0`, and `clamp_limit=-1.0`, it degrades to the standard SwiGLU.
  2. Round the activation result back to `x.dtype`, denoted as `F_T = R_T(F)`. When `weight` is not empty, perform per-token weighting and round again: `u = R_T(F_T * weight[t])`. Otherwise, `u = F_T`.
  3. Quantize the first path along the last axis (-1 axis). Every 32 elements in each token row share one scale, producing `y1` and `mxscale1`.
  4. Quantize the second path along the row direction (-2 axis). When `group_index` is not empty, group by the group boundaries; every 32 rows and each column within a group share one scale. When `group_index` is empty, all rows are blocked as a whole. The outputs are `y2` and `mxscale2`.
  5. When `output_origin=True`, the activation `y_origin` before the `weight` multiplication is additionally returned. Otherwise, a placeholder tensor with shape `[0]` is returned.

> The quantized values of the first path are **byte-identical** to those of `swiglu_group_quant(..., quant_mode=5)` (both reuse the same MX kernel). Therefore, the first-path results of the training side (this API) and the inference side (single-axis `quant_mode=5`) are aligned.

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

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | SwiGLU input. The last dimension is split evenly into two parts: A and B. Non-contiguous tensors are supported. | `torch.float16`, `torch.bfloat16` | 2D `[T, 2H]`, where `2H >= 64` and divisible by 64 |
| `weight` | Tensor | Optional | Per-token weight. When not empty, it is multiplied by the activation result, and the weighted result is rounded back to the dtype of `x` before quantization. **Supported only in group scenarios.** Non-contiguous tensors are supported. | `torch.float16`, `torch.bfloat16`, `torch.float32` | 1D to 8D, with the number of elements equal to `T` |
| `group_index` | Tensor | Optional | **Cumulative group-end indices (cumsum semantics; each element value is a group-end row index).** It is used only for the group quantization of the second path and does not participate in output truncation. Elements must be non-negative and non-decreasing, and the last element must equal `T`. Adjacent equal values indicate an empty group. Not passing it indicates non-group. Non-contiguous tensors are supported. | `torch.int64` | 1D `[G]`, non-empty |
| `dst_type` | int | Optional | Target quantization type. Torch encodings: `291`=`float8_e5m2`, `292`=`float8_e4m3fn` (default `292`). The implementation is also compatible with the ACLNN/GE encodings `35`=`FLOAT8_E5M2` and `36`=`FLOAT8_E4M3FN`. | - | - |
| `quant_mode` | int | Optional | Quantization mode. **Supports only `1`** (dual-axis MX FP8). | - | - |
| `clamp_limit` | float | Optional | Clamp threshold of Clipped-SwiGLU. The default value `-1.0` disables clamping. When enabled, it must be a finite positive number. | - | - |
| `output_origin` | bool | Optional | Whether to return the activation `y_origin` before the `weight` multiplication. The default value is `False`. | - | - |
| `alpha` | float | Optional | Scaling coefficient of the Sigmoid input. The default value is `1.0`, and it must be a finite positive number. | - | - |
| `bias` | float | Optional | Bias of the linear branch. The default value is `0.0`, and it must be a finite number. | - | - |

### quant_mode and dst_type

This API supports only `quant_mode=1` (dual-axis MX FP8). The corresponding output types are as follows:

| `quant_mode` | Meaning | Supported `dst_type` Values | Torch dtype of `y1`/`y2` | Torch dtype of `mxscale1`/`mxscale2` |
| --- | --- | --- | --- | --- |
| `1` | Dual-axis MX FP8 | `35`, `36`, `291`, `292` | `torch.float8_e5m2` or `torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |

#### dst_type Encoding

| `dst_type` | Corresponding Type | Source | Type Dispatched to GE/ACL | Applicable `quant_mode` |
| --- | --- | --- | --- | --- |
| `291` | `torch_npu.float8_e5m2`, with the same semantics as `torch.float8_e5m2` | torch_npu extension dtype encoding | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `1` |
| `292` | `torch_npu.float8_e4m3fn`, with the same semantics as `torch.float8_e4m3fn` | torch_npu extension dtype encoding | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `1` |
| `35` | `torch_npu.float8_e5m2`, with the same semantics as `torch.float8_e5m2` | ACL/GE dtype encoding | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `1` |
| `36` | `torch_npu.float8_e4m3fn`, with the same semantics as `torch.float8_e4m3fn` | ACL/GE dtype encoding | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `1` |

Note: `291`/`292` are torch_npu extension dtype encodings, and `35`/`36` are ACLNN/GE dtype encodings. They have the same semantics and can be used interchangeably. Unlike the single-axis `swiglu_group_quant`, this API does not accept native PyTorch dtype encodings (`23`/`24`) and does not involve FP4 (`296`/`297`) or HiFloat8 (`290`) encodings. `graph_convert` converts the torch dtype encodings in the table above to the GE dtype attribute. In the ACLNN path, the corresponding encodings are converted to `aclDataType`, and the underlying API is called.

## Return Value

| Parameter | Type | Description | Data Type | Shape |
| --- | --- | --- | --- | --- |
| `y1` | Tensor | Quantization output of the first path (-1 axis). | Same as `dst_type` (`float8_e5m2` / `float8_e4m3fn`) | `[T, H]` |
| `mxscale1` | Tensor | Quantization scale of the first path. The last dimension stores at most two adjacent 32-element block scales. Unused padding positions do not guarantee valid values. | `torch.float8_e8m0fnu` | `[T, ceil(ceil(H/32)/2), 2]` |
| `y2` | Tensor | Quantization output of the second path (-2 axis). | Same as `dst_type` | `[T, H]` |
| `mxscale2` | Tensor | Quantization scale of the second path. In the last dimension, slot0/slot1 correspond to at most two adjacent 32-row block scales. In group scenarios, physical positions reserved for group boundaries may be included. Unused reserved slots do not guarantee valid values. | `torch.float8_e8m0fnu` | Group: `[floor(T/64) + G, H, 2]`. Non-group: `[ceil(T/64), H, 2]` |
| `y_origin` | Tensor | Activation before the `weight` multiplication (including the clamp/alpha/bias effects). | Same as `x` | `[T, H]` when `output_origin=True`. Otherwise, a `[0]` placeholder |

Here, `H = x.shape[-1] / 2` and `G = group_index.numel()`. Unused padding or reserved positions in `mxscale1`/`mxscale2` are not valid results, and callers should not rely on their content.

## Constraints

- This API supports single-operator calling and TorchAir graph mode calling.
- `x`, `weight`, and `group_index` must be NPU tensors. Optional tensors can be passed as `None`.
- `x` supports only 2D `[T, 2H]`, where `2H >= 64` and divisible by 64.
- `quant_mode` supports only `1`. `dst_type` supports the Torch encodings `291` (`float8_e5m2`) and `292` (`float8_e4m3fn`) and is compatible with the ACLNN/GE encodings `35` and `36`.
- `weight` is allowed only when `group_index` is provided, and the number of elements must equal `T`. Passing `weight` in non-group scenarios is rejected.
- The element values of `group_index` are validated during device execution. Illegal values (negative, decreasing, out-of-range, or a last element not equal to `T`) trigger a device execution exception. For asynchronous calls, the failure may be reported only at a subsequent `torch.npu.synchronize()`. After a failure, all outputs are unusable. The parameter validation stage checks only the dtype, number of dimensions, and number of elements. It does not guarantee that the element values are valid.
- `clamp_limit = -1.0` disables clamping. Otherwise, it must be a finite positive number. `alpha` must be a finite positive number, and `bias` must be finite.
- This API supports only forward computation and does not support autograd.
- Deterministic computation is supported by default.
- `x`, `weight`, and `group_index` all support non-contiguous tensors.

## Deterministic Computation

Deterministic computation is supported by default.

## Calling Instructions

- Single-operator calling:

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

- Group scenario (providing cumulative group-end indices and per-token weights):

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

- Graph mode (torchair) calling:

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
