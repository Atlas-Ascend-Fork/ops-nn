# swiglu_group_quant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:45:25.631Z pushedAt=2026-11-25T07:56:35.207Z nl=2 -->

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

  The operator fuses SwiGLU with Block FP8, MX, static or dynamic HIFLOAT8, HIFLOAT4, or MX V2 quantization. With `scale_alg=1`, eager execution calls `aclnnSwigluGroupQuantV4` for both group formats. With `scale_alg=0`, it uses V3 for pairs, V2 for MX V2 and V1 for other cases.

- Calculation Process:

  1. Evenly split the last dimension of `x` into two parts `A` and `B`, and compute the SwiGLU result. When `quant_mode=5`, use `A * sigmoid(alpha * A) * (B + bias)`.
  2. When `weight` is not empty, multiplies the SwiGLU result by `weight` token by token to obtain the quantization input.
  3. Quantize the weighted result according to `quant_mode` and output `y` and `y_scale`.
  4. When `output_origin=True`, additionally return the pre-weighted SwiGLU result `y_origin`; otherwise, return a placeholder tensor of shape `[0]`.

## Prototype

```python
cann_ops_nn.swiglu_group_quant(
    x,
    weight=None,
    group_index=None,
    scale=None,
    *,
    dst_type=291,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=-1.0,
    dst_type_max=15.0,
    output_origin=False,
    alpha=1.0,
    bias=0.0,
    group_list_type=1,
    scale_alg=0,
) -> (Tensor, Tensor, Tensor)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | SwiGLU input. The last dimension is evenly split into two parts. Only 2 dimensions are supported for `quant_mode=5`, 2 to 7 for `quant_mode=1` or `quant_mode=4`, and 2 to 8 for other modes. | `torch.float16`, `torch.bfloat16` (extra support for `torch.float32` when quant_mode is 2/3) | 2-8 dimensions |
| `weight` | Tensor | Optional | Token-wise weight. If not empty, it is multiplied with the SwiGLU result, and the weighted result is used for quantization. The number of elements must equal the product of all dimensions of `x` except the last. | For quant_mode=5: `torch.float16`, `torch.bfloat16`, and `torch.float32`; for other modes: only `torch.float32` | 1-8 dimensions |
| `group_index` | Tensor | Optional | Number of tokens in each group. For the two-tuple format, only the second column count is read. The shape is `[G]` or `[E, 2]`. | `torch.int64` | 1 or 2 dimensions |
| `scale` | Tensor | Optional | Scale used in HIFLOAT8 static quantization. Used only when quant_mode is 2. | `torch.float32` | 1 dimension |
| `dst_type` | int | Optional | torch dtype encoding of the target quantization type. The default value is `291`. | - | - |
| `quant_mode` | int | Optional | Quantization mode. Value options: `0`, `1`, `2`, `3`, `4`, and `5`. `1` indicates the original MX formula, and `5` indicates the MX V2 formula. | - | - |
| `block_size` | int | Optional | Quantization block size. `0` indicates that the mode default value is used. | - | - |
| `round_scale` | bool | Optional | Whether the scale is rounded to a power of 2 in MX quantization. | - | - |
| `clamp_limit` | float | Optional | Clamping threshold before the SwiGLU computation. The default value `-1.0` indicates that clamping is disabled. | - | - |
| `dst_type_max` | float | Optional | Maximum finite value used to compute the scale in HIFLOAT8 dynamic quantization. | - | - |
| `output_origin` | bool | Optional | Whether to return the pre-weighted SwiGLU result. | - | - |
| `alpha` | float | Optional | Scaling factor of the Sigmoid input. Default: `1.0`. <ul><li>Mode 5 requires a finite positive number.</li><li>Modes 0/1/4 must use 1.0; modes 2/3 do not use this parameter.</li></ul> | - | - |
| `bias` | float | Optional | Addition bias of the second SwiGLU branch. Default: `0.0`. <ul><li>Mode 5 requires a finite number.</li><li>Modes 0/1/4 must use 0.0; modes 2/3 do not use this parameter.</li></ul> | - | - |
| `group_list_type` | int | Optional | `1` (default) uses a one-dimensional count list `[G]`. `2` requires passing in a `[group_id, count]` two-tuple of `[E, 2]`. | - | - |
| `scale_alg` | int | Optional | Algorithm used to select the level-2 and level-3 scale-halving thresholds of HIFLOAT4 (`quant_mode=4`) quantization. `0` (default) is mse_first (biased) with thresholds 4 and 2, which gives better MSE; recommended for PTQ inference. `1` is unbiased with thresholds 3.75 and 1.875; recommended for training. It must be `0` when `quant_mode` is not 4; otherwise an exception is raised. | - | - |

### quant_mode and dst_type

| `quant_mode` | Meaning | Supported `dst_type` values | torch dtype of `y` | torch dtype of `y_scale` |
| --- | --- | --- | --- | --- |
| `0` | Block FP8 | `23`/`291` indicates `float8_e5m2`; `24`/`292` indicates `float8_e4m3fn`. | `torch.float8_e5m2` or `torch.float8_e4m3fn` | `torch.float32` |
| `1` | MX FP8 | `23`, `24`, `291`, `292` | `torch.float8_e5m2` or `torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |
| `2` | HIFLOAT8 static quantization | `290` indicates HIFLOAT8. | `torch.uint8` | `torch.float32`, with shape `[0]` |
| `3` | HIFLOAT8 dynamic quantization |  `290` indicates HIFLOAT8. | `torch.uint8` | `torch.float32` |
| `4` | HIFLOAT4 | Ignored | `torch.uint8` (two values per byte) | `torch.float32` (raw scale bytes) |
| `5` | MX V2 FP8 | `23`, `24`, `291`, `292` | `torch.float8_e5m2` or `torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |

#### dst_type Encoding Description

| `dst_type` | Corresponding Type | Source | Type Delivered to GE/ACL | Applicable `quant_mode` |
| --- | --- | --- | --- | --- |
| `23` | `torch.float8_e5m2` | Native PyTorch dtype int value | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `0`, `1`, `5` |
| `24` | `torch.float8_e4m3fn` | Native PyTorch dtype int value | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `0`, `1`, `5` |
| `291` | `torch_npu.float8_e5m2`, same semantics as `torch.float8_e5m2` | torch_npu extension dtype encoding | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `0`, `1`, `5` |
| `292` | `torch_npu.float8_e4m3fn`, same semantics as `torch.float8_e4m3fn` | torch_npu extension dtype encoding | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `0`, `1`, `5` |
| `290` | `torch_npu.hifloat8` | torch_npu extension dtype encoding | `DT_HIFLOAT8` / `ACL_HIFLOAT8` | `2`, `3` |

Note: `quant_mode=2/3` indicates HIFLOAT8 mode, and the actual dispatch is `DT_HIFLOAT8`/`ACL_HIFLOAT8`. graph_convert converts the torch dtype encodings in the preceding table to GE dtype attrs. The ACLNN path converts the corresponding encodings to `aclDataType` and then calls the underlying API.

## Return Values

| Parameter | Type | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | Quantized output. The shape is `x.shape[:-1] + [D/4]` for HIFLOAT4, `x.shape[:-1] + [D/2]` for FP8 and HIFLOAT8. | See `quant_mode and dst_type` | 2-8 dimensions |
| `y_scale` | Tensor | Quantization scale output. The shape is `x.shape[:-1] + [ceil((D/2)/128)]` for `quant_mode=0`; `x.shape[:-1] + [ceil(ceil((D/2)/32)/2), 2]` for `quant_mode=1/5`; `[0]` for `quant_mode=2`; `[group_index.shape[0]]` or `[1]` for `quant_mode=3`, `x.shape[:-1] + [D/128, 1]` for `quant_mode=4`. | See `quant_mode and dst_type` | 1-8 dimensions |
| `y_origin` | Tensor | Pre-weighted SwiGLU result of weight or a placeholder Tensor. The shape is `x.shape[:-1] + [D/2]` when `output_origin=True`, otherwise `[0]`. | Same as `x` | 1-8 dimensions |

Where `D = x.shape[-1]`.

## Constraints

- This API can be called in single-operator mode and TorchAir graph mode.
- `x`, `weight`, `group_index`, and `scale` must all be NPU tensors; optional tensors can be `None`.
- The input rank is 2 for mode 5, 2–7 for modes 1 and 4, and 2–8 otherwise. For nonempty inputs, `D` must be a positive multiple of 256 for modes 0 and 4, a positive multiple of 64 for modes 1 and 5, and a positive even number for modes 2 and 3.
- `dst_type` supports the torch dtype encodings of FP8 and HIFLOAT8. For HIFLOAT4, keep the default value. For details, see `dst_type encoding description`.
- When `quant_mode=0`, only FP8 output is supported. `dst_type` supports `23`, `24`, `291`, and `292`. `block_size` supports `0` or `128`.
- When `quant_mode=1`, FP8 output is supported. `dst_type` supports `23`, `24`, `291`, and `292`. `block_size` supports `0` or `32`. `round_scale` must be `True`.
- When `quant_mode=5`, the MX V2 quantization formula is used, and only FP8 output is supported. `block_size` supports `0` or `32`, `round_scale` must be `True`, and `group_list_type=1` is required with `group_index` and `scale` being `None`.
- When `quant_mode=2`, HIFLOAT8 static quantization output is supported. `scale` is required. `dst_type`, `block_size`, and `round_scale` do not take effect, and the actual dispatch is HIFLOAT8.
- For `quant_mode=3`, HIFLOAT8 dynamic quantization output is supported. `scale` is not used, `dst_type`, `block_size`, and `round_scale` do not take effect, and the actual dispatch is HIFLOAT8.
<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: `quant_mode=4` requires an operator package that supports HIFLOAT4 and ignores `dst_type`, `block_size` and `round_scale`. Every 64 output values share one four-byte scale. Use `y_scale.view(torch.uint8)` to read the packed scale bytes. TorchAir graph execution also requires HIFLOAT4 and HIFLOAT4_SCALE dtype support.
<!-- end id8 -->
- When `quant_mode=3`, one scale is output per group, arranged in the row order of `group_index`. When `group_index` is not passed in, the shape of `y_scale` is `[1]`.
- If `clamp_limit` is not enabled, the default placeholder value `-1.0` is used. If enabled, it must be greater than 0. For `quant_mode=5`, it must also be a finite value.
- For all supported `quant_mode` values, the pre-weighted `y_origin` can be output by setting `output_origin=True`.
- The count in `group_index` must be greater than or equal to 0. `group_id` does not participate in the computation.
- Modes 0, 1, and 4 support empty `x`. Mode 5 supports empty `x` only when `x.shape[0]=0` and `D` is a positive multiple of 64. Modes 2 and 3 require nonempty inputs. An empty `weight` is allowed only when the token count is 0. If provided, `group_index` must be nonempty.
- The inputs `x` and `weight` support non-contiguous tensors. In single-operator mode, `group_index` with `group_list_type=2` also supports non-contiguous tensors. `group_index` with `group_list_type=1` and `scale` must be contiguous.

## Deterministic Computation

Deterministic computation is supported by default.

## Calling Instructions

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(8, 512, dtype=torch.float16).npu()
  y, y_scale, y_origin = torch.ops.cann_ops_nn.swiglu_group_quant(
      x,
      dst_type=291,
      quant_mode=0,
      block_size=128,
  )
  ```

- Call in graph mode (torchair):

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          y, y_scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant(
              x,
              dst_type=291,
              quant_mode=0,
              block_size=128,
          )
          return y, y_scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(8, 512, dtype=torch.float16).npu()
  y, y_scale = model(x)
  ```
