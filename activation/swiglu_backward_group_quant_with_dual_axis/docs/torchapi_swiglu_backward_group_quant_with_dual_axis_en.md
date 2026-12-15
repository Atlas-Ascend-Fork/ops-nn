# swiglu_backward_group_quant_with_dual_axis

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:43:43.627Z pushedAt=2026-11-25T07:56:35.190Z nl=2 -->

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

  `swiglu_backward_group_quant_with_dual_axis` is a PyTorch API of the fused operator. It performs SwiGLU backward computation with optional Clamp and weight, and dynamic MX quantization along the last dimension and the second-to-last dimension. The underlying implementation is encapsulated as `aclnnSwigluBackwardGroupQuantWithDualAxis`.

- Return values:

  - In non-group use cases and group use cases without weight, `y1`, `scale1`, `y2`, and `scale2` are returned.
  - When `weight` and `y_origin` are passed in as a pair in the group use case, `grad_weight` is additionally returned.

- Calculation conventions:

  The shape of `x` is `[T, 2H]`, and the shape of `grad_y` is `[T, H]`. `group_index` adopts the cumsum mode, indicating the cumulative row end point of each group.

## Prototype

```python
cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(
    grad_y,
    x,
    *,
    weight=None,
    y_origin=None,
    group_index=None,
    clamp_limit=-1.0,
    alpha=1.0,
    bias=0.0,
    quant_mode=1,
    dst_type=36,
) -> List[torch.Tensor]
```

## Parameters

|Parameter|Type|Required/Optional|Description|Data Type|Dimension (Shape)|
|:---|:---|:---|:---|:---|:---|
|`grad_y`|Tensor|Required|Backward gradient of the SwiGLU output.|`torch.float16`, `torch.bfloat16`|`[T, H]`|
|`x`|Tensor|Required|Forward input of SwiGLU, with the last dimension evenly split into two parts.|`torch.float16`, `torch.bfloat16`|`[T, 2H]`|
|`weight`|Tensor|Optional|Weight of each token, only supported in the group use case.|`torch.float16`, `torch.bfloat16`, `torch.float32`|`[T]`|
|`y_origin`|Tensor|Optional|Original value of the SwiGLU forward output, used to compute `grad_weight` when passed in as a pair with `weight`.|Same as `x`|`[T, H]`|
|`group_index`|Tensor|Optional|Cumulative row end point of each group, adopting the cumsum mode.|`torch.int64`|`[G]`|
|`clamp_limit`|float|Optional|Clamp threshold. The default value `-1.0` indicates that Clamp is not enabled.|—|—|
|`alpha`|float|Optional|Alpha coefficient in the SwiGLU backward computation. The default value is `1.0`.|—|—|
|`bias`|float|Optional|Bias coefficient in the SwiGLU backward computation. The default value is `0.0`.|—|—|
|`quant_mode`|int|Optional|Quantization mode. Currently, only `1` is supported.|—|—|
|`dst_type`|int|Optional|Target FP8 type. The default value is `36`.|—|—|

### dst_type Encoding Description

|`dst_type`|Corresponding Type|Output Tensor Data Type|
|:---:|:---|:---|
|`35`|FLOAT8_E5M2|`torch.float8_e5m2`|
|`36`|FLOAT8_E4M3FN|`torch.float8_e4m3fn`|

## Return Values

|Parameter|Type|Description|Data Type|Dimension (Shape)|
|:---|:---|:---|:---|:---|
|`y1`|Tensor|MX quantization result along the last dimension.|`torch.float8_e4m3fn` or `torch.float8_e5m2`|Same as `x`|
|`scale1`|Tensor|E8M0 scale factor along the last dimension.|`torch.float8_e8m0fnu`|`[T, ceil(2H/64), 2]`|
|`y2`|Tensor|MX quantization result along the second-to-last dimension.|`torch.float8_e4m3fn` or `torch.float8_e5m2`|Same as `x`|
|`scale2`|Tensor|E8M0 scale factor along the second-to-last dimension.|`torch.float8_e8m0fnu`|`[ceil(T/64), 2H, 2]` for the non-group use case; `[floor(T/64)+G, 2H, 2]` for the group use case|
|`grad_weight`|Tensor|Gradient of `weight`, returned only when both `weight` and `y_origin` are passed in.|same as `weight`|`[T]`|

For the non-group use case or the group use case without `weight` passed in, the first four tensors are returned; the fifth tensor is returned only when `weight` and `y_origin` are passed in.

## Constraints

- This API can be called in single-operator mode and TorchAir graph mode.
- `grad_y` and `x` must be NPU tensors, and must be 2D with shapes `[T, H]` and `[T, 2H]` respectively. The last dimension of `x` must be a multiple of 64.
- For the non-group use case, do not pass in `group_index`, `weight`, or `y_origin`; for the group use case, `group_index` must be passed in.
- `group_index` uses cumsum mode. When `T>0`, it must be strictly increasing and its last element must equal `T`.
- `weight` is only supported in the group use case. `weight` and `y_origin` must be passed in together or not passed in at all.
- `quant_mode` only supports `1`. `dst_type` only supports `35` and `36`.
- `clamp_limit` only supports `-1.0` or a value greater than 0. `alpha` must be greater than 0.
- Non-contiguous tensors are supported. The operator prototype converts the input to a contiguous layout.
- Undefined parameters such as `interleaved` and `dim` are not supported. Neither is the Batch consistency configuration.

## Deterministic Computation

A deterministic computation is supported by default.

## Calling Instructions

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  torch.npu.set_device(0)
  grad_y = torch.randn(10240, 3072, dtype=torch.float16).npu()
  x = torch.randn(10240, 6144, dtype=torch.float16).npu()
  group_index = torch.tensor([2560, 5120, 7680, 10240], dtype=torch.int64).npu()
  weight = torch.randn(10240, dtype=torch.float32).npu()
  y_origin = torch.randn_like(grad_y)

  y1, scale1, y2, scale2, grad_weight = torch.ops.cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(
      grad_y,
      x,
      weight=weight,
      y_origin=y_origin,
      group_index=group_index,
      clamp_limit=7.0,
      alpha=1.0,
      bias=0.0,
      quant_mode=1,
      dst_type=36,
  )
  ```

- Graph mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, grad_y, x):
          return torch.ops.cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(grad_y, x, quant_mode=1, dst_type=36)

  torch.npu.set_device(0)
  model = torch.compile(
      Model().npu(),
      backend="npugraph_ex",
      dynamic=False,
      fullgraph=True,
      options={"force_eager": True},
  )
  grad_y = torch.randn(128, 32, dtype=torch.float16).npu()
  x = torch.randn(128, 64, dtype=torch.float16).npu()
  y1, scale1, y2, scale2 = model(grad_y, x)
  ```
