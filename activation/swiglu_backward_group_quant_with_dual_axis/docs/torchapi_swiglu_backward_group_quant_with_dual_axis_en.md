# swiglu_backward_group_quant_with_dual_axis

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

  `swiglu_backward_group_quant_with_dual_axis` is the PyTorch API of the fused operator. It completes the SwiGLU backward computation with optional Clamp and weight, and performs dynamic MX quantization along the last axis and the second-to-last axis. The underlying `aclnnSwigluBackwardGroupQuantWithDualAxis` API is encapsulated.

- Return values:

  - In non-group scenarios and group scenarios without `weight`, `y1`, `scale1`, `y2`, and `scale2` are returned.
  - In group scenarios where `weight` and `y_origin` are passed in pairs, `grad_weight` is additionally returned.

- Computation conventions:

  `x` has shape `[T, 2H]`, and `grad_y` has shape `[T, H]`. `group_index` uses the cumsum mode, indicating the cumulative row endpoints of each group.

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

|Parameter|Type|Required/Optional|Description|Data Type|Shape|
|:---|:---|:---|:---|:---|:---|
|`grad_y`|Tensor|Required|Backward gradient of the SwiGLU output.|`torch.float16`, `torch.bfloat16`|`[T, H]`|
|`x`|Tensor|Required|Forward input of SwiGLU, whose last dimension is split into two equal parts.|`torch.float16`, `torch.bfloat16`|`[T, 2H]`|
|`weight`|Tensor|Optional|Weight of each token. Supported only in group scenarios.|`torch.float16`, `torch.bfloat16`, `torch.float32`|`[T]`|
|`y_origin`|Tensor|Optional|Original value of the SwiGLU forward output. When passed in pairs with `weight`, it is used to compute `grad_weight`.|Same as `x`|`[T, H]`|
|`group_index`|Tensor|Optional|Cumulative row endpoints of groups, using the cumsum mode.|`torch.int64`|`[G]`|
|`clamp_limit`|float|Optional|Clamp threshold. The default value `-1.0` disables clamping.|—|—|
|`alpha`|float|Optional|Alpha coefficient in the SwiGLU backward computation. The default value is `1.0`.|—|—|
|`bias`|float|Optional|Bias coefficient in the SwiGLU backward computation. The default value is `0.0`.|—|—|
|`quant_mode`|int|Optional|Quantization mode. Currently, only `1` is supported.|—|—|
|`dst_type`|int|Optional|Target FP8 type. The default value is `36`.|—|—|

### dst_type Encoding

|`dst_type`|Corresponding Type|Output Tensor Data Type|
|:---:|:---|:---|
|`35`|FLOAT8_E5M2|`torch.float8_e5m2`|
|`36`|FLOAT8_E4M3FN|`torch.float8_e4m3fn`|

## Return Value

|Parameter|Type|Description|Data Type|Shape|
|:---|:---|:---|:---|:---|
|`y1`|Tensor|MX quantization result along the last axis.|`torch.float8_e4m3fn` or `torch.float8_e5m2`|Same as `x`|
|`scale1`|Tensor|E8M0 scaling factor along the last axis.|`torch.float8_e8m0fnu`|`[T, ceil(2H/64), 2]`|
|`y2`|Tensor|MX quantization result along the second-to-last axis.|`torch.float8_e4m3fn` or `torch.float8_e5m2`|Same as `x`|
|`scale2`|Tensor|E8M0 scaling factor along the second-to-last axis.|`torch.float8_e8m0fnu`|Non-group: `[ceil(T/64), 2H, 2]`. Group: `[floor(T/64)+G, 2H, 2]`|
|`grad_weight`|Tensor|Gradient of `weight`, returned only when both `weight` and `y_origin` are passed in.|Same as `weight`|`[T]`|

In non-group scenarios or group scenarios without `weight`, the first four tensors are returned. Only when both `weight` and `y_origin` are passed in is the fifth tensor returned.

## Constraints

- This API supports single-operator calling and TorchAir graph mode calling.
- `grad_y` and `x` must be NPU tensors and must be 2D `[T, H]` and `[T, 2H]`, respectively. The last dimension of `x` must be a multiple of 64.
- In non-group scenarios, do not pass `group_index`, `weight`, or `y_origin`. In group scenarios, `group_index` must be passed.
- `group_index` uses the cumsum mode. When `T>0`, it must be strictly increasing, and the last element must equal `T`.
- `weight` is supported only in group scenarios. `weight` and `y_origin` must be passed in or omitted together.
- `quant_mode` supports only `1`. `dst_type` supports only `35` and `36`.
- `clamp_limit` supports only `-1.0` or values greater than 0. `alpha` must be greater than 0.
- Non-contiguous tensors are supported. The operator prototype converts inputs to a contiguous layout.
- Undefined parameters such as `interleaved` and `dim` are not supported, and Batch consistency configuration is not supported.

## Deterministic Computation

Deterministic computation is supported by default.

## Calling Instructions

- Single-operator calling:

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

- Graph mode calling:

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
