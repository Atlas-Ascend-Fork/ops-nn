# dynamic_block_quant

## Product Support

<!-- npu="960" id7 -->

- <term>Ascend 960DT products</term>: Supported

<!-- end id7 -->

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

- Function: Performs MX quantization on the input by using the data block (32\*32) as the basic block. One quantization parameter scale is computed per basic block and broadcast as two E8M0 outputs along the -1 axis (scale1) and -2 axis (scale2). Each element in the block is divided by scale and converted to dst_type according to round_mode to obtain the quantization result y.
- Formulas: The same as those in [aclnnDynamicBlockMxQuant](./aclnnDynamicBlockMxQuant_en.md) and [aclnnDynamicBlockMxQuantV2](./aclnnDynamicBlockMxQuantV2_en.md) (scale_alg=0 is the OCP exponent algorithm, scale_alg=1 is the cuBLAS ceil algorithm, and scale_alg=2 is Dynamic Dtype Range).
- API versions: This torch extension API uses a single schema to cover both ACLNN APIs. When `max_low_bound` is **not** passed, `aclnnDynamicBlockMxQuant` (V1, compatible with earlier CANN versions) is called. When `max_low_bound` **is** passed, `aclnnDynamicBlockMxQuantV2` is called.

## Prototype

```python
cann_ops_nn.dynamic_block_quant(
    x,
    quant_mode=0,
    *,
    round_mode='rint',
    dst_type=296,
    scale_alg=0,
    dst_type_max=0.0,
    max_low_bound=None
) -> Tuple[Tensor, Tensor, Tensor]
```

## Parameters

| Parameter | Type | Optional/Required | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | Input data to be quantized. When `dst_type` is FLOAT4, the last dimension must be even. | float16, bfloat16, float32 | 2-D or 3-D |
| `quant_mode` | int | Optional | Quantization type; currently only 0 (DynamicBlockMxQuant, MX quantization) is supported. Default: 0. | - | - |
| `round_mode` | str | Optional | Rounding mode for element conversion. `'rint'`, `'round'`, and `'floor'` are supported. When `dst_type` is FP8, only `'rint'` is supported. Default: `'rint'`. | - | - |
| `dst_type` | int | Optional | Data type of y (torch_npu dtype enum): 291=FLOAT8_E5M2, 292=FLOAT8_E4M3FN, 296=FLOAT4_E2M1, 297=FLOAT4_E1M2. Default: `296`. | - | - |
| `scale_alg` | int | Optional | Scale computation method: 0=OCP Microscaling Formats (Mx) Specification, 1=cuBLAS ceil (FP8 only), 2=Dynamic Dtype Range (FLOAT4_E2M1 only). Default: `0`. | - | - |
| `dst_type_max` | float | Optional | Maximum value of the target data type `Amax(DType)`. It takes effect only when `scale_alg=2`. The value can be `0.0` (use the maximum value of the target type) or within `[6.0, 12.0]`. Default: `0.0`. | - | - |
| `max_low_bound` | float | Optional | Lower bound for the maximum absolute value in a block. It can be passed only when `scale_alg=1` and must be a non-negative finite number. `Amax = max(Amax, max_low_bound)`. Blocks whose elements are all zero are not clamped. If it is **not** passed (default None), ACLNN V1 is used. If it **is** passed, ACLNN V2 is used. | - | - |

## Return Values

| Parameter | Type | Optional/Required | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | Required | Quantization result. FLOAT4 output is carried by uint8 (two elements per byte, and the last dimension is halved). FP8 output has the same shape as the input x. | float4_e2m1/float4_e1m2 (carried by uint8), float8_e5m2, float8_e4m3fn | FLOAT4: `x.shape[:-1] + [N // 2]`; FP8: the same as x |
| `scale1` | Tensor | Required | Quantization scale of each 32-element block along the -1 axis, stored in pairs (the last dimension is fixed to 2). | float8_e8m0fnu | `(..., ceil(ceil(N / 32) / 2), 2)` |
| `scale2` | Tensor | Required | Quantization scale of each 32-element block along the -2 axis, stored in pairs (the last dimension is fixed to 2). | float8_e8m0fnu | `(..., ceil(ceil(M / 32) / 2), N, 2)` |

## Constraints

- This API is supported in inference scenarios.
- Execution modes: eager (direct single-operator invocation) and TorchAir graph mode (see the converter in `torch_extension/cann_ops_nn/ops/quant/dynamic_block_quant/graph_convert_dynamic_block_quant.py`).
- `x` must be 2-D or 3-D. The dtype can be float16, bfloat16, or float32. When `dst_type` is FLOAT4, the last dimension must be even. Empty tensors are not supported.
- When `scale_alg=1`, `dst_type` must be FLOAT8_E5M2 or FLOAT8_E4M3FN. When `scale_alg=2`, `dst_type` must be FLOAT4_E2M1.
- `dst_type_max` must be finite and must be `0.0` or within `[6.0, 12.0]`. When `scale_alg` is not 2, it must be `0.0`.
- `max_low_bound` can be passed only when `scale_alg=1`. Passing it uses ACLNN V2. `max_low_bound=0.0` has the same numerical behavior as not passing it, but not passing it uses ACLNN V1.

## Deterministic Computation

- Deterministic computation is supported by default.

## Examples

- Single-operator mode:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  M, N = 128, 256
  x = torch.randn(M, N, dtype=torch.bfloat16).npu()

  # ACLNN V1 (max_low_bound not passed): OCP algorithm with FLOAT4_E2M1 output
  y, scale1, scale2 = cann_ops_nn.dynamic_block_quant(x, dst_type=296, scale_alg=0)
  print(y.shape, scale1.shape, scale2.shape)  # torch.Size([128, 128]) torch.Size([128, 4, 2]) torch.Size([2, 256, 2])

  # ACLNN V2 (max_low_bound passed): cuBLAS ceil with FP8 output and lower-bound clamping
  y, scale1, scale2 = cann_ops_nn.dynamic_block_quant(
      x, dst_type=292, scale_alg=1, max_low_bound=0.5)
  print(y.shape, y.dtype)  # torch.Size([128, 256]) torch.float8_e4m3fn
  ```

- TorchAir graph mode:

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn

  class Model(torch.nn.Module):
      def forward(self, x):
          return cann_ops_nn.dynamic_block_quant(
              x, dst_type=292, scale_alg=1, max_low_bound=0.5)

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(128, 256, dtype=torch.bfloat16).npu()
  y, scale1, scale2 = model(x)
  ```
