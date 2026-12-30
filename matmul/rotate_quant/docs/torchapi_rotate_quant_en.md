# rotate_quant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:18:29.335Z pushedAt=2026-11-25T07:56:35.486Z nl=2 -->

## Applicable Products

<!-- npu="960" id11 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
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

## Function

Divides the last dimension of the input by length K. Multiplies each segment by the corresponding rotation matrix. Then quantizes the product. Returns the quantization result and the scale factor.

Let B=N/K. The b-th segment of the m-th row of the input is $X_{m,b}\in\mathbb{R}^{K}$. The rotation result is:

$$
Z_{m,b}=X_{m,b}R_b.
$$

When rotation is (K,K), all segments share the same rotation matrix. When it is (B,K,K), the b-th segment uses rotation[b]. In group mode, X is divided continuously along the M axis. The e-th group is $X_e$. The computation rule is:

$$
Z_{e,m,b}=X_{e,m,b}R_{e,b}.
$$

When rotation is (E,K,K), all segments in a group share rotation[e]. When it is (E,B,K,K), rotation[e,b] is used. The rotation results of each group form the output according to the original M-axis positions.

For the complete mathematical semantics, see [aclnnRotateQuant](aclnnRotateQuant.md) and [aclnnRotateQuantV2](aclnnRotateQuantV2.md).

## Prototype

```python
cann_ops_nn.rotate_quant(
x, rotation, *, alpha=None, dst_dtype=None, axis=-1, round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False, group_list=None, group_list_type=0)
    -> (Tensor y, Tensor scale)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Input tensor to be rotated and quantized. | torch.float16, torch.bfloat16 | (*, N) or (M, N) |
| rotation | Tensor | Required | Rotation matrix. The data type is the same as x. | torch.float16, torch.bfloat16 | (K, K) or (N/K, K, K) or (E, K, K) or (E, N/K, K, K) |
| alpha | Tensor | Optional | Clamp coefficient. Controls the clamp range of the rotation result. The default value is None, which means no clamp is performed. | torch.bfloat16 | (1,) |
| dst_dtype | int | Optional | Specifies the quantization target type. Supports torch.int8, torch.quint4x2, torch_npu.float4_e2m1fn_x2, torch.float8_e5m2, torch.float8_e4m3fn, and HIFLOAT4 (dst_dtype=298). The default value is None, which is handled as torch.int8. | - | - |
| axis | int | Optional | Quantization axis. Only supports -1 or x.dim()-1. The default value is -1. | - | - |
| round_mode | str | Optional | Rounding mode of the quantization result. Supports rint, round, and floor. The default value is rint. | - | - |
| scale_alg | int | Optional | Scale factor computation method. INT8/INT4 supports only 0; FP8 supports 0 and 1; FLOAT4_E2M1 supports 0 and 2; HIFLOAT4 supports 0 (mse_first, biased) and 1 (unbiased). The default value is 0. | - | - |
| dst_type_max | float | Optional | Maximum value of the quantization target type. When scale_alg is 2, the value range is [6, 12]. In other cases, only 0.0 is supported. The default value is 0.0. | - | - |
| transpose_y | bool | Optional | Whether to transpose the output y. Currently only supports False. The default value is False. | - | - |
| group_list | Tensor | Optional | Indicates the quantization group size distribution. E is the number of groups, satisfying 1≤E≤1024. The default value is None. | torch.int64 | (E,) |
| group_list_type | int | Optional | Group representation of group_list. 0 indicates cumulative row count (cumsum). 1 indicates row count per group (count). The default value is 0. | - | - |

## Return Values

| Output | Output Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Output quantization result. In the FP4/HIFLOAT4 scenario, torch.uint8 is used to carry the packed encoding. Each byte stores two FP4 values. To view the actual value, you need to unpack manually. In other scenarios, the data type is determined by dst_dtype. The data format supports ND. | torch.int8, torch.int32, torch.uint8, torch.float8_e5m2, torch.float8_e4m3fn | INT8: (M, N); INT4: (M, N/8); FP4/HIFLOAT4: (*, N/2); FP8: (*, N) |
| scale | Tensor | Required | Output scale factor. When dst_dtype is an MX type, the data type of scale is torch.float8_e8m0fnu, which corresponds to the underlying ACL FLOAT8_E8M0 type. When dst_dtype is INT8 or INT4, scale is a torch.float32 pertoken scale factor. When dst_dtype is HIFLOAT4, scale is of torch.float32 type, corresponding to the underlying ACL HIFLOAT4_SCALE type. | torch.float32, torch.float8_e8m0fnu | Pertoken quantization: (M,); MX quantization: (*, ceil(N/64), 2); HIFLOAT4 quantization: (*, ceil(N/64), 1) |

## Constraints

<!-- npu="960,950" id9 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
  - group_list supports passing in None.
  - When group_list is not None:
    - group_list_type must take a value from [0, 1].
    - The shape of group_list is (E,). E indicates the number of groups. E must be greater than or equal to 1 and less than or equal to 1024.
    - The values of group_list must satisfy the following conditions. Otherwise, whether the output meets expectations cannot be guaranteed:
      - When group_list_type is 0, group_list must be a non-negative monotonically non-decreasing sequence, representing the cumsum result (cumulative sum) of the size of each group after grouping. The last value must be less than or equal to the first dimension of the tensor in x.
      - When group_list_type is 1, group_list must be a non-negative sequence, representing the size of each group after grouping. The sum of the values must be less than or equal to the first dimension of the tensor in x.
  - When group_list is None, the shape of x is (*, N), with a dimension range of [1, 7]. The shape of rotation is (K, K) or (N/K, K, K), with a dimension range of [2, 3].
  - When group_list is not None, the shape of x is (M, N), limited to two dimensions. The shape of rotation is (E, K, K) or (E, N/K, K, K), with a dimension range of [3, 4].
  - K only supports taking 32, 64, 128, and 256.
  - The length (N) of the last dimension of x must be an integer multiple of K.
  - When dst_dtype is torch_npu.float4_e2m1fn_x2, the length of the last dimension of input x (N) must simultaneously be divisible by 2.
  - dst_dtype supports torch_npu.float4_e2m1fn_x2, torch.float8_e4m3fn, and torch.float8_e5m2.
  - The data types of x and rotation must be the same. They must simultaneously be torch.bfloat16 or torch.float16.
  - The lengths of the last two dimensions of rotation must be the same.
  - The shape of scale is (*, ceil(N/64), 2), with a supported dimension of 2-8. The returned Tensor data type is torch.float8_e8m0fnu, which corresponds to the underlying ACL FLOAT8_E8M0 type.
  - When dst_dtype is an FP4 type, to be compatible with Torch versions that do not provide a native FP4 type, y is returned as torch.uint8. Each byte packs two FP4 values. The shape is (*, N/2). To view the actual value, you need to unpack manually according to the FP4 encoding. When dst_dtype is an FP8 type, the data type of y is the corresponding torch.float8_e4m3fn or torch.float8_e5m2, and the shape is the same as x.
  - MX quantization requires the runtime environment to support native torch.float8_e8m0fnu, to guarantee that scale returns the E8M0 type. When it is not supported, the API reports an error.
  - alpha is an optional input. When it is not None, the shape is (1,), the data type is torch.bfloat16, and the valid value range is (0.0, 1.0). When None is passed in or the value is not within the valid range, no clamp is performed.
  - Currently, only -1 or D-1 is supported for axis, where D is the number of dimensions of the shape of x.
  - round_mode supports "rint", "round", and "floor". When None is passed in, the "rint" mode is used. When dst_dtype is an FP8 type, round_mode only supports "rint".
  - scale_alg supports values 0, 1, and 2. When dst_dtype is an FP8 type, only 0 and 1 are supported. When dst_dtype is torch_npu.float4_e2m1fn_x2, only 0 and 2 are supported; INT8/INT4 supports only 0.
  - dst_type_max: when scale_alg=2, dst_type_max must be within the range [6.0, 12.0]. In other scenarios, only 0.0 is supported.
  - transpose_y currently only supports False.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - group_list only supports passing in None.
  - The shape of x is (M, N), and the shape of rotation is (K, K).
  - The shape of rotation must be a square matrix (K, K).
  - The length (N) of the second dimension of x must be a multiple of K, and N must be divisible by 8.
  - When dst_dtype is torch.int8, the data type of y is torch.int8, and the shape is the same as x, which is (M, N).
  - When dst_dtype is torch.quint4x2, y is stored as torch.int32. Each element packs eight INT4 values. The shape is (M, N//8).
  - x and rotation must have the same data type.
  - The shape of scale is (M,). The returned Tensor data type is torch.float32, which corresponds to the underlying ACL FLOAT type, indicating a pertoken scale factor.
  - alpha is an optional input. The current version only supports passing in None.
  - axis currently supports only -1 or 1.
  <!-- npu="A3,910b" id7 -->
  - For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, round_mode currently only supports rint.
  <!-- end id7 -->
  - scale_alg currently only supports 0.
  - dst_type_max currently only supports 0.0.
  - transpose_y currently only supports False.
  - The value range of N is [128, 16000].
  - The value range of K is [16, 1024].
  - The shape of scale only supports one dimension.
<!-- end id10 -->
<!-- npu="950,A3,910b" id13 -->
- <term>Ascend 950PR&950DT products</term>, <term>Atlas A3 products</term>, and <term>Atlas A2 products</term>: HIFLOAT4 (dst_dtype=298) is not supported.
<!-- end id13 -->
<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>:
  - When dst_dtype is HIFLOAT4 (dst_dtype=298), K supports only 64, 128, and 256.
  - When dst_dtype is HIFLOAT4, the shape of scale is (*, ceil(N/64), 1), and the returned Tensor data type is torch.float32, corresponding to the underlying ACL HIFLOAT4_SCALE type.
  - When dst_dtype is HIFLOAT4, group_list must be in ND format.
  - When dst_dtype is HIFLOAT4, alpha must be None.
  - When dst_dtype is HIFLOAT4, round_mode supports only "rint".
  - When dst_dtype is HIFLOAT4, scale_alg supports 0 (mse_first, biased) and 1 (unbiased).
<!-- end id12 -->

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

Single-operator mode call (eager)

```python
import torch
import torch_npu
import cann_ops_nn

M, N, K = 640, 4096, 128
x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
rotation = torch.randn(N // K, K, K, dtype=x.dtype, device=x.device)
y, scale = cann_ops_nn.rotate_quant(x, rotation, dst_dtype=torch.float8_e4m3fn)
```

<!-- npu="960" id14 -->
- <term>Ascend 960DT products</term>: HIFLOAT4 unbiased quantization.

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  M, N, K = 640, 4096, 64
  x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
  rotation = torch.randn(K, K, dtype=x.dtype, device=x.device)
  y, scale = cann_ops_nn.rotate_quant(
      x, rotation, dst_dtype=298, scale_alg=1
  )
  # y: torch.uint8 [M, N/2], packed HIFLOAT4 values
  # scale: torch.float32 [M, N/64, 1], four-byte HIFLOAT4 scale encoding
  ```
<!-- end id14 -->

With optional inputs:

```python
import torch
import torch_npu
import cann_ops_nn

M, N, K, E = 640, 4096, 128, 4
x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
group_list = torch.tensor([160, 160, 160, 160], dtype=torch.int64, device=x.device)
group_cumsum = torch.tensor([160, 320, 480, 640], dtype=torch.int64, device=x.device)
alpha = torch.tensor([0.95], dtype=torch.bfloat16, device=x.device)

for rotation_shape in ((E, K, K), (E, N // K, K, K)):
    rotation = torch.randn(rotation_shape, dtype=x.dtype, device=x.device)
    y, scale = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_list, group_list_type=1,
    )

    # Only change the group table to cumsum expression, keeping the input, rotation, and quantization parameters consistent.
    y_cumsum, scale_cumsum = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_cumsum, group_list_type=0,
    )

```
