# rotate_quant

## Applicable Products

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

## Description

The last dimension of the input is divided into segments of length K. Each segment is multiplied by the corresponding rotation matrix, and the products are quantized. The quantized result and the scaling factors are returned.

Let B=N/K, and let the b-th segment of the m-th input row be $X_{m,b}\in\mathbb{R}^{K}$. The rotation result is:

$$
Z_{m,b}=X_{m,b}R_b.
$$

When rotation is (K,K), all segments share the same rotation matrix. When it is (B,K,K), the b-th segment uses rotation[b]. In group mode, X is divided continuously along the M axis, and the e-th group is $X_e$. The computation rule is:

$$
Z_{e,m,b}=X_{e,m,b}R_{e,b}.
$$

When rotation is (E,K,K), all segments within a group share rotation[e]. When it is (E,B,K,K), rotation[e,b] is used. The rotation results of all groups form the output at their original M-axis positions.

For the complete mathematical semantics, see [aclnnRotateQuant](aclnnRotateQuant_en.md) and [aclnnRotateQuantV2](aclnnRotateQuantV2.md).

## Prototype

```python
cann_ops_nn.rotate_quant(
x, rotation, *, alpha=None, dst_dtype=None, axis=-1, round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False, group_list=None, group_list_type=0)
    -> (Tensor y, Tensor scale)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Input tensor to be rotated and quantized. | torch.float16, torch.bfloat16 | (*, N) or (M, N) |
| rotation | Tensor | Required | Rotation matrix, with the same data type as x. | torch.float16, torch.bfloat16 | (K, K) or (N/K, K, K) or (E, K, K) or (E, N/K, K, K) |
| alpha | Tensor | Optional | Clipping coefficient, used to control the clamp range of the rotation result. The default value None indicates that clamping is not performed. | torch.bfloat16 | (1,) |
| dst_dtype | int | Optional | Target quantization type. Supports torch.int8, torch.quint4x2, torch_npu.float4_e2m1fn_x2, torch.float8_e5m2, and torch.float8_e4m3fn. The default value None indicates torch.int8. | - | - |
| axis | int | Optional | Quantization axis. Supports only -1 or x.dim()-1. The default value is -1. | - | - |
| round_mode | str | Optional | Rounding mode of the quantization result. Supports rint, round, and floor. The default value is rint. | - | - |
| scale_alg | int | Optional | Scaling factor computation method. The default value is 0. | - | - |
| dst_type_max | float | Optional | Maximum value of the target quantization type. When scale_alg is 2, the value range is [6, 12]. In other cases, only 0.0 is supported. The default value is 0.0. | - | - |
| transpose_y | bool | Optional | Whether to transpose the output y. Currently, only False is supported. The default value is False. | - | - |
| group_list | Tensor | Optional | Quantization group size distribution. E is the number of groups, and 1≤E≤1024. The default value is None. | torch.int64 | (E,) |
| group_list_type | int | Optional | Representation of group_list. 0 indicates the cumulative row count (cumsum), and 1 indicates the row count of each group (count). The default value is 0. | - | - |

## Return Value

| Output | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Output quantized result. In FP4 scenarios, torch.uint8 carries the packed encoding, and each byte stores two FP4 values. To view the actual values, unpack the bytes yourself. In other scenarios, the data type is determined by dst_dtype. The ND data format is supported. | torch.int8, torch.int32, torch.uint8, torch.float8_e5m2, torch.float8_e4m3fn | INT8: (M, N). INT4: (M, N/8). FP4: (*, N/2). FP8: (*, N) |
| scale | Tensor | Required | Output scaling factor. When dst_dtype is an MX type, the data type of scale is torch.float8_e8m0fnu, corresponding to the FLOAT8_E8M0 type at the underlying ACL layer. When dst_dtype is INT8 or INT4, scale is a per-token scaling factor of the torch.float32 type. | torch.float32, torch.float8_e8m0fnu | Per-token quantization: (M,). MX quantization: (*, ceil(N/64), 2) |

## Constraints

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>:
  - group_list can be passed as None.
  - When group_list is not None:
    - group_list_type must be a value from [0, 1].
    - group_list has shape (E,), where E is the number of groups. E must be greater than or equal to 1 and less than or equal to 1024.
    - The values of group_list must meet the following conditions. Otherwise, the output is not guaranteed to be as expected:
      - When group_list_type is 0, group_list must be a non-negative, monotonically non-decreasing sequence. It represents the cumsum result (cumulative sum) of each group size after grouping, and the last value must be less than or equal to the first dimension of the tensor x.
      - When group_list_type is 1, group_list must be a non-negative sequence. It represents the size of each group after grouping, and the sum of the values must be less than or equal to the first dimension of the tensor x.
  - When group_list is None, x has shape (*, N) with a dimension range of [1, 7], and rotation has shape (K, K) or (N/K, K, K) with a dimension range of [2, 3].
  - When group_list is not None, x has shape (M, N) with exactly two dimensions, and rotation has shape (E, K, K) or (E, N/K, K, K) with a dimension range of [3, 4].
  - K supports only 32, 64, 128, and 256.
  - The length of the last dimension of x (N) must be an integer multiple of K.
  - When dst_dtype is torch_npu.float4_e2m1fn_x2, the length of the last dimension of input x (N) must also be divisible by 2.
  - dst_dtype supports torch_npu.float4_e2m1fn_x2, torch.float8_e4m3fn, or torch.float8_e5m2.
  - x and rotation must have the same data type, either both torch.bfloat16 or both torch.float16.
  - The lengths of the last two dimensions of rotation must be the same.
  - scale has shape (*, ceil(N/64), 2) with a dimension range of 2 to 8. The returned tensor data type is torch.float8_e8m0fnu, corresponding to the FLOAT8_E8M0 type at the underlying ACL layer.
  - When dst_dtype is an FP4 type, for compatibility with Torch versions that do not provide a native FP4 type, y is returned as torch.uint8, with two FP4 values packed in each byte and a shape of (*, N/2). To view the actual values, unpack the bytes according to the FP4 encoding. When dst_dtype is an FP8 type, the data type of y is the corresponding torch.float8_e4m3fn or torch.float8_e5m2, and its shape is the same as that of x.
  - MX quantization requires the runtime environment to support native torch.float8_e8m0fnu so that scale returns the E8M0 type. The API reports an error if it is not supported.
  - alpha is an optional input. When it is not None, its shape is (1,), its data type is torch.bfloat16, and its valid value range is (0.0, 1.0). If None is passed or the value is outside the valid range, clamping is not performed.
  - axis currently supports only -1 or D-1, where D is the number of dimensions of x.
  - round_mode supports "rint", "round", and "floor". When None is passed, the "rint" mode is used. When dst_dtype is an FP8 type, round_mode supports only "rint".
  - scale_alg supports the values 0, 1, and 2. When dst_dtype is an FP8 type, only 0 and 1 are supported. When dst_dtype is torch_npu.float4_e2m1fn_x2, only 0 and 2 are supported.
  - dst_type_max: when scale_alg=2, dst_type_max must be within [6.0, 12.0]. In other scenarios, only 0.0 is supported.
  - transpose_y currently supports only False.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
  - group_list supports only None.
  - x has shape (M, N), and rotation has shape (K, K).
  - rotation must be a square matrix (K, K).
  - The length of the second dimension of x (N) must be an integer multiple of K, and N must be divisible by 8.
  - When dst_dtype is torch.int8, the data type of y is torch.int8, and its shape is the same as that of x, which is (M, N).
  - When dst_dtype is torch.quint4x2, y is stored as torch.int32, with eight INT4 values packed in each element and a shape of (M, N//8).
  - x and rotation must have the same data type.
  - scale has shape (M,). The returned tensor data type is torch.float32, corresponding to the FLOAT type at the underlying ACL layer, which represents the per-token scaling factor.
  - alpha is an optional input. The current version supports only None.
  - axis currently supports only -1 or 1.
  <!-- npu="A3,910b" id7 -->
  - For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, round_mode currently supports only rint.
  <!-- end id7 -->
  - scale_alg currently supports only 0.
  - dst_type_max currently supports only 0.0.
  - transpose_y currently supports only False.
  - N is within [128, 16000].
  - K is within [16, 1024].
  - scale supports only one dimension.
<!-- end id10 -->

## Deterministic Computation

Deterministic computation is supported by default

## Examples

Single-operator calling (eager)

```python
import torch
import torch_npu
import cann_ops_nn

M, N, K = 640, 4096, 128
x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
rotation = torch.randn(N // K, K, K, dtype=x.dtype, device=x.device)
y, scale = cann_ops_nn.rotate_quant(x, rotation, dst_dtype=torch.float8_e4m3fn)
```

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

    # Only change the group list to the cumsum representation, keeping the inputs, rotation, and quantization parameters unchanged.
    y_cumsum, scale_cumsum = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_cumsum, group_list_type=0,
    )

```
