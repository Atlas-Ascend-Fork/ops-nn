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

Divide the last dimension of the input into segments of length K, multiply each segment by the corresponding rotation matrix, quantize the product, and return the quantization result and the scale factor.

Let B=N/K, and let the b-th segment of the m-th row of the input be $X_{m,b}\in\mathbb{R}^{K}$. Then the rotation result is:

$$
Z_{m,b}=X_{m,b}R_b.
$$

When rotation is (K,K), all segments share the same rotation matrix; when it is (B,K,K), the b-th segment uses rotation[b]. In group mode, X is divided consecutively along the M axis, and the e-th group is $X_e$. The computation rule is:

$$
Z_{e,m,b}=X_{e,m,b}R_{e,b}.
$$

When rotation is (E,K,K), all segments in a group share rotation[e]; when it is (E,B,K,K), rotation[e,b] is used. The rotation results of all groups form the output according to their original positions on the M axis.

For the complete mathematical semantics, see [aclnnRotateQuant](aclnnRotateQuant_en.md) and [aclnnRotateQuantV2](aclnnRotateQuantV2.md).

## Prototype

```python
cann_ops_nn.rotate_quant(
x, rotation, *, alpha=None, dst_dtype=None, axis=-1, round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False, group_list=None, group_list_type=0)
    -> (Tensor y, Tensor scale)
```

## Parameters

| Parameter | Parameter Type | Required/Optional | Description | Data Type | Dimension(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Input tensor to be rotated and quantized. | torch.float16, torch.bfloat16 | (*, N) or (M, N) |
| rotation | Tensor | Required | Rotation matrix, with the same data type as x. | torch.float16, torch.bfloat16 | (K, K) or (N/K, K, K) or (E, K, K) or (E, N/K, K, K) |
| alpha | Tensor | Optional | Clipping coefficient used to control the clamp range of the rotation result. The default value is None, which means no clamp is performed. | torch.bfloat16 | (1,) |
| dst_dtype | int | Optional | Specifies the target quantization type. Supports torch.int8, torch.quint4x2, torch_npu.float4_e2m1fn_x2, torch.float8_e5m2, and torch.float8_e4m3fn. The default value is None, which is processed as torch.int8. | - | - |
| axis | int | Optional | Quantization axis. Only -1 or x.dim()-1 is supported. The default value is -1. | - | - |
| round_mode | str | Optional | Rounding mode of the quantization result. Supports rint, round, and floor. The default value is rint. | - | - |
| scale_alg | int | Optional | Scale factor computation method. The default value is 0. | - | - |
| dst_type_max | float | Optional | Maximum value of the target quantization type. When scale_alg is 2, the value range is [6, 12]; otherwise, only 0.0 is supported. The default value is 0.0. | - | - |
| transpose_y | bool | Optional | Whether to transpose the output y. Currently, only False is supported. The default value is False. | - | - |
| group_list | Tensor | Optional | Represents the distribution of quantization group sizes. E is the number of groups and must satisfy 1≤E≤1024. The default value is None. | torch.int64 | (E,) |
| group_list_type | int | Optional | Group representation mode of group_list: 0 indicates cumulative row counts (cumsum), and 1 indicates the row counts of each group (count). The default value is 0. | - | - |

## Return Value

| Output Name | Output Type | Required/Optional | Description | Data Type | Dimension(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Quantization result. In the FP4 scenario, torch.uint8 is used to carry the packed encoding, with two FP4 values stored in each byte; you need to unpack the actual values yourself. In other scenarios, the data type depends on dst_dtype. The data format supports ND. | torch.int8, torch.int32, torch.uint8, torch.float8_e5m2, torch.float8_e4m3fn | INT8 is (M, N); INT4 is (M, N/8); FP4 is (*, N/2); FP8 is (*, N) |
| scale | Tensor | Required | Output scale factor. When dst_dtype is an MX type, the data type of scale is torch.float8_e8m0fnu, corresponding to the FLOAT8_E8M0 type of the underlying ACL. When dst_dtype is INT8 or INT4, scale is a per-token scale factor of torch.float32. | torch.float32, torch.float8_e8m0fnu | (M,) for per-token quantization; (*, ceil(N/64), 2) for MX quantization |

## Constraints

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>:
  - group_list supports passing None.
  - When group_list is not None:
    - group_list_type must take a value from [0, 1].
    - The shape of group_list is (E,), where E is the number of groups and must be greater than or equal to 1 and less than or equal to 1024.
    - The values of group_list must meet the following conditions; otherwise, the output is not guaranteed to be as expected:
      - When group_list_type is 0, group_list must be a non-negative, monotonically non-decreasing sequence, indicating the cumsum result (cumulative sum) of each group size after grouping, and the last value must be less than or equal to the first dimension of the tensor in x.
      - When group_list_type is 1, group_list must be a non-negative sequence, indicating the size of each group after grouping, and the sum of the values must be less than or equal to the first dimension of the tensor in x.
  - When group_list is None, the shape of x is (*, N) with a dimension range of [1, 7]; the shape of rotation is (K, K) or (N/K, K, K) with a dimension range of [2, 3].
  - When group_list is not None, the shape of x is (M, N) and only two dimensions are allowed; the shape of rotation is (E, K, K) or (E, N/K, K, K) with a dimension range of [3, 4].
  - K supports only 32, 64, 128, and 256.
  - The length (N) of the last dimension of x must be a multiple of K.
  - When dst_dtype is torch_npu.float4_e2m1fn_x2, the length (N) of the last dimension of the input x must also be divisible by 2.
  - dst_dtype supports torch_npu.float4_e2m1fn_x2, torch.float8_e4m3fn, or torch.float8_e5m2.
  - The data types of x and rotation must be the same and must both be torch.bfloat16 or torch.float16.
  - The lengths of the last two dimensions of rotation must be the same.
  - The shape of scale is (*, ceil(N/64), 2), with a dimension range of 2-8. The data type of the returned tensor is torch.float8_e8m0fnu, corresponding to the FLOAT8_E8M0 type of the underlying ACL.
  - When dst_dtype is the FP4 type, to be compatible with Torch versions that do not provide the native FP4 type, y is returned in torch.uint8, with two FP4 values packed in each byte and the shape of (*, N/2); unpack the actual values according to the FP4 encoding when you view them. When dst_dtype is the FP8 type, the data type of y is the corresponding torch.float8_e4m3fn or torch.float8_e5m2, and the shape is the same as x.
  - MX quantization requires the runtime environment to support the native torch.float8_e8m0fnu to ensure that scale returns the E8M0 type; if it is not supported, the API reports an error.
  - alpha is an optional input. When it is not None, its shape is (1,), its data type is torch.bfloat16, and its valid value range is (0.0, 1.0). If None is passed or the value is outside the valid range, no clamp is performed.
  - axis currently supports only -1 or D-1, where D is the number of dimensions of the shape of x.
  - round_mode supports "rint", "round", and "floor". When None is passed, the "rint" mode is used. When dst_dtype is the FP8 type, round_mode supports only "rint".
  - scale_alg supports the values 0, 1, and 2. When dst_dtype is the FP8 type, only 0 and 1 are supported. When dst_dtype is torch_npu.float4_e2m1fn_x2, only 0 and 2 are supported.
  - dst_type_max: when scale_alg=2, dst_type_max must be in the range [6.0, 12.0]; in other scenarios, only 0.0 is supported.
  - transpose_y currently supports only False.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
  - group_list supports passing only None.
  - The shape of x is (M, N), and the shape of rotation is (K, K).
  - The shape of rotation must be a square matrix (K, K).
  - The length (N) of the second dimension of x must be a multiple of K, and N must be divisible by 8.
  - When dst_dtype is torch.int8, the data type of y is torch.int8, the shape is the same as x, and the shape is (M, N).
  - When dst_dtype is torch.quint4x2, y is stored in torch.int32, with eight INT4 values packed in each element and the shape of (M, N//8).
  - The data types of x and rotation must be the same.
  - The shape of scale is (M,), and the data type of the returned tensor is torch.float32, corresponding to the FLOAT type of the underlying ACL, indicating the per-token scale factor.
  - alpha is an optional input. The current version supports passing only None.
  - axis currently supports only -1 or 1.
  <!-- npu="A3,910b" id7 -->
  - The round_mode of <term>Atlas A3 products</term> and <term>Atlas A2 products</term> currently supports only rint.
  <!-- end id7 -->
  - scale_alg currently supports only 0.
  - dst_type_max currently supports only 0.0.
  - transpose_y currently supports only False.
  - The range of N is [128, 16000].
  - The range of K is [16, 1024].
  - The shape of scale supports only one dimension.
<!-- end id10 -->

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

Single-operator mode call (eager):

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

    # Only change the group list to the cumsum representation while keeping the input, rotation, and quantization parameters unchanged.
    y_cumsum, scale_cumsum = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_cumsum, group_list_type=0,
    )

```
