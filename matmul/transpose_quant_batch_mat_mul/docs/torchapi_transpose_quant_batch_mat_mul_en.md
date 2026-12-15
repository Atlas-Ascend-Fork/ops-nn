# transpose_quant_batch_mat_mul

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:22:26.302Z pushedAt=2026-11-25T07:56:35.529Z nl=2 -->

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

## Function

- Description: Performs quantized matrix multiplication of tensor x1 and tensor x2. The underlying implementation wraps aclnnTransposeQuantBatchMatMul. When x2 is in FRACTAL_NZ format, it wraps aclnnTransposeQuantBatchMatMulWeightNz. This API supports four quantization modes: **MX quantization** (MXFP8 and MXFP4), **FP8 quantization** (K-C scenario), **HIFP8 quantization**, and **INT8 W8A8 K-C**.
- Description of the four quantization modes:

  | Quantization mode | x1/x2 data type | x1_scale | x2_scale | K/N constraint |
  | --- | --- | --- | --- | --- |
  | MX | torch.float8_e4m3fn (MXFP8) or torch.uint8 (MXFP4, x1_dtype/x2_dtype specified as float4_e2m1fn_x2) | torch.float8_e8m0fnu, 4D | torch.float8_e8m0fnu, 4D | K is a multiple of 64, N must be even when MXFP4 is used with perm_x2 = [0, 1, 2], otherwise N is unrestricted |
  | FP8 (K-C) | torch.float8_e4m3fn and torch.float8_e5m2 (can be arbitrarily combined) | torch.float32, 1D (M,) | torch.float32, 1D (N,) | K=512, N=128 |
  | HIFP8 | torch.uint8 (hifloat8 storage, x1_dtype/x2_dtype specified as torch_npu.hifloat8) | optional | torch.uint64 or torch.int64 (bitwise interpretation, low 32 bits are the float32 bit pattern), 1D (N,), per-channel FIXPIPE dequantization scale factor | K and N are unrestricted, all positive |
  | INT8 W8A8 (K-C) | torch.int8 | torch.float32, 2D (M, B) | torch.float32, 2D (B, N) | K is a multiple of 32, N is a multiple of 16 |

- Formula (taking each slice along the batch dimension as an example):

  - MX quantization:

    $$
    y[m, n] = \sum_{j=0}^{K/64-1} \sum_{s=0}^{1} \left(\left(\sum_{k=0}^{31} x1[m, j \times 64 + s \times 32 + k] \cdot x2^{(p)}[j \times 64 + s \times 32 + k, n]\right) \cdot x1Scale[m, j, s] \cdot x2Scale^{(p)}[j, n, s]\right)
    $$

    where K is the K-axis length of the matrix multiplication, x1Scale and x2Scale are MX quantization scale factors encoded in torch.float8_e8m0fnu, and the last dimension s takes 0 or 1, corresponding to the two 32-element sub-blocks within each K/64 group. The indices of $x2^{(p)}$ and $x2Scale^{(p)}$ are determined by perm_x2: when perm_x2 is [0, 1, 2], $x2^{(p)}[j \times 64 + s \times 32 + k, n]$ corresponds to $x2[j \times 64 + s \times 32 + k, n]$, and $x2Scale^{(p)}[j, n, s]$ corresponds to $x2Scale[j, n, s]$; when perm_x2 is [0, 2, 1], $x2^{(p)}[j \times 64 + s \times 32 + k, n]$ corresponds to $x2[n, j \times 64 + s \times 32 + k]$, and $x2Scale^{(p)}[j, n, s]$ corresponds to $x2Scale[n, j, s]$.

  - FP8 (K-C) quantization:

    $$
    y[m, n] = \left(\sum_{k=0}^{K-1} x1[m, k] \cdot x2[k, n]\right) \cdot x1Scale[m] \cdot x2Scale[n]
    $$

  - HIFP8 quantization:

    $$
    y[m, n] = \left(\sum_{k=0}^{K-1} x1[m, k] \cdot x2[k, n]\right) \cdot x2Scale[n]
    $$

    where x1 and x2 are HIFLOAT8 data, and x2Scale is the Fixpipe per-channel dequantization scale factor.

  - INT8 W8A8 (K-C):

    $$
    y[m, b, n] = \mathrm{bf16}\left(\mathrm{fp32}\left(\sum_{k} x1[m, b, k] \cdot x2[b, k, n]\right) \cdot x1Scale[m, b] \cdot x2Scale[b, n]\right)
    $$

    dtype only supports 27 (torch.bfloat16). perm_x2 only supports [0, 1, 2].

- Example: Assume that the shape of x1 is (M, B, K), the shape of x2 is (B, K, N), and the shape of output y is (M, B, N).

## Prototype

```python
cann_ops_nn.transpose_quant_batch_mat_mul(
    x1,
    x2,
    *,
    dtype,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    group_sizes=None,
    perm_x1=None,
    perm_x2=None,
    perm_y=None,
    batch_split_factor=None,
    x1_dtype=None,
    x2_dtype=None,
    x1_scale_dtype=None,
    x2_scale_dtype=None,
) -> Tensor
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| x1 | Tensor | Required | The left matrix in the matrix multiplication, with shape (M, B, K). In the MXFP4 scenario, the last dimension of the tensor is the physical length K/2 after FP4 packing. In the HIFP8 scenario, the storage type is torch.uint8, with the logical type specified as HIFLOAT8 through x1_dtype. | torch.float8_e4m3fn/torch.float8_e5m2/torch.int8; in the MXFP4 and HIFP8 scenarios, the actual storage type (such as torch.uint8), with the logical type specified through x1_dtype | 3 dimensions, (M, B, K) |
| x2 | Tensor | Required | Right matrix in the matrix multiplication, with the same data type and K-axis length as x1. The shape is (B, K, N) when perm_x2 is [0, 1, 2]; (B, N, K) when perm_x2 is [0, 2, 1]. In MXFP4 use cases, the last dimension of the tensor is the physical length (N/2 or K/2) after FP4 packing. | Same as x1 | 3D |
| dtype | int | Required | The data type enumeration value of the output y: 1 represents torch.float16, 27 represents torch.bfloat16, and 34 represents HIFLOAT8 (only supported by T-C quantization, carried as torch.uint8 on the torch side). INT8 W8A8 only supports 27. | int64 | - |
| bias | Tensor | Optional | Bias added after the matrix multiplication. Reserved parameter, currently not supported. You must pass in None. | - | - |
| x1_scale | Tensor | Optional | The quantization scale factor of x1. Required in the MX scenario; required in the FP8 (K-C) scenario, as a per-token scale factor; required in INT8 W8A8, with shape (M, B); in the HIFP8 scenario, it does not participate in computation and is optional. | MX: torch.float8_e8m0fnu; FP8, INT8 W8A8: torch.float32 | MX: 4D, (M, B, K/64, 2); FP8: 1D, (M,); INT8 W8A8: 2D, (M, B) |
| x2_scale | Tensor | Optional | The quantization scale factor of x2. Required in the MX scenario; required in the FP8 (K-C) scenario, as a per-channel scale factor; required in INT8 W8A8, with shape (B, N); required in the HIFP8 scenario, as a per-channel FIXPIPE scale factor, which must be converted from a FLOAT32 scale factor to torch.int64/torch.uint64 by calling torch_npu.npu_trans_quant_param in advance before being passed in. | MX: torch.float8_e8m0fnu; FP8, INT8 W8A8: torch.float32; HIFP8: torch.uint64 or torch.int64 (bitwise interpreted as uint64) | MX: 4D, (B, K/64, N, 2) when perm_x2 is [0, 1, 2], and (B, N, K/64, 2) when perm_x2 is [0, 2, 1]; FP8: 1D, (N,); INT8 W8A8: 2D, (B, N); HIFP8: 1D, (N,) |
| group_sizes | List[int] | Optional | The quantization group sizes [groupSizeM, groupSizeN, groupSizeK], where each element value ranges from [0, 65535]. In the MX quantization scenario, groupSizeM and groupSizeN only support 0 or 1 (when the value is 0, it is inferred by the API from the shape of scale), and groupSizeK only supports 32. In the FP8 (K-C) scenario, pass [0, 0, 0]. In the HIFP8 scenario, pass [0, 0, 0]. | int64 | - |
| perm_x1 | List[int] | Optional | Transpose order of x1. Only [1, 0, 2] is supported. Default value: [1, 0, 2]. | int64 | - |
| perm_x2 | List[int] | Optional | The transpose sequence of x2, supports [0, 1, 2] and [0, 2, 1], default value [0, 1, 2]. FP8 (K-C) and INT8 W8A8 only support [0, 1, 2]. | int64 | - |
| perm_y | List[int] | Optional | Transpose order of the output matrix. Only [1, 0, 2] is supported. Default value: [1, 0, 2]. | int64 | - |
| batch_split_factor | int | Optional | Split size of dimension B of the output matrix. Currently only the value 1 is supported. Default value: 1. | int64 | - |
| x1_dtype | int | Optional | The data type enumeration value of x1. When not passed in, it is automatically derived from the data type of x1. In the MXFP4 scenario, this parameter must be passed in and specified as torch_npu.float4_e2m1fn_x2. In the HIFP8 scenario, this parameter must be passed in and specified as torch_npu.hifloat8. | int64 | - |
| x2_dtype | int | Optional | The data type enumeration value of x2. When not passed in, it is automatically derived from the data type of x2. In the MXFP4 scenario, this parameter must be passed in and specified as torch_npu.float4_e2m1fn_x2. In the HIFP8 scenario, this parameter must be passed in and specified as torch_npu.hifloat8. | int64 | - |
| x1_scale_dtype | int | Optional | Data type enumeration value of x1_scale. When not passed, it is auto-inferred according to the data type of x1_scale. | int64 | - |
| x2_scale_dtype | int | Optional | Data type enumeration value of x2_scale. When not passed, it is auto-inferred according to the data type of x2_scale. | int64 | - |


## Return Values

| Output | Output Type | Description | Data type | Dimensions (Shape) |
| --- | --- | --- | --- | --- |
| y | Tensor | The output of the quantized matrix multiplication. When dtype is 34, the output is HIFLOAT8 (only supported by T-C quantization), carried as torch.uint8, and the user needs to manually parse it as HIFLOAT8. | torch.float16 when dtype is 1, torch.bfloat16 when dtype is 27, torch.uint8 when dtype is 34 | (M, B, N) |

## Constraints

- This API can be called in single-operator mode and TorchAir graph mode.
- In graph mode (TorchAir), the three quantization modes reuse the same GE Converter and are automatically dispatched by input/scale data type: MXFP8 (torch.float8_e4m3fn + torch.float8_e8m0fnu scale) and MXFP4 (torch.uint8 + x1_dtype/x2_dtype specified as float4_e2m1fn_x2 + torch.float8_e8m0fnu scale) can be used simultaneously in the same graph; FP8 (K-C, torch.float32 scale) and HIFP8 (x1_dtype/x2_dtype specified as hifloat8 + torch.uint64/int64 scale) are also supported by this Converter. In graph mode, MXFP4 and HIFP8 still require x1_dtype/x2_dtype to be passed in, and their semantics are consistent with single-operator mode. Graph mode does not include INT8 W8A8 K-C, which only supports single-operator mode.
- x1 and x2 must be NPU tensors. x1_scale and x2_scale are passed in according to the quantization mode requirements (see "Differentiated constraints for each quantization mode" below).
- When MXFP4 is used with perm_x2 = [0, 1, 2], N must be even: float4_e2m1fn_x2 is packed along the N axis (two FP4 values per byte, so the last dimension of x2 is N/2). An odd N cannot be fully packed and is rejected with a parameter error. MXFP8 and perm_x2 = [0, 2, 1] are not subject to this constraint.
- Only 3D tensors are supported: the shape of x1 is (M, B, K), the shape of x2 is (B, K, N) or (B, N, K), the batch and K dimensions of x1 and x2 must be the same, and batch dimension broadcasting is not supported.
- If a batch axis of x1 or x2 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
- perm_x1 only supports [1, 0, 2]; perm_y only supports [1, 0, 2]; perm_x2 supports [0, 1, 2] and [0, 2, 1] (the FP8 (K-C) quantization mode only supports [0, 1, 2]).
- batch_split_factor currently only supports the value 1 (validated by Tiling in single-operator mode, and by the GE Converter during conversion in graph mode).
- bias is a reserved parameter and is currently not supported.
- Empty tensors are not supported.
- When dtype is 34, it represents HIFLOAT8 output (only supported by T-C quantization), carried as torch.uint8 on the torch side, and the user needs to manually parse it as HIFLOAT8.

Differentiated constraints for each quantization mode:

- **MX quantization mode**:
  - x1 and x2 must have the same data type: torch.float8_e4m3fn in MXFP8 use cases and torch.uint8 in MXFP4 use cases.
  - x1_scale and x2_scale must have the data type torch.float8_e8m0fnu.
  - K only supports multiples of 64.
  - The shape of x1_scale must be (M, B, K/64, 2); the shape of x2_scale must be (B, K/64, N, 2) when perm_x2 is [0, 1, 2] and (B, N, K/64, 2) when perm_x2 is [0, 2, 1]; the last dimension must be 2.
  - group_sizes must be explicitly passed in, groupSizeM and groupSizeN must be 0 or 1, and groupSizeK must be 32.
  - In the MXFP4 scenario, data is stored by packing two FLOAT4_E2M1 elements (the last dimension of the tensor is the physical length, that is, half of the logical length): the last dimension of x1 is K/2; for x2, the last dimension is N/2 when perm_x2 is [0, 1, 2], and K/2 when perm_x2 is [0, 2, 1]. In this case, the actual storage type of the tensor (such as torch.uint8) cannot automatically derive the FP4 type, so x1_dtype and x2_dtype must be specified as torch_npu.float4_e2m1fn_x2.
  - Only x2 supports the FRACTAL_NZ format (MXFP8).
- **FP8 (K-C) quantization mode**:
  - The data types of x1 and x2 support torch.float8_e4m3fn and torch.float8_e5m2, which can be arbitrarily combined.
  - The data type of x1_scale must be torch.float32, with shape (M,); the data type of x2_scale must be torch.float32, with shape (N,).
  - K only supports 512, and N only supports 128.
  - Pass [0, 0, 0] for group_sizes.
- **HIFP8 quantization mode**:
  - The storage type of x1 and x2 is torch.uint8, and must be specified as torch_npu.hifloat8 through x1_dtype and x2_dtype.
  - The data type of x2_scale must be torch.uint64 or torch.int64, with shape (N,). Both are interpreted as 64-bit **bit patterns**, and int64 is not numerical semantics. The **low 32 bits of each element store the bit pattern of torch.float32** (1.0 is encoded as 0x000000003F800000), and the high 32 bits are meaningless. Do not pass in integers with numerical semantics (for example, pass 2 when scale=2), otherwise 2 will be bitwise reinterpreted as a denormal float32 bit pattern, causing incorrect results without any warning.
  - x1_scale is optional, and this parameter does not participate in computation.
  - K and N have no special alignment constraints (all positive is sufficient), and perm_x2 supports [0, 1, 2] and [0, 2, 1].
  - x2 supports the FRACTAL_NZ format (consistent with MXFP8; the NZ conversion of x2 does not change the shape from the viewshape perspective, only the physical layout differs).
  - dtype supports 1 (fp16), 27 (bf16), and 34 (HIFLOAT8). When dtype=34 (T-C), the output is HIFLOAT8, carried as torch.uint8 on the torch side, and must be manually parsed as HIFLOAT8. Both NZ and non-NZ x2 are supported.
  - Pass [0, 0, 0] for group_sizes.
<!-- npu="A3,910b" id7 -->
- **INT8 W8A8 (K-C)**:
  - Supported by <term>Atlas A2 products</term> and <term>Atlas A3 products</term>.
  - The data type of x1 and x2 is torch.int8.
  - The data type of x1_scale and x2_scale must be torch.float32. The shape of x1_scale is (M, B), and the shape of x2_scale is (B, N).
  - K is a multiple of 32, and N is a multiple of 16. On Atlas A2, B*K is less than 65536.
  - perm_x2 only supports [0, 1, 2]. batch_split_factor is 1. bias must be None.
  - dtype only supports 27 (torch.bfloat16). When x2 is FRACTAL_NZ, the WeightNz API is used.
<!-- end id7 -->

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator mode call (eager)

  - MXFP8 use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 256
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e4m3fn).npu()
    x1_scale = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=27,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[1, 1, 32],
    )
    print(y.shape, y.dtype)
    ```

  - MXFP4 use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 256
    # FP4 is stored in torch_npu.float4_e2m1fn_x2 format (two FP4 elements packed), and the last dimension of the tensor is the physical length (half of the logical length)
    x1 = torch.randint(0, 256, (M, B, K // 2), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 256, (B, K, N // 2), dtype=torch.uint8).npu()
    x1_scale = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=27,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[1, 1, 32],
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
    )
    print(y.shape, y.dtype)
    ```

  - FP8 (K-C) scenario example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 2, 512, 128
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e5m2).npu()  # e4m3 and e5m2 can be arbitrarily combined
    x1_scale = torch.rand(M).to(torch.float32).npu()       # per-token (M,)
    x2_scale = torch.rand(N).to(torch.float32).npu()       # per-channel (N,)

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=1,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[0, 0, 0],
    )
    print(y.shape, y.dtype)
    ```

  - HIFP8 scenario example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 96
    # HIFLOAT8 is stored as uint8, and the logical type is specified through x1_dtype/x2_dtype
    x1 = torch.randint(0, 128, (M, B, K), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 128, (B, K, N), dtype=torch.uint8).npu()
    # x2_scale is the int64 bit pattern data obtained by converting the per-channel FLOAT32 scale factor through torch_npu.npu_trans_quant_param
    # It is interpreted bitwise, not as numerical semantics. The HIFP8 scenario does not use offset, so offset is not passed in
    scale = torch.rand(N, dtype=torch.float32)
    x2_scale = torch_npu.npu_trans_quant_param(scale.npu())

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=1,
        x2_scale=x2_scale,
        group_sizes=[0, 0, 0],
        x1_dtype=torch_npu.hifloat8,
        x2_dtype=torch_npu.hifloat8,
    )
    print(y.shape, y.dtype)
    ```

- Graph mode (TorchAir) call

  Graph mode uses the same API parameters and constraints as single-operator mode (for example, batch_split_factor only supports 1, see "Constraints"). During execution, TorchAir converts it to the `TransposeQuantBatchMatMul` graph operator through the GE Converter.

  - FP8 (K-C) scenario example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, x1_scale, x2_scale):
        return cann_ops_nn.transpose_quant_batch_mat_mul(
            x1,
            x2,
            dtype=1,
            x1_scale=x1_scale,
            x2_scale=x2_scale,
            group_sizes=[0, 0, 0],
        )

    M, B, K, N = 64, 2, 512, 128
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e5m2).npu()
    x1_scale = torch.rand(M).to(torch.float32).npu()
    x2_scale = torch.rand(N).to(torch.float32).npu()
    y = func(x1, x2, x1_scale, x2_scale)
    print(y.shape, y.dtype)
    ```

  - HIFP8 scenario example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, x2_scale):
        return cann_ops_nn.transpose_quant_batch_mat_mul(
            x1,
            x2,
            dtype=1,
            x2_scale=x2_scale,
            group_sizes=[0, 0, 0],
            x1_dtype=torch_npu.hifloat8,
            x2_dtype=torch_npu.hifloat8,
        )

    M, B, K, N = 64, 16, 128, 96
    x1 = torch.randint(0, 128, (M, B, K), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 128, (B, K, N), dtype=torch.uint8).npu()
    # x2_scale is obtained by converting the per-channel FLOAT32 scale factor through torch_npu.npu_trans_quant_param
    scale = torch.rand(N, dtype=torch.float32)
    x2_scale = torch_npu.npu_trans_quant_param(scale.npu())
    y = func(x1, x2, x2_scale)
    print(y.shape, y.dtype)
    ```

  - MXFP8 and MXFP4 mixed example:

    ```python
    import torch
    import torch_npu
    import torchair
    import cann_ops_nn


    class MixedMX(torch.nn.Module):
        def forward(self, x1_mxfp8, x2_mxfp8, s1_mxfp8, s2_mxfp8,
                    x1_mxfp4, x2_mxfp4, s1_mxfp4, s2_mxfp4):
            y_mxfp8 = cann_ops_nn.transpose_quant_batch_mat_mul(
                x1_mxfp8, x2_mxfp8, dtype=27,
                x1_scale=s1_mxfp8, x2_scale=s2_mxfp8,
                group_sizes=[1, 1, 32],
            )
            y_mxfp4 = cann_ops_nn.transpose_quant_batch_mat_mul(
                x1_mxfp4, x2_mxfp4, dtype=27,
                x1_scale=s1_mxfp4, x2_scale=s2_mxfp4,
                group_sizes=[1, 1, 32],
                x1_dtype=torch_npu.float4_e2m1fn_x2,
                x2_dtype=torch_npu.float4_e2m1fn_x2,
            )
            return y_mxfp8, y_mxfp4


    M, B, K, N = 64, 16, 128, 256
    # Both inputs and scale are constructed, converted, and moved to the NPU outside the graph.
    x1_mxfp8 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2_mxfp8 = torch.randn(B, K, N).to(torch.float8_e4m3fn).npu()
    s1_mxfp8 = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    s2_mxfp8 = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()
    # Two FP4 elements are packed for storage, and the physical last dimension is half of the logical length.
    x1_mxfp4 = torch.randint(0, 256, (M, B, K // 2), dtype=torch.uint8).npu()
    x2_mxfp4 = torch.randint(0, 256, (B, K, N // 2), dtype=torch.uint8).npu()
    s1_mxfp4 = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    s2_mxfp4 = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()
    inputs = (x1_mxfp8, x2_mxfp8, s1_mxfp8, s2_mxfp8,
              x1_mxfp4, x2_mxfp4, s1_mxfp4, s2_mxfp4)
    model = torch.compile(
        MixedMX().npu().eval(),
        backend=torchair.get_npu_backend(),
        fullgraph=True,
        dynamic=False,
    )
    y_mxfp8, y_mxfp4 = model(*inputs)
    torch.npu.synchronize()
    print(y_mxfp8.shape, y_mxfp8.dtype, y_mxfp4.shape, y_mxfp4.dtype)
    ```
