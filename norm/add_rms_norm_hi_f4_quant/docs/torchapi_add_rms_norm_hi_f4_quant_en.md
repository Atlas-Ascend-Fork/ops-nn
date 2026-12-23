# add_rms_norm_hi_f4_quant

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

- API function: `cann_ops_nn.add_rms_norm_hi_f4_quant` is a fused API that combines Add, RMSNorm normalization, and HiFloat4 (HiF4) dynamic quantization. It first adds x1 and x2 element by element to obtain s, normalizes s using RMSNorm, and then performs quantization using the HiF4 three-level hierarchical scaling architecture (Block=64 + Sub-block=8 + Micro-block=4). It outputs the quantization result, addition result, scaling factors, and reciprocal of the standard deviation.
- Calculation formula:

  Add calculation formula, where s is the result of adding x1 and x2 element by element:

  $$
  s = x1 + x2
  $$

  RMSNorm normalization calculation formula, where N is the number of elements on the normalization axis (trailing axis), $s_i$ is the $i$th element of s on the normalization axis, gamma is the scale parameter, beta is the bias parameter, epsilon is a small constant used to prevent division by zero, and rstd is the reciprocal of the square root of the variance plus epsilon:

  $$
  variance = \frac{1}{N} \sum_{i=1}^{N} s_i^2
  $$

  $$
  rstd = \frac{1}{\sqrt{variance + epsilon}}
  $$

  $$
  y_{norm} = s \times rstd \times gamma + beta
  $$

  HiF4 three-level scaling quantization calculation formula, where $Vmax_{64}$ is the maximum absolute value in each block (64 elements), $Vmax_{8}$ is the maximum absolute value in every 8 elements, $Vmax_{4}$ is the maximum absolute value in every 4 elements, and $thd_{Eb}$ and $thd_{Ec}$ are the comparison thresholds selected by scale_alg:

  $$
  E_a = \text{E6M2Encode}(Vmax_{64} \times \frac{1}{7})
  $$

  $$
  E_b = \begin{cases} 1 & \text{if } Vmax_8 \times E_a^{-1} \geq thd_{Eb} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  E_c = \begin{cases} 1 & \text{if } Vmax_4 \times E_a^{-1} \times 2^{-E_b} \geq thd_{Ec} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  y = \text{S1P2Encode}(y_{norm} \times E_a^{-1} \times 2^{-E_b} \times 2^{-E_c})
  $$

  When scale_alg=0 (mse_first):

  $$
  thd_{Eb} = 4; \quad thd_{Ec} = 2
  $$

  When scale_alg=1 (unbiased):

  $$
  thd_{Eb} = 3.75; \quad thd_{Ec} = 1.875
  $$

## Function Prototype

```python
cann_ops_nn.add_rms_norm_hi_f4_quant(
    x1,
    x2,
    gamma,
    *,
    beta_optional=None,
    epsilon=1e-6,
    output_rstd=False,
    scale_alg=0
) -> Tensor, Tensor, Tensor, Tensor
```

## Parameters

| Parameter | Type | Mandatory/Optional | Description | Data Type | Dimension (shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| x1 | Tensor | Mandatory | Input tensor 1, corresponding to x1 in the formula. | float16, bfloat16 | 2 to 7 dimensions; the trailing axis is the quantization axis and must be a multiple of 64 |
| x2 | Tensor | Mandatory | Input tensor 2, corresponding to x2 in the formula. Its shape and data type are the same as those of x1. | Same as x1 | Same as x1 |
| gamma | Tensor | Mandatory | RMSNorm scale parameter, corresponding to gamma in the formula. Its length is the same as the trailing axis of x1. | float16, bfloat16, float32 | [N], where N is the same as the trailing axis of x1 |
| beta_optional | Tensor | Optional | RMSNorm bias parameter, corresponding to beta in the formula. The default value is None, indicating that no bias is used. | Same as gamma | [N], same as gamma |
| epsilon | float | Optional | Small constant used to prevent division by zero, corresponding to epsilon in the formula. The default value is 1e-6. | float32 | - |
| output_rstd | bool | Optional | Specifies whether to calculate and output the actual value of rstd (reciprocal of RMS). The default value is False. When it is False, rstd is not calculated and the output remains all zeros. | bool | - |
| scale_alg | int | Optional | Comparison threshold policy for Eb/Ec in HiF4. The default value is 0. The value 0 indicates mse_first (minimum MSE threshold, recommended for PTQ inference scenarios), and the value 1 indicates unbiased (unbiased threshold, recommended for training scenarios). | int64 | - |

## Return Values

| Parameter | Type | Mandatory/Optional | Description | Data Type | Dimension (shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| y | Tensor | Mandatory | RMSNorm-normalized and HiF4-quantized result in S1P2 encoding, with every two 4-bit elements packed into one uint8. | uint8 | x1.shape[:-1] + [ceil(x1 trailing axis/2)] |
| x | Tensor | Mandatory | Sum of x1 and x2 element by element, corresponding to s in the formula. | Same as x1 | Same as x1 |
| scale | Tensor | Mandatory | Packed output of the three-level scaling factors Ea, Eb, and Ec. | float32 | x1.shape[:-1] + [ceil(x1 trailing axis/64), 1] |
| rstd | Tensor | Mandatory | Reciprocal of RMS, corresponding to rstd in the formula. It remains all zeros when output_rstd is False. | float32 | x1.shape[:-1] + [1] |

## Constraints

- The API supports forward computation in both training and inference scenarios and does not provide a backward API.
- The API supports single-operator mode and TorchAir graph mode calls.
- Non-contiguous tensors are not supported. x1, x2, gamma, and beta_optional (if provided) must all be contiguous tensors.
- Only quantization on the trailing axis is supported. The value of the trailing axis of x1 must be a multiple of 64.
- The trailing axis dimension of x1 must be the same as the dimension of gamma and beta_optional (if provided).
- The data type of gamma must be the same as that of x1 or be float32. The shape and data type of beta_optional (if provided) must be the same as those of gamma.
- The output format is fixed to S1P2 (the 4-bit element format of HiF4) and cannot be configured.
- The value range of scale_alg is {0, 1}.
- epsilon must be a finite positive number in float32 precision.
- Empty tensors are supported; if only the trailing axis has length 0 and output_rstd is True, the output elements of rstd are NaN.

## Deterministic Computation

Deterministic computation is supported by default.

## Example

- Single-operator mode call (eager)

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # Create the inputs. The trailing axis must be a multiple of 64.
    x1 = torch.randn(2, 128, dtype=torch.float16).npu()
    x2 = torch.randn(2, 128, dtype=torch.float16).npu()
    gamma = torch.ones(128, dtype=torch.float16).npu()
    beta = torch.zeros(128, dtype=torch.float16).npu()

    # Call add_rms_norm_hi_f4_quant to perform the operator calculation.
    y, x, scale, rstd = cann_ops_nn.add_rms_norm_hi_f4_quant(
        x1, x2, gamma,
        beta_optional=beta, epsilon=1e-6, output_rstd=True, scale_alg=0,
    )
    print(y.shape, x.shape, scale.shape, rstd.shape)
    ```

- Graph mode (TorchAir) call

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, gamma, beta):
        return cann_ops_nn.add_rms_norm_hi_f4_quant(
            x1, x2, gamma,
            beta_optional=beta, epsilon=1e-6, output_rstd=True, scale_alg=0,
        )

    x1 = torch.randn(2, 128, dtype=torch.float16).npu()
    x2 = torch.randn(2, 128, dtype=torch.float16).npu()
    gamma = torch.ones(128, dtype=torch.float16).npu()
    beta = torch.zeros(128, dtype=torch.float16).npu()

    y, x, scale, rstd = func(x1, x2, gamma, beta)
    print(y.shape, x.shape, scale.shape, rstd.shape)
    ```
