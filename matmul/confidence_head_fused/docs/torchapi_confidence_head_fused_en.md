# confidence_head_fused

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

- API function: hidden and the optional markov_emb are logically concatenated along the last dimension, a matrix-vector multiplication is performed with weight, the optional bias is added, and after temperature scaling, optional truncation, and Sigmoid computation, the confidence of each row is output. The data types of the matrix multiplication accumulation, post-processing, and output are FLOAT32.
- Formula:

  The following uses the 3-dimensional input as an example; for the 2-dimensional input, the batch subscript $b$ is omitted. $K_1$ is the length of the last dimension of hidden. When markov_emb is None, $K_2=0$; otherwise, $K_2$ is the length of the last dimension of markov_emb. The length of weight is $K_1+K_2$.

  1. After the logical concatenation along the last dimension, compute the matrix-vector multiplication and add the bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markov\_emb}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When bias is None, $p_n=0$; when bias is passed, $p_n=\mathrm{bias}_n$, and it is shared across batches.

  2. Scale by temperature to obtain the input of the exponential function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperature}=\mathrm{None}\text{或}\mathrm{temperature}[0]=0,\\
     \mathrm{temperature}[0], & \text{其他情况},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Process the lower bound first, then the upper bound, and finally compute the Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clamp_low is None, $L=-C$; when clamp_low is passed, $L$ is its FLOAT32 value. When clamp_high is None, $H=C$; when clamp_high is passed, $H$ is its FLOAT32 value. Explicitly passing the agreed value also skips the corresponding truncation.

## Prototype

```python
cann_ops_nn.confidence_head_fused(
    hidden,
    weight,
    *,
    markov_emb=None,
    temperature=None,
    bias=None,
    clamp_low=None,
    clamp_high=None,
) -> Tensor
```

## Parameters

| Parameter | Parameter Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | Required | Feature to be projected, whose last dimension is K1. | torch.float16, torch.bfloat16 | (N, K1) or (B, N, K1) |
| weight | Tensor | Required | One-dimensional projection weight shared by all rows and batches, with the length of K1+K2. | Same as hidden | (K1+K2,) |
| markov_emb | Tensor | Optional | Logically concatenated with hidden along the last dimension; the leading dimensions are consistent with hidden. The default value is None, in which case K2=0. | Same as hidden | (N, K2) or (B, N, K2) |
| temperature | Tensor | Optional | Temperature coefficient used to determine T in the formula. When it is None or the current value is positive or negative zero, it is calculated as 1. | torch.float32 | (1,) |
| bias | Tensor | Optional | Bias used to determine p_n in the formula. When bias is None, no bias is added; when bias is passed, it is shared across batches along the N dimension. | torch.float32 | (N,) |
| clamp_low | float | Optional | Lower bound of the exponential input, corresponding to L in the formula. When clamp_low is None or is equal to -2147483648.0 after being converted to FLOAT32, no lower-bound truncation is performed. | - | - |
| clamp_high | float | Optional | Upper bound of the exponential input, corresponding to H in the formula. When clamp_high is None or is equal to 2147483648.0 after being converted to FLOAT32, no upper-bound truncation is performed. | - | - |

## Return Value

| Output Name | Output Type | Description | Data Type | Dimension(shape) |
| --- | --- | --- | --- | --- |
| out | Tensor | Confidence of each row, with the shape being hidden without the last dimension. | torch.float32 | (N,) or (B, N) |

## Constraints

- This API supports the Torch single-operator mode, and all tensors must be on the same NPU device.
- Valid basic formats and non-contiguous tensors are supported; FRACTAL_NZ is not supported.
- The data types of hidden, weight, and markov_emb must all be FLOAT16 or all be BFLOAT16; temperature, bias, and out are FLOAT32. The length of weight is K1+K2, the leading dimensions of markov_emb are consistent with hidden, the shape of bias is [N], and the shape of out is consistent with the shape of hidden without the last dimension.
- Each dimension, B*N, and K1+K2 must be in [0,UINT32_MAX]. The 2-dimensional input is interpreted as B=1.
- When K1+K2=0, the bias, temperature, optional truncation, and Sigmoid computation are still performed; when B=0 or N=0, the output is empty.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator mode call (eager):

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  hidden = torch.randn((2, 129, 33), dtype=torch.float16).npu()
  weight = torch.randn((40,), dtype=torch.float16).npu()
  markov_emb = torch.randn((2, 129, 7), dtype=torch.float16).npu()
  temperature = torch.tensor([2.0], dtype=torch.float32).npu()
  bias = torch.randn((129,), dtype=torch.float32).npu()

  out = cann_ops_nn.confidence_head_fused(
      hidden,
      weight,
      markov_emb=markov_emb,
      temperature=temperature,
      bias=bias,
      clamp_low=-60.0,
      clamp_high=60.0,
  )
  print(out.shape, out.dtype)
  ```
