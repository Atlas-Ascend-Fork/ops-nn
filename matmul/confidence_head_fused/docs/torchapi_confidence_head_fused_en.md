# confidence_head_fused

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:08:28.814Z pushedAt=2026-11-25T07:56:35.417Z nl=2 -->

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

- Description: logically concatenate hidden and the optional markov_emb along the last dimension, perform matrix-vector multiplication with weight, add the optional bias, and after temperature scaling, optional truncation, and Sigmoid computation, output the confidence of each row. The data type of the matrix multiplication accumulation, post-processing, and output is FLOAT32.
- Formula:

  The following uses a three-dimensional input as an example; for a two-dimensional input, omit the batch subscript $b$. $K_1$ is the length of the last dimension of hidden. When markov_emb is None, $K_2=0$; otherwise, $K_2$ is the length of the last dimension of markov_emb. The length of weight is $K_1+K_2$.

  1. After logical concatenation along the last dimension, compute the matrix-vector multiplication and add bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markov\_emb}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When bias is None, $p_n=0$; when bias is passed in, $p_n=\mathrm{bias}_n$, and it is shared in each batch.

  2. Scale by temperature to obtain the input of the exponential function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperature}=\mathrm{None}\text{ or }\mathrm{temperature}[0]=0,\\
     \mathrm{temperature}[0], & \text{ other cases},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Handle the lower limit first, then the upper limit, and finally compute Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clamp_low is None, $L=-C$; when clamp_low is passed in, $L$ is its FLOAT32 value. When clamp_high is None, $H=C$; when clamp_high is passed in, $H$ is its FLOAT32 value. Explicitly passing in the agreed value also skips the corresponding truncation.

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

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | Required | Feature to be projected, with the last dimension being K1. | torch.float16, torch.bfloat16 | (N, K1) or (B, N, K1) |
| weight | Tensor | Required | One-dimensional projection weight shared by all rows and batches, with a length of K1+K2. | same as hidden | (K1+K2,) |
| markov_emb | Tensor | Optional | Logically concatenated with hidden along the last dimension; leading dimensions and hidden are consistent. The default value is None, in which case K2=0. | same as hidden | (N, K2) or (B, N, K2) |
| temperature | Tensor | Optional | Temperature coefficient, used to determine T in the formula. When it is None or the current value is positive or negative zero, it is computed as 1. | torch.float32 | (1,) |
| bias | Tensor | Optional | Bias, used to determine p_n in the formula. When bias is None, no bias is added; when bias is passed in, it is shared by the N dimension in each batch. | torch.float32 | (N,) |
| clamp_low | float | Optional | Lower limit of the exponent input, corresponding to L in the formula. When clamp_low is None or equals -2147483648.0 after conversion to FLOAT32, no lower-limit truncation is performed. | - | - |
| clamp_high | float | Optional | Upper limit of the exponent input, corresponding to H in the formula. When clamp_high is None or equals 2147483648.0 after conversion to FLOAT32, no upper-limit truncation is performed. | - | - |

## Return Values

| Output | Output Type | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- |
| out | Tensor | Confidence of each row, with the shape being hidden with the last dimension removed. | torch.float32 | (N,) or (B, N) |

## Constraints

- This API supports a Torch single-operator mode call. All tensors must be on the same NPU device.
- Legal basic formats and non-contiguous tensors are supported. FRACTAL_NZ is not supported.
- The data type of hidden, weight, and markov_emb must all be FLOAT16 or all be BFLOAT16; temperature, bias, and out are FLOAT32. The length of weight is K1+K2, the leading dimensions of markov_emb are consistent with hidden, the shape of bias is [N], and the shape of out is consistent with the shape of hidden after removing the last dimension.
- Each dimension, B*N, and K1+K2 must be in [0, UINT32_MAX]. A two-dimensional input is understood as B=1.
- When K1+K2=0, bias, temperature, optional truncation, and Sigmoid computation are still performed; when B=0 or N=0, the output is empty.

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

- Single-operator mode call (eager)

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
