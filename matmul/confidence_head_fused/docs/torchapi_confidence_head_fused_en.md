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

- API functions: `hidden` and the optional `markov_emb` are logically concatenated along the last dimension, multiplied by `weight` as a matrix-vector product, and added with the optional `bias`. After temperature scaling, optional truncation, and the Sigmoid computation, the confidence of each row is output. The data types of the matrix multiplication accumulation, post-processing, and output are FLOAT32.
- Computation formula:

  The following uses a 3D input as an example. For a 2D input, the batch subscript $b$ is omitted. $K_1$ is the length of the last dimension of hidden. When markov_emb is None, $K_2=0$. Otherwise, $K_2$ is the length of the last dimension of markov_emb. The length of weight is $K_1+K_2$.

  1. After the logical concatenation along the last dimension, compute the matrix-vector product and add the bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markov\_emb}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When bias is None, $p_n=0$. When bias is passed, $p_n=\mathrm{bias}_n$, shared across all batches.

  2. Scale by the temperature to obtain the input of the exponential function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperature}=\mathrm{None}\text{ or }\mathrm{temperature}[0]=0,\\
     \mathrm{temperature}[0], & \text{other cases},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Handle the lower limit first, then the upper limit, and finally compute the Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     Here, $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clamp_low is None, $L=-C$. When clamp_low is passed, $L$ is its FLOAT32 value. When clamp_high is None, $H=C$. When clamp_high is passed, $H$ is its FLOAT32 value. Explicitly passing the convention value also skips the corresponding truncation.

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

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | Required | Feature to be projected, with the last dimension K1. | torch.float16, torch.bfloat16 | (N, K1) or (B, N, K1) |
| weight | Tensor | Required | 1D projection weight shared by all rows and batches, with length K1+K2. | Same as hidden | (K1+K2,) |
| markov_emb | Tensor | Optional | Logically concatenated with hidden along the last dimension. The leading dimensions are the same as those of hidden. The default value is None, in which case K2=0. | Same as hidden | (N, K2) or (B, N, K2) |
| temperature | Tensor | Optional | Temperature coefficient, used to determine T in the formula. When it is None or the current value is positive or negative zero, it is computed as 1. | torch.float32 | (1,) |
| bias | Tensor | Optional | Bias, used to determine p_n in the formula. When bias is None, no bias is added. When bias is passed, it is shared across all batches along the N dimension. | torch.float32 | (N,) |
| clamp_low | float | Optional | Lower limit of the exponential input, corresponding to L in the formula. When clamp_low is None or equals -2147483648.0 after conversion to FLOAT32, the lower-limit truncation is not performed. | - | - |
| clamp_high | float | Optional | Upper limit of the exponential input, corresponding to H in the formula. When clamp_high is None or equals 2147483648.0 after conversion to FLOAT32, the upper-limit truncation is not performed. | - | - |

## Return Value

| Output | Type | Description | Data Type | Shape |
| --- | --- | --- | --- | --- |
| out | Tensor | Confidence of each row. Its shape is the shape of hidden without the last dimension. | torch.float32 | (N,) or (B, N) |

## Constraints

- This API supports Torch single-operator calling. All tensors must be on the same NPU device.
- Valid basic formats and non-contiguous tensors are supported. FRACTAL_NZ is not supported.
- hidden, weight, and markov_emb must have the same data type, either all FLOAT16 or all BFLOAT16. temperature, bias, and out are FLOAT32. The length of weight is K1+K2, the leading dimensions of markov_emb are the same as those of hidden, bias has shape [N], and out has the same shape as hidden without the last dimension.
- Each dimension, B*N, and K1+K2 must be within [0,UINT32_MAX]. A 2D input is interpreted as B=1.
- When K1+K2=0, the bias, temperature, optional truncation, and Sigmoid computations are still performed. When B=0 or N=0, the output is empty.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator calling (eager)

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
