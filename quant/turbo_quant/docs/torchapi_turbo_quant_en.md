# turbo_quant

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

- API functions: `turbo_quant` normalizes the KV latent of MLA by token, quantizes it into 4-bit codebook indices, and returns the L2 norm of each token. The input `latent` must have completed the signed Hadamard rotation but must not be pre-normalized. The underlying `aclnnTurboQuant` API is encapsulated.

- Computation formula:

  1. Compute the L2 norm of each token:

      $$
      scale_i = norm_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
      $$

  2. Normalize using `norm_i`:

      $$
      u_{i,d} = latent_{i,d} / scale_i
      $$

  3. Select the nearest 4-bit index based on the midpoint between adjacent codebook centers:

      $$
      nibble_{i,d} = \sum_{b=0}^{14} [u_{i,d} \ge (centroids_b + centroids_{b+1}) / 2]
      $$

  4. Pack the indices of two adjacent dimensions into one byte. The low nibble stores the even-dimension index, and the high nibble stores the odd-dimension index:

      $$
      y_{i,k} = nibble_{i,2k} \mathbin{|} (nibble_{i,2k+1} \ll 4)
      $$

## Prototype

```python
cann_ops_nn.turbo_quant(
    latent,
    centroids,
) -> (Tensor, Tensor)
```

You can also directly use the registered PyTorch operator:

```python
torch.ops.cann_ops_nn.turbo_quant(latent, centroids)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| latent | Tensor | Required | Input latent, corresponding to `latent` in the formula. It must have completed the signed Hadamard rotation and must not be normalized. | float32 | `[numTokens, 512]` |
| centroids | Tensor | Required | 16 Lloyd-Max codebook centers in ascending order, corresponding to `centroids` in the formula. | float32 | `[16]` |

## Return Value

| Output | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Quantization result after packing the two 4-bit indices, corresponding to `y` in the formula, with the low nibble first. | uint8 | `[numTokens, 256]` |
| scale | Tensor | Required | L2 norm of each token, corresponding to `scale` in the formula. | float16 | `[numTokens]` |

## Constraints

- The input and output must be on the NPU. Non-contiguous tensors are not supported.
- This API supports training and inference scenarios.
- This API supports only single-operator calling and does not support TorchAir graph mode calling.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator calling (eager)

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # latent must have completed the signed Hadamard rotation and must not be normalized
    latent = torch.randn((2, 512), dtype=torch.float32).npu()
    # centroids must be 16 centers in ascending order
    centroids = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).npu()
    y, scale = cann_ops_nn.turbo_quant(latent, centroids)
    print("y:============", y.shape, y.cpu())
    print("scale:============", scale.shape, scale.cpu())
    ```
