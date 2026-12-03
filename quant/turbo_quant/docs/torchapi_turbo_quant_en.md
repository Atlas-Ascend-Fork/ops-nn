# turbo_quant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:37:45.345Z pushedAt=2026-11-25T07:56:35.653Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

- Description: `turbo_quant` normalizes the KV latent of MLA by token and quantizes it into 4-bit codebook indexes, and returns the L2 norm of each token. The input `latent` must have completed signed Hadamard rotation and must not be normalized in advance. The underlying implementation is aclnnTurboQuant.

- Formula:

  1. Compute the L2 norm of each token:

      $$
      scale_i = norm_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
      $$

  2. Normalize with `norm_i`:

      $$
      u_{i,d} = latent_{i,d} / scale_i
      $$

  3. Select the nearest 4-bit index based on the midpoint of adjacent codebook centroids:

      $$
      nibble_{i,d} = \sum_{b=0}^{14} [u_{i,d} \ge (centroids_b + centroids_{b+1}) / 2]
      $$

  4. Pack the indexes of two adjacent dimensions into one byte. The low nibble stores the index of the even dimension, and the high nibble stores the index of the odd dimension:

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

You can also directly call the registered PyTorch operator:

```python
torch.ops.cann_ops_nn.turbo_quant(latent, centroids)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| latent | Tensor | Required | Input latent, corresponding to `latent` in the formula. latent must have completed signed Hadamard rotation and not be normalized. | float32 | `[numTokens, 512]` |
| centroids | Tensor | Required | 16 Lloyd-Max codebook centroids in ascending order, corresponding to `centroids` in the formula. | float32 | `[16]` |

## Return Values

| Output | Output Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Quantization result after packing two 4-bit indexes, corresponding to `y` in the formula, with the low nibble first. | uint8 | `[numTokens, 256]` |
| scale | Tensor | Required | L2 norm of each token, corresponding to `scale` in the formula. | float16 | `[numTokens]` |

## Constraints

- Inputs and outputs must be on the NPU. Non-contiguous tensors are not supported.
- This API supports both training and inference use cases.
- This API is only supported for single-operator mode calls and is not supported for TorchAir graph mode calls.

## Deterministic Computation

It defaults to a deterministic implementation.

## Examples

- Single-operator mode call (eager)

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # latent must have completed the signed Hadamard rotation and not be normalized.
    latent = torch.randn((2, 512), dtype=torch.float32).npu()
    # centroids must be 16 center points sorted in ascending order.
    centroids = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).npu()
    y, scale = cann_ops_nn.turbo_quant(latent, centroids)
    print("y:============", y.shape, y.cpu())
    print("scale:============", scale.shape, scale.cpu())
    ```
