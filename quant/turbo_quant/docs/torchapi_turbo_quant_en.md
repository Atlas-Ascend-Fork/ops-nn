# turbo_quant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:37:45.345Z pushedAt=2026-11-25T07:56:35.653Z nl=2 -->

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
| latent | Tensor | Required | Input `latent` in the formula. Apply the signed Hadamard rotation before calling the operator. Leave L2 normalization to the operator. | FLOAT32 | `[numTokens, 512]` |
| centroids | Tensor | Required | The 16 Lloyd-Max codebook centroids, denoted by `centroids` in the formula. Values must be finite FLOAT32 numbers (excluding NaN and both infinities) in strictly increasing order. The API requires neither uniform spacing nor a narrower range. | FLOAT32 | `[16]` |

## Return Values

| Output | Output Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Packed indices, denoted by `y` in the formula. Each byte stores two 4-bit indices, with the first in the low nibble. | UINT8 | `[numTokens, 256]` |
| scale | Tensor | Required | L2 norm of each token, corresponding to `scale` in the formula. | FLOAT16 | `[numTokens]` |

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

    # Use the same random signs and orthogonal Hadamard matrix for both tokens.
    torch.manual_seed(0)
    x = torch.randn((2, 512), dtype=torch.float32)
    signs = 2 * torch.randint(0, 2, (512,)) - 1
    h2 = torch.tensor([[1, 1], [1, -1]], dtype=torch.float32)
    h = h2
    while h.size(0) < x.size(1):
        h = torch.kron(h, h2)
    # Scaling by 1/sqrt(512) preserves each token's L2 norm. The operator normalizes the tokens.
    latent = ((x * signs) @ (h / x.size(1) ** 0.5)).npu()

    # Use a Lloyd-Max codebook with nonuniform spacing.
    centroids = torch.tensor([
        -0.1209128, -0.0911112, -0.0711246, -0.0551360,
        -0.0413207, -0.0287497, -0.0170049, -0.0056868,
         0.0054729,  0.0168041,  0.0285761,  0.0410862,
         0.0549298,  0.0710182,  0.0911537,  0.1203780,
    ], dtype=torch.float32).npu()
    y, scale = cann_ops_nn.turbo_quant(latent, centroids)
    # Each byte of y packs two 4-bit indices. scale holds each token's L2 norm.
    print(y.shape, y.dtype)          # torch.Size([2, 256]) torch.uint8
    print(scale.shape, scale.dtype)  # torch.Size([2]) torch.float16
    ```
