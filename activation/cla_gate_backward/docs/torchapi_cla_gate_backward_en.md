# cla_gate_backward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:36:31.997Z pushedAt=2026-11-25T07:56:35.112Z nl=2 -->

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

## Function

- Description:

  Fused operator that implements the backward gradient computation of the CLA (Cross-Layer Attention) gate merge. It takes the input upstream gradient G = ∂L/∂O, the two raw Attention outputs O_g/O_l, and the two gate logits z_g/z_l, and computes and returns four gradients in one call: the two Attention output gradients (dO_g, dO_l) and the two gate logits gradients (dz_g, dz_l). This API does not perform gradient quantization: the output retains the input precision (BF16/FP16), and no FP8 gradients are generated. The backward operator does not receive the forward Sigmoid intermediate results; s_g/s_l are recomputed inside the operator.

- Formula:

  Let T be the number of tokens on this rank, N the number of attention heads, and D the value head dim.

  **Phase 1: Sigmoid recomputation (recomputed within the operator, FP32 domain)**

  - Head-wise Sigmoid gating for the two paths and their derivative terms (z_g and z_l are the two gate logits):

    $$
    s\_g = \sigma(z\_g), \qquad s\_l = \sigma(z\_l), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
    $$

  **Phase 2: Attention output gradients (element-wise chain rule, s_g/s_l broadcast along dimension D)**

  $$
  dO\_g = G \odot s\_g, \qquad dO\_l = G \odot s\_l
  $$

  **Phase 3: Gate logits gradients (chain rule + Sigmoid derivative, sum_d reduces only along head_dim D, not across tokens or heads)**

  $$
  dz\_g = \left( \sum_{d=0}^{D-1} G \odot O\_g \right) \odot s\_g \odot (1 - s\_g), \qquad
  dz\_l = \left( \sum_{d=0}^{D-1} G \odot O\_l \right) \odot s\_l \odot (1 - s\_l)
  $$

  - The products G⊙O_g/G⊙O_l and the reduction along D are both performed in the FP32 domain (completed in a single pass, with no extra memory round trips) to reduce accumulated reduction error.
  - No division/exponential overflow paths. NaN/Inf inputs propagate according to IEEE semantics (no special protection required).

## Prototype

```python
cann_ops_nn.cla_gate_backward(
    grad_merged,
    global_attn,
    local_attn,
    global_gate_logits,
    local_gate_logits,
    *,
    input_attn_layout="TND",
) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_merged` | Tensor | Required | Gradient back-propagated from the output projection to the gate merge, corresponding to `G` in the formula. Supports non-contiguous tensors. Does not support empty tensors. | `torch.float16`, `torch.bfloat16` | 3D `[T, N, D]`, `N ∈ [1, 128]`, `D` supports only 128 or 256 |
| `global_attn` | Tensor | Required | Forward Global/CLA branch attention output, corresponding to `O_g` in the formula. Supports non-contiguous tensors. Does not support empty tensors. | `torch.float16`, `torch.bfloat16`, with the data type consistent with grad_merged | 3D `[T, N, D]`, exactly identical to `grad_merged` |
| `local_attn` | Tensor | Required | Forward Local/SWA branch attention output, corresponding to `O_l` in the formula. Supports non-contiguous tensors. Does not support empty tensors. | `torch.float16`, `torch.bfloat16`, with the data type consistent with grad_merged | 3D `[T, N, D]`, exactly identical to `grad_merged` |
| `global_gate_logits` | Tensor | Required | Forward Global gate logits, corresponding to `z_g` in the formula. Supports non-contiguous tensors. Does not support empty tensors. | `torch.float16`, `torch.bfloat16`, with the data type consistent with grad_merged | 2D `[T, N]`, `T` and `N` consistent with the first two dimensions of the three-way TND inputs |
| `local_gate_logits` | Tensor | Required | Forward Local gate logits, corresponding to `z_l` in the formula. Supports non-contiguous tensors. Does not support empty tensors. | `torch.float16`, `torch.bfloat16`, with the data type consistent with grad_merged | 2D `[T, N]`, exactly identical to `global_gate_logits` |
| `input_attn_layout` | str | Optional | Layout format string of the input tensors. Currently only `"TND"` is supported. Default value: `"TND"`. | - | - |

## Return Values

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_global_attn_out` | Tensor | Required | Gradient of the Global attention branch, corresponding to `dO_g` in the formula. | Same as `global_attn` | Same as `global_attn` |
| `grad_local_attn_out` | Tensor | Required | Gradient of the Local attention branch, corresponding to `dO_l` in the formula. | Same as `local_attn` | Same as `local_attn` |
| `grad_global_gate_logits_out` | Tensor | Required | Gradient of the Global gate logits, corresponding to `dz_g` in the formula. | Same as `global_gate_logits` | Same as `global_gate_logits` |
| `grad_local_gate_logits_out` | Tensor | Required | Gradient of the Local gate logits, corresponding to `dz_l` in the formula. | Same as `local_gate_logits` | Same as `local_gate_logits` |

## Constraints

- This API supports training use cases.
- This API can be called in single-operator mode.
- The operator does not support empty tensors; non-contiguous tensors are supported.
- `N` is in the range `[1, 128]`; the value of `D` can only be 128 or 256.

## Deterministic Computation

- Defaults to a deterministic implementation.

## Examples

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # Construct inputs: three-path TND inputs [T, N, D], two-path gate logits [T, N], with the dtype required to be consistent
  grad_merged = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  global_attn = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  local_attn = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  global_gate_logits = torch.randn(8, 64, dtype=torch.bfloat16).npu()
  local_gate_logits = torch.randn(8, 64, dtype=torch.bfloat16).npu()

  grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out = \
      cann_ops_nn.cla_gate_backward(
          grad_merged, global_attn, local_attn,
          global_gate_logits, local_gate_logits,
          input_attn_layout="TND",
      )
  print(grad_global_attn_out.shape, grad_global_attn_out.dtype)
  print(grad_local_attn_out.shape, grad_local_attn_out.dtype)
  print(grad_global_gate_logits_out.shape, grad_global_gate_logits_out.dtype)
  print(grad_local_gate_logits_out.shape, grad_local_gate_logits_out.dtype)
  ```
