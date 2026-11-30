# cla_gate_backward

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

- API functions:

  A fused operator that computes the backward gradient of the CLA (Cross-Layer Attention) gate merge. The upstream gradient `G = ∂L/∂O`, the two original Attention outputs `O_g`/`O_l`, and the two gate logits `z_g`/`z_l` are taken as input, and four gradients are computed and returned in one call: the two Attention output gradients (`dO_g`, `dO_l`) and the two gate logits gradients (`dz_g`, `dz_l`). This API does not quantize gradients. The outputs keep the input precision (BF16/FP16), and no FP8 gradients are generated. The backward operator does not accept the forward Sigmoid intermediate results. `s_g`/`s_l` are recomputed inside the operator.

- Computation formula:

  Let `T` be the number of tokens on the current rank, `N` the number of Attention heads, and `D` the value head dimension.

  **Stage 1: Sigmoid recomputation (recomputed inside the operator, FP32 domain)**

  - Two head-wise Sigmoid gates and their derivative terms (`z_g` and `z_l` are the two gate logits):

    $$
    s\_g = \sigma(z\_g), \qquad s\_l = \sigma(z\_l), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
    $$

  **Stage 2: Attention output gradients (element-wise chain rule, `s_g`/`s_l` broadcast along the D axis)**

  $$
  dO\_g = G \odot s\_g, \qquad dO\_l = G \odot s\_l
  $$

  **Stage 3: Gate logits gradients (chain rule + Sigmoid derivative; `sum_d` reduces only along the head dimension D, not across tokens or heads)**

  $$
  dz\_g = \left( \sum_{d=0}^{D-1} G \odot O\_g \right) \odot s\_g \odot (1 - s\_g), \qquad
  dz\_l = \left( \sum_{d=0}^{D-1} G \odot O\_l \right) \odot s\_l \odot (1 - s\_l)
  $$

  - The products `G⊙O_g`/`G⊙O_l` and the reduction along D are all completed in the FP32 domain (within one pass, without extra memory round trips) to reduce the accumulated reduction error.
  - There is no division/exponent overflow path. NaN/Inf inputs propagate according to the IEEE semantics (no special protection is required).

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

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `grad_merged` | Tensor | Required | Gradient propagated back from the output projection to the gate merge, corresponding to `G` in the formula. Non-contiguous tensors are supported, and empty tensors are not. | `torch.float16`, `torch.bfloat16` | 3D `[T, N, D]`, where `D` supports only 128 or 256 |
| `global_attn` | Tensor | Required | Attention output of the forward Global/CLA branch, corresponding to `O_g` in the formula. Non-contiguous tensors are supported, and empty tensors are not. | `torch.float16`, `torch.bfloat16`. The data type is the same as that of `grad_merged`. | 3D `[T, N, D]`, identical to `grad_merged` |
| `local_attn` | Tensor | Required | Attention output of the forward Local/SWA branch, corresponding to `O_l` in the formula. Non-contiguous tensors are supported, and empty tensors are not. | `torch.float16`, `torch.bfloat16`. The data type is the same as that of `grad_merged`. | 3D `[T, N, D]`, identical to `grad_merged` |
| `global_gate_logits` | Tensor | Required | Forward global gate logits, corresponding to `z_g` in the formula. Non-contiguous tensors are supported, and empty tensors are not. | `torch.float16`, `torch.bfloat16`. The data type is the same as that of `grad_merged`. | 2D `[T, N]`, where `T` and `N` are the first two dimensions of the three TND inputs |
| `local_gate_logits` | Tensor | Required | Forward local gate logits, corresponding to `z_l` in the formula. Non-contiguous tensors are supported, and empty tensors are not. | `torch.float16`, `torch.bfloat16`. The data type is the same as that of `grad_merged`. | 2D `[T, N]`, identical to `global_gate_logits` |
| `input_attn_layout` | str | Optional | Layout format string of the input tensors. Currently, only `"TND"` is supported. The default value is `"TND"`. | - | - |

## Return Value

| Parameter | Type | Required/Optional | Description | Data Type | Shape |
| --- | --- | --- | --- | --- | --- |
| `grad_global_attn_out` | Tensor | Required | Gradient of the Global Attention branch, corresponding to `dO_g` in the formula. | Same as `global_attn` | Same as `global_attn` |
| `grad_local_attn_out` | Tensor | Required | Gradient of the Local Attention branch, corresponding to `dO_l` in the formula. | Same as `local_attn` | Same as `local_attn` |
| `grad_global_gate_logits_out` | Tensor | Required | Gradient of the global gate logits, corresponding to `dz_g` in the formula. | Same as `global_gate_logits` | Same as `global_gate_logits` |
| `grad_local_gate_logits_out` | Tensor | Required | Gradient of the local gate logits, corresponding to `dz_l` in the formula. | Same as `local_gate_logits` | Same as `local_gate_logits` |

## Constraints

- This API supports the training scenario.
- This API supports single-operator calling.
- The operator does not support empty tensors. Non-contiguous tensors are supported.
- `D` supports only 128 or 256.

## Deterministic Computation

- Deterministic computation is supported by default.

## Examples

- Single-operator calling:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # Construct inputs: three TND inputs [T, N, D] and two gate logits [T, N]. The dtypes must be the same.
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
