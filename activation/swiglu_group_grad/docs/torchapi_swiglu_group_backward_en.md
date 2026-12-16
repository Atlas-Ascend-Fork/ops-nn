# swiglu_group_backward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:44:31.593Z pushedAt=2026-11-25T07:56:35.196Z nl=2 -->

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

  Performs backward gradient computation for the ClampedSwiGLU activation function. Recomputes the clamp mask and sigmoid from the upstream gradient `grad_output` and the forward input `x`, and outputs `grad_x` and the optional `grad_weight`. The underlying implementation calls `aclnnSwigluGroupGrad`.

- Formula:

  Forward decomposition: `x` is split in half along the hidden dimension to obtain the gate branch `g` and the up branch `u`; optional clamp produces `g̃ = min(c, g)` and `ũ = clip(u, −c, c)`; `SiLU(g̃) = g̃·σ(g̃)`; the forward output is `y = SiLU(g̃)·ũ·w_t`.

  Symbol description:

  - `s = σ(g̃)`: the sigmoid value of `g̃`;
  - `f = SiLU(g̃) = g̃·s`: the SiLU value of `g̃`;
  - `c`: the clamp threshold, that is, `clamp_limit`.

  To avoid `∞·0`, the SiLU derivative uses the following numerically rewritten form:

  $$
  silu'(g̃) = s + f − f·s
  $$

  Taking the partial derivative of the gate branch yields `dg`:

  $$
  dg = grad\_output \cdot silu'(g̃) \cdot ũ \cdot w_t \cdot I(g < c) \cdot m_r
  $$

  Taking the partial derivative of the up branch yields `du`:

  $$
  du = grad\_output \cdot f \cdot w_t \cdot I(−c < u < c) \cdot m_r
  $$

  `dg` and `du` are concatenated along the last dimension to form the return value `grad_x`; `grad_weight` is obtained by summing `grad_output` and `y_origin` over the hidden dimension (`y_origin` is the forward activation value `SiLU(g̃)·ũ` without `w_t`, consistent with the definition of the underlying `aclnnSwigluGroupGrad`):

  $$
  grad\_weight = \Sigma(grad\_output \cdot y\_origin) \text{ along hidden dim}
  $$

  where `I` is the indicator function for the open interval (mask=0 at boundary values), `m_r` is the group_index mask, and `w_t` is the broadcast of weight.

## Prototype

```python
torch.ops.cann_ops_nn.swiglu_group_backward(
    grad_output,
    x,
    *,
    weight=None,
    y_origin=None,
    group_index=None,
    clamp_limit=-1.0,
) -> (Tensor, Tensor?)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_output`| Tensor | Required | Upstream gradient. | `torch.float16`, `torch.bfloat16`, `torch.float32`| 1-8 dimensions |
| `x`| Tensor | Required | Forward input, containing the gate and up branches. | `torch.float16`, `torch.bfloat16`, `torch.float32`| 1-8 dimensions; the last dimension is `2 * grad_output.shape[-1]`.|
| `weight`| Tensor | Optional | MoE top-k routing weights. Defaults to all ones. | `torch.float32`| The number of elements equals the number of elements in `grad_output` excluding the last dimension. |
| `y_origin`| Tensor | Optional | Forward activation value `SiLU(g̃)·ũ`, which is not multiplied by weight. In automatic backward, when weight requires gradients, the forward result generated with `weight=None` is used. | Same as `grad_output` | The last dimension is the same as `grad_output`; the number of elements in non-last dimensions equals that of `grad_output`. |
| `group_index`| Tensor | Optional | Token count index of each group. Defaults to all rows being valid. | `torch.int64`| One-dimensional |
| `clamp_limit`| float | Optional | Clamp limit. The default `-1.0` indicates no clamping. Must be greater than 0 when enabled. | - | - |

## Return Values

| Parameter | Type | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- |
|`grad_x`| Tensor | Gradient of x. | Same as `grad_output` | Same as `x` |
| `grad_weight`| Tensor | Gradient of weight, returned when weight is provided (regardless of whether y_origin is provided); otherwise `None`. | `torch.float32`| Same as `weight` |

## Constraints

- This API can be called in single-operator mode and TorchAir graph mode.
- `grad_output`, `x`, `weight`, `y_origin`, and `group_index` must all be NPU tensors; optional tensors can be set to `None`.
- `weight` can be provided alone, in which case both `grad_x` and `grad_weight` are computed; `y_origin` can only be provided together with `weight` and does not affect whether `grad_weight` is returned.
- The total number of elements in the non-tail axes of `grad_output` equals that of `x`, and `x.shape[-1]` must equal `2 * grad_output.shape[-1]`.
- When `group_index` is not empty, it must be a 1-D non-empty tensor (G > 0).
- `clamp_limit` must be `-1.0` or greater than `0.0`; `-1.0` indicates no clamping.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  # Example: ClampedSwiGLU backward with the hidden dimension split in half in single-operator mode, outputting grad_x and grad_weight
  # grad_output: upstream gradient, shape (8, 128); x: forward input, last dimension must be 2 * 128=256 (first 128 columns are gate, last 128 columns are up)
  grad_output = torch.randn(8, 128, dtype=torch.float16).npu()
  x = torch.randn(8, 256, dtype=torch.float16).npu()
  # weight: MoE routing weight, shape (8, 1), one scalar per row; y_origin: forward activation value not multiplied by weight, must have the same shape as grad_output (random numbers here are for illustration only)
  weight = torch.ones(8, 1, dtype=torch.float32).npu()
  y_origin = torch.randn(8, 128, dtype=torch.float16).npu()
  # group_index: number of tokens in each group, [8] indicates a single group with all 8 rows valid
  group_index = torch.tensor([8], dtype=torch.int64).npu()

  # clamp_limit=7.0: enable clamp, threshold c=7.0 (-1.0 indicates no truncation)
  grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
      grad_output, x, weight=weight, y_origin=y_origin,
      group_index=group_index, clamp_limit=7.0)
  # Expected output: grad_x shape (8, 256), dtype float16; grad_weight shape (8, 1), dtype float32
  print(grad_x.shape, grad_x.dtype)
  print(grad_weight.shape, grad_weight.dtype)
  ```

- Call in graph mode (torchair):

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  # Example: ClampedSwiGLU backward with the hidden dimension split in half in TorchAir graph mode, outputting only grad_x
  class Model(torch.nn.Module):
      def forward(self, grad_output, x):
          # clamp_limit=-1.0: clamp not enabled; weight/y_origin not passed, so grad_weight is not returned
          grad_x, _ = torch.ops.cann_ops_nn.swiglu_group_backward(
              grad_output, x, clamp_limit=-1.0)
          return grad_x

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  # grad_output: upstream gradient, shape (8, 128); x: forward input, last dimension must be 2 * 128=256
  grad_output = torch.randn(8, 128, dtype=torch.float16).npu()
  x = torch.randn(8, 256, dtype=torch.float16).npu()
  # Expected output: grad_x shape (8, 256), dtype float16
  grad_x = model(grad_output, x)
  ```
