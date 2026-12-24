# chunk_loss

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Not supported
<!-- end id7 -->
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

Fuses the language model projection and cross-entropy loss for one chunk without storing the full logits. Let $Z=hidden\,weight^T$ and let $I$ contain the rows whose labels differ from `ignore_index`.

$$
m_i=\max_j Z_{ij},\quad s_i=\sum_j\exp(Z_{ij}-m_i),\quad
loss=\alpha\sum_{i\in I}(m_i+\log s_i-Z_{i,labels_i}).
$$

## Function Prototype

```python
loss, softmax_max, softmax_sum, dh = cann_ops_nn.chunk_loss(
    hidden, weight, labels, alpha=1.0, ignore_index=-100
)
```

## Parameters

M is the number of tokens in the chunk, H is the hidden size, and V is the vocabulary size.

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimensions (shape) |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | Required | Hidden states. | float16, bfloat16 | `[M, H]` |
| weight | Tensor | Required | Projection weights. The dtype must match hidden. | float16, bfloat16 | `[V, H]` |
| labels | Tensor | Required | Target indices equal to ignore_index or in [0, V). | int64 | `[M]` |
| alpha | float | Optional | Loss multiplier. Defaults to 1.0 and must remain finite and positive after conversion to float32. | float | - |
| ignore_index | int | Optional | Target index to ignore. Defaults to -100. | int | - |

## Returns

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimensions (shape) |
| --- | --- | --- | --- | --- | --- |
| loss | Tensor | Required | Sum of cross-entropy losses scaled by alpha. | float32 | `[]` |
| softmax_max | Tensor | Required | Row maximum $m_i$. | float32 | `[M]` |
| softmax_sum | Tensor | Required | Sum of shifted exponentials $s_i$. | float32 | `[M]` |
| dh | Tensor | Required | Gradient of loss with respect to hidden, including alpha. The dtype matches hidden. | float16, bfloat16 | `[M, H]` |

Only loss participates in autograd. For an upstream gradient q, the hidden gradient is q × dh. When weight requires gradients, autograd passes the saved statistics and q to `chunk_loss_grad`.

## Constraints

- This API supports training in eager mode. TorchAir graph mode is unsupported.
- All input tensors must be on the same NPU. M, H, and V must be positive. Non-contiguous inputs are supported.
- Projection bias and label smoothing are unsupported. The caller must validate the labels.
- For a global mean, set alpha to the reciprocal of the total number of valid labels across all chunks and sum the chunk losses. If all labels are ignored, use the default alpha for a zero loss.
- The forward and weight gradient kernels use [aclnnChunkLoss](aclnnChunkLoss_en.md) and [aclnnChunkLossBackward](../../chunk_loss_grad/docs/aclnnChunkLossBackward_en.md).

## Deterministic/Batch Consistency

Computation is deterministic by default for a fixed chunking scheme. Changing chunk boundaries can change the order of floating-point additions and introduce rounding differences.

## Example

### Eager mode

Follow the [installation instructions](../../../torch_extension/README_en.md). The example uses the full package with `import cann_ops_nn as ops`. For a selective build with `--ops=chunk_loss,chunk_loss_grad` and the default vendor name, replace that line with `import cann_ops_nn_custom as ops`.

```python
import torch
import torch_npu
import cann_ops_nn as ops

hidden = torch.randn(32, 128, device="npu", dtype=torch.float16, requires_grad=True)
weight = torch.randn(512, 128, device="npu", dtype=hidden.dtype, requires_grad=True)
labels = torch.randint(512, (32,), device="npu")
loss, softmax_max, softmax_sum, dh = ops.chunk_loss(
    hidden, weight, labels, alpha=1 / 32, ignore_index=-100
)
loss.backward()
assert hidden.grad.shape == hidden.shape
assert weight.grad.shape == weight.shape
```

To compute the weight gradient separately, reuse the inputs and statistics above. The upstream gradient is a float32 scalar or a tensor of shape [1].

```python
with torch.no_grad():
    dw = ops.chunk_loss_grad(
        hidden, weight, labels, softmax_max, softmax_sum, torch.ones_like(loss),
        alpha=1 / 32, ignore_index=-100
    )
```
