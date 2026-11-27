# inplace_cross_entropy_sum_exp_and_index_logit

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

- API function: This operator is a fused operator (in-place update version) for the local computation segment of CrossEntropy in the vocab parallel (Tensor Parallelism) scenario. For the local logits of the TP rank split along the vocab dimension, after `all_reduce(MAX)` and before the `all_reduce(SUM)` of `predicted_logits` / `sum_exp_logits`, it completes in one step the logits shifting (subtracting the global maximum), the target out-of-bounds mask determination, the local target offset computation, the gather of the logit corresponding to the target, and the `exp` and the local sum along the vocab dimension. The difference from [cross_entropy_sum_exp_and_index_logit](../../cross_entropy_sum_exp_and_index_logit/docs/torchapi_cross_entropy_sum_exp_and_index_logit_en.md) is that `exp_logits` is no longer returned as an independent output but overwrites the input parameter `vocab_parallel_logits` in place, reducing the intermediate tensor materialization overhead. It is intended for training scenarios of large models with very large vocabularies.

- Formula:

  Let the local vocab shard of the current rank be `vocab_parallel_logits`, the global maximum logit be `global_logits_max`, and the vocab shard range be `[vocab_start_index, vocab_end_index)`. For each token `i` and each local vocab position `j`:

  $$
  target\_mask[i] = \begin{cases} 1, & target[i] < vocab\_start\_index \text{ 或 } target[i] \geq vocab\_end\_index \\ 0, & \text{otherwise} \end{cases}
  $$

  $$
  target\_offset[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ target[i] - vocab\_start\_index, & target\_mask[i] = 0 \end{cases}
  $$

  $$
  predicted\_logits[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ vocab\_parallel\_logits[i, target\_offset[i]] - global\_logits\_max[i], & target\_mask[i] = 0 \end{cases}
  $$

  $$
  vocab\_parallel\_logits[i, j] \leftarrow \exp\big(vocab\_parallel\_logits[i, j] - global\_logits\_max[i]\big)
  $$

  $$
  sum\_exp\_logits[i] = \sum_{j=0}^{V\_local-1} vocab\_parallel\_logits[i, j]
  $$

## Prototype

```python
cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit(
    vocab_parallel_logits,
    target,
    global_logits_max,
    vocab_start_index,
    vocab_end_index) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

>**Note:**<br>
>
>- Dimension meanings of the parameters: N (`prod(target.shape)`) indicates the total number of tokens after flattening, and V_local indicates the length of the local vocab shard of the current rank. The shape of 2-dimensional input is `[N, V_local]`, and the shape of 3-dimensional input is `[S, B, V_local]` (in this case, `N = S * B`).

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>vocab_parallel_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Local vocab shard logits of the current TP rank, which is vocab_parallel_logits in the formula. Non-contiguous tensors are supported, and the data format is ND. Empty tensors are not supported. After the call, it is overwritten in place by the exp result.</td>
        <td>float32, bfloat16</td>
        <td>2-dimension [N, V_local] or 3-dimension [S, B, V_local], where shape[:-1] must be consistent with target.shape</td>
    </tr>
    <tr>
        <td>target</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Global vocab index, which is target in the formula. Non-contiguous tensors are supported, the data format is ND, and the values are non-negative integers. Empty tensors are not supported.</td>
        <td>int32</td>
        <td>shape consistent with vocab_parallel_logits.shape[:-1], with the flattened N in the range [1, 32K]</td>
    </tr>
    <tr>
        <td>global_logits_max</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Global maximum logit obtained after all_reduce(MAX), which is global_logits_max in the formula. Non-contiguous tensors are supported, and the data format is ND. Empty tensors are not supported.</td>
        <td>Same as vocab_parallel_logits</td>
        <td>shape same as target</td>
    </tr>
    <tr>
        <td>vocab_start_index</td>
        <td>int</td>
        <td>Required</td>
        <td>Start index (global) of the vocab shard of the current rank, which is vocab_start_index in the formula. Must satisfy vocab_start_index greater than or equal to 0</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>vocab_end_index</td>
        <td>int</td>
        <td>Required</td>
        <td>End index (global) of the vocab shard of the current rank, which is vocab_end_index in the formula. Must satisfy vocab_end_index > vocab_start_index and vocab_end_index - vocab_start_index == V_local.</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Return Value

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>Output Name</th>
    <th>Output Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>predicted_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Result of subtracting global_max from the logit corresponding to target, which is predicted_logits in the formula. The corresponding position is 0 when target is not in the shard of the current rank.</td>
        <td>float32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>sum_exp_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Sum of the local exp(logits - global_max) along the last dimension, which is sum_exp_logits in the formula.</td>
        <td>float32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>target_offset</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>target - vocab_start_index, which is target_offset in the formula. It is set to 0 when target is not in the shard of the current rank.</td>
        <td>int32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>target_mask</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Vocab out-of-bounds mask, where 1 indicates that target is not in the shard of the current rank and 0 indicates that it is, which is target_mask in the formula.</td>
        <td>int32</td>
        <td>Same as target.shape</td>
    </tr>
</tbody>
</table>

## Constraints

- This API supports training scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- **In-place semantics**: `vocab_parallel_logits` is both an input and an output. After the call, it is overwritten in place by exp(vocab_parallel_logits - global_logits_max). exp_logits is obtained from `vocab_parallel_logits` after the call, and its dtype follows the input. The operator returns four outputs, excluding exp_logits.
- `vocab_parallel_logits` supports only 2-dimension `[N, V_local]` or 3-dimension `[S, B, V_local]`, and `shape[:-1]` must be exactly consistent with `target.shape` and `global_logits_max.shape`.
- V_local alignment constraint: for `bfloat16` input, V_local must be a multiple of 16; for `float32` input, V_local must be a multiple of 8.
- Range of N (`prod(target.shape)`): [1, 32K]; range of V_local: [16, 200K].
- The operator does not support empty tensor inputs.
- vocabParallelLogits supports non-contiguous input, and exp_logits is a non-contiguous output. The row stride of a non-contiguous `vocab_parallel_logits` (stride[0] for 2D, stride[1] for 3D) must be >= V_local. as_strided views with overlapping rows are forbidden.

## Deterministic/Batch Consistency

- Deterministic computation is supported by default.
- Batch consistency is supported by default.

## Examples

- Single-operator mode call (eager):

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # Parameter settings (2-dimension [N, V_local])
    N = 4096
    V_local = 37888
    vocab_start_index = 0
    vocab_end_index = V_local

    # Generate random data and send it to the NPU
    vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.bfloat16).npu()
    target = torch.randint(vocab_start_index, vocab_end_index, (N,), dtype=torch.int32).npu()
    # global_logits_max usually comes from the cross-rank all_reduce(MAX); here, the local max is used for simulation
    global_logits_max = vocab_parallel_logits.to(torch.float32).max(dim=-1)[0].to(torch.bfloat16).contiguous()

    # Call the inplace_cross_entropy_sum_exp_and_index_logit operator
    # Return four outputs (predicted, sum_exp, offset, mask)
    # exp_logits = the vocab_parallel_logits after the call (in-place carrier)
    predicted_logits, sum_exp_logits, target_offset, target_mask = \
        cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit(
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        )
    # exp_logits is now in vocab_parallel_logits
    exp_logits = vocab_parallel_logits
    ```

- Graph mode (torchair) call:

    ```python
    import torch
    import torch_npu
    import torchair
    import cann_ops_nn


    class InplaceFwdModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(
            self,
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        ):
            return cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit(
                vocab_parallel_logits,
                target,
                global_logits_max,
                vocab_start_index,
                vocab_end_index,
            )


    def inplace_cross_entropy_sum_exp_and_index_logit_test():
        # Parameter settings (2-dimension [N, V_local])
        N = 256
        V_local = 16
        vocab_start_index = 0
        vocab_end_index = V_local

        vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.float32).npu()
        target = torch.randint(vocab_start_index, vocab_end_index, (N,), dtype=torch.int32).npu()
        global_logits_max = vocab_parallel_logits.max(dim=-1)[0].contiguous()

        model = InplaceFwdModel()
        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        predicted_logits, sum_exp_logits, target_offset, target_mask = model(
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        )


    if __name__ == "__main__":
        inplace_cross_entropy_sum_exp_and_index_logit_test()
    ```
