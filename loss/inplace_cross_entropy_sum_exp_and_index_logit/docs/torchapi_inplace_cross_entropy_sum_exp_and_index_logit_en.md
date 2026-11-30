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

- API functions: This operator is a fused operator (in-place update version) for the local CrossEntropy computation segment in the vocab parallel (Tensor Parallelism) scenario. For the TP-rank local logits split along the vocab dimension, after `all_reduce(MAX)` and before the `all_reduce(SUM)` of `predicted_logits`/`sum_exp_logits`, it completes in one call the logits shifting (subtracting the global maximum), the target out-of-range mask determination, the local target offset computation, the gather of the logits corresponding to the target, and the `exp` operation with the local summation along the vocab dimension. Unlike [cross_entropy_sum_exp_and_index_logit](../../cross_entropy_sum_exp_and_index_logit/docs/torchapi_cross_entropy_sum_exp_and_index_logit_en.md), `exp_logits` is no longer returned as an independent output. Instead, it overwrites the input parameter `vocab_parallel_logits` in place, reducing the intermediate tensor materialization overhead. It targets the training of large models with extremely large vocabularies.

- Computation formula:

  Let the local vocab shard on the current rank be `vocab_parallel_logits`, the global maximum logit be `global_logits_max`, and the vocab shard range be `[vocab_start_index, vocab_end_index)`. For each token `i` and each local vocab position `j`:

  $$
  target\_mask[i] = \begin{cases} 1, & target[i] < vocab\_start\_index \text{ or } target[i] \geq vocab\_end\_index \\ 0, & \text{otherwise} \end{cases}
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
>- Dimension meanings of the parameters: N (`prod(target.shape)`) indicates the total number of tokens after flattening, and V_local indicates the length of the local vocab shard on the current rank. The 2D input has shape `[N, V_local]`, and the 3D input has shape `[S, B, V_local]` (in this case, `N = S * B`).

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
    <th>Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Shape</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>vocab_parallel_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Local vocab shard logits of the current TP rank, corresponding to vocab_parallel_logits in the formula. Non-contiguous tensors and the ND data format are supported. Empty tensors are not supported. It is overwritten in place by the exp result after the call.</td>
        <td>float32, bfloat16</td>
        <td>2D [N, V_local] or 3D [S, B, V_local]. shape[:-1] must be the same as target.shape</td>
    </tr>
    <tr>
        <td>target</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Global vocab index, corresponding to target in the formula. Non-contiguous tensors and the ND data format are supported. The values are non-negative integers. Empty tensors are not supported.</td>
        <td>int32</td>
        <td>Same shape as vocab_parallel_logits.shape[:-1]. After flattening, the N range is [1, 32K]</td>
    </tr>
    <tr>
        <td>global_logits_max</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Global maximum logit obtained after all_reduce(MAX), corresponding to global_logits_max in the formula. Non-contiguous tensors and the ND data format are supported. Empty tensors are not supported.</td>
        <td>Same as vocab_parallel_logits</td>
        <td>Same shape as target</td>
    </tr>
    <tr>
        <td>vocab_start_index</td>
        <td>int</td>
        <td>Required</td>
        <td>Start index (global) of the vocab shard on the current rank, corresponding to vocab_start_index in the formula. vocab_start_index must be greater than or equal to 0.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>vocab_end_index</td>
        <td>int</td>
        <td>Required</td>
        <td>End index (global) of the vocab shard on the current rank, corresponding to vocab_end_index in the formula. vocab_end_index must be greater than vocab_start_index, and vocab_end_index - vocab_start_index must equal V_local.</td>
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
    <th>Output</th>
    <th>Type</th>
    <th>Required/Optional</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Shape</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>predicted_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Result of subtracting global_max from the logit corresponding to the target, corresponding to predicted_logits in the formula. When the target is not in the current rank shard, the value at the corresponding position is 0.</td>
        <td>float32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>sum_exp_logits</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Local summation of exp(logits - global_max) along the last dimension, corresponding to sum_exp_logits in the formula.</td>
        <td>float32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>target_offset</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>target - vocab_start_index, corresponding to target_offset in the formula. When the target is not in the current rank shard, the value is set to 0.</td>
        <td>int32</td>
        <td>Same as target.shape</td>
    </tr>
    <tr>
        <td>target_mask</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Vocab out-of-range mask. 1 indicates that the target is not in the current rank shard, and 0 indicates that it is, corresponding to target_mask in the formula.</td>
        <td>int32</td>
        <td>Same as target.shape</td>
    </tr>
</tbody>
</table>

## Constraints

- This API supports the training scenario.
- This API supports single-operator calling and TorchAir graph mode calling.
- **In-place semantics**: `vocab_parallel_logits` is both an input and an output. After the call, it is overwritten in place by exp(vocab_parallel_logits - global_logits_max). exp_logits is obtained from `vocab_parallel_logits` after the call, and its dtype follows the input. The operator returns four outputs and does not include exp_logits.
- `vocab_parallel_logits` supports only 2D `[N, V_local]` or 3D `[S, B, V_local]`, and `shape[:-1]` must be exactly the same as `target.shape` and `global_logits_max.shape`.
- V_local alignment constraint: for `bfloat16` input, V_local must be a multiple of 16. For `float32` input, V_local must be a multiple of 8.
- N (`prod(target.shape)`) range: [1, 32K]. V_local range: [16, 200K].
- The operator does not support empty tensor inputs.
- vocabParallelLogits supports non-contiguous input, and exp_logits is a non-contiguous output. The row stride of a non-contiguous `vocab_parallel_logits` (stride[0] for 2D, stride[1] for 3D) must be >= V_local. Overlapping as_strided views between rows are prohibited.

## Determinism/Batch Consistency

- Deterministic computation is supported by default.
- Batch consistency is supported by default.

## Examples

- Single-operator calling (eager)

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # Parameter settings (2D [N, V_local])
    N = 4096
    V_local = 37888
    vocab_start_index = 0
    vocab_end_index = V_local

    # Generate random data and send it to the NPU
    vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.bfloat16).npu()
    target = torch.randint(vocab_start_index, vocab_end_index, (N,), dtype=torch.int32).npu()
    # global_logits_max usually comes from the cross-rank all_reduce(MAX). The local max is used here for simulation.
    global_logits_max = vocab_parallel_logits.to(torch.float32).max(dim=-1)[0].to(torch.bfloat16).contiguous()

    # Call the inplace_cross_entropy_sum_exp_and_index_logit operator
    # Four outputs are returned (predicted, sum_exp, offset, mask)
    # exp_logits = vocab_parallel_logits after the call (in-place carrier)
    predicted_logits, sum_exp_logits, target_offset, target_mask = \
        cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit(
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        )
    # exp_logits now resides in vocab_parallel_logits
    exp_logits = vocab_parallel_logits
    ```

- Graph mode (torchair) calling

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
        # Parameter settings (2D [N, V_local])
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
