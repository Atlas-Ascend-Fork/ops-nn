# quant_max

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:38:50.925Z pushedAt=2026-11-25T07:56:35.662Z nl=2 -->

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

- Description: `quant_max` computes the maximum value `amax` of `|x|` for each group defined by `group_list` (when `group_list=None`, the entire tensor is treated as a single group, that is, Per-Tensor), and outputs the quantization result `y`. When `scale` is passed in, static quantization is used; when it is not passed (`None`), dynamic quantization is used, in which case the quantization coefficient `y_scale` is additionally output. `amax` is always a required output. The underlying implementation wraps aclnnQuantMaxV2. For the detailed parameter contract, see [aclnnQuantMaxV2](aclnnQuantMaxV2.md).

- Formula:

  `group_list` splits `x` into `numGroups` (denoted as `G`) groups along dim-0. `group_list[g]` is the cumulative end position of the first `g+1` groups on dim-0 (cumsum semantics). For each group:

  $$
  a_g = \max\left(|x_g|\right)
  $$

  Static quantization (pass in `scale`, where `scale[g] = 1/s` is the reciprocal of the conventional quantization coefficient):

  $$
  q_g = scale[g], \qquad y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  Dynamic quantization (do not pass `scale`):

  $$
  q_g = \begin{cases}
  \dfrac{dstTypeMax}{a_g}, & a_g > 0 \\[4pt]
  0, & a_g = 0
  \end{cases}, \qquad
  y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  Output:

  $$
  amax[g] = a_g\ (\text{ constant output}), \qquad
  yScale[g] = \dfrac{1}{q_g}\ (\text{ dynamic quantized output only}), \qquad
  y = \mathrm{Concat}\left(y_0, \ldots, y_{G-1}\right)
  $$

## Prototype

```python
cann_ops_nn.quant_max(
    x,
    scale=None,
    group_list=None,
    *,
    round_mode,
    dst_type,
    dst_type_max=15.0,
) -> (Tensor, Tensor, Tensor)
```

You can also directly call the registered PyTorch operator:

```python
torch.ops.cann_ops_nn.quant_max(
    x, scale, group_list,
    round_mode=round_mode,
    dst_type=dst_type,
    dst_type_max=dst_type_max,
)
```

## Parameters

<table style="undefined;table-layout: fixed; width:1501px"><colgroup>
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
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Tensor to be quantized, corresponding to <code>x</code> in the formula.</td>
        <td>float32, float16, bfloat16</td>
        <td>2-8 dimensions</td>
    </tr>
    <tr>
        <td>scale</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Reciprocal of the quantization coefficient <code>s</code>, corresponding to <code>scale</code> in the formula. <code>None</code> indicates dynamic quantization (the coefficient is calculated in real time based on the group's <code>amax</code>); passing a value indicates static quantization.</td>
        <td>float32</td>
        <td><code>[numGroups]</code> (<code>[1]</code> for Per-Tensor)</td>
    </tr>
    <tr>
        <td>group_list</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Cumulative end position of each group of input <code>x</code> on dim-0 (cumsum semantics), corresponding to <code>group_list</code> in the formula. <code>None</code> indicates Per-Tensor.</td>
        <td>int64</td>
        <td><code>[numGroups]</code>, <code>numGroups ∈ [1, 384]</code></td>
    </tr>
    <tr>
        <td>round_mode</td>
        <td>str</td>
        <td>Required</td>
        <td>Rounding mode used when converting the quantization result to the target type. <code>dst_type=34</code> supports <code>"round"</code> and <code>"hybrid"</code>; <code>dst_type=35/36</code> supports only <code>"rint"</code>.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type</td>
        <td>int</td>
        <td>Required</td>
        <td>Quantized output type: <code>34</code> = HIFLOAT8, <code>35</code> = FLOAT8_E5M2, <code>36</code> = FLOAT8_E4M3FN.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type_max</td>
        <td>float</td>
        <td>Optional</td>
        <td>Maximum finite value of the target type. Only dynamic quantization participates in coefficient calculation. Value range <code>0 ~ 32768</code>, default <code>15.0</code>.</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Return Values

<table style="undefined;table-layout: fixed; width:1501px"><colgroup>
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
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Quantization result, corresponding to <code>y</code> in the formula. Its shape is consistent with <code>x</code>. When <code>dst_type=34</code>, it is <code>torch.uint8</code> carrying the HIFLOAT8 bit pattern (PyTorch has no native HIFLOAT8 type).</td>
        <td>uint8 (34), float8_e5m2 (35), float8_e4m3fn (36)</td>
        <td>Same as <code>x</code></td>
    </tr>
    <tr>
        <td>y_scale</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Quantization coefficient of <code>y</code> (<code>1/q</code>; under dynamic quantization it is <code>amax/dstTypeMax</code>), satisfying <code>x ≈ y × y_scale</code>. Output only for dynamic quantization; for static quantization, a placeholder tensor with shape <code>[0]</code> is returned (not written).</td>
        <td>float32</td>
        <td><code>[numGroups]</code> (<code>[0]</code> placeholder for static)</td>
    </tr>
    <tr>
        <td>amax</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Maximum absolute value of <code>x</code> in each group, corresponding to <code>amax</code> in the formula. Always output.</td>
        <td>Same as <code>x</code></td>
        <td><code>[numGroups]</code> (<code>[1]</code> for Per-Tensor)</td>
    </tr>
</tbody>
</table>

## Constraints

- The input and output must be located on the NPU. `scale`/`group_list` must be on the same device as `x`.
- The values of `group_list` (monotonically non-decreasing, within `[0, x.shape[0]]`, with the last value equal to `x.shape[0]`) are guaranteed by the caller, consistent with V1. The API does not perform synchronous D2H validation. Equal adjacent elements indicate an empty group.
- `dst_type_max` takes effect only for `dst_type=34`. For `35/36`, it is overridden within tiling to the type's maximum finite value (57344/448).
- This API supports both training and inference use cases.
- Supports single-operator mode (eager) and aclgraph capture/replay (`torch.npu.graph`). **TorchAir (GE) graph mode is not supported** (`torch.compile(backend="npu")`). In the current delivery form, the vendor operator information does not provide the kernel-lib and op_select_format fields required for graph compilation, so GE graph compilation falls back to TBE dynamic compilation and fails.

## Deterministic/Batch Consistency

Defaults to deterministic computation.

## Calling Instructions

- Single-operator mode call (eager)

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    x = (torch.randn((8192, 2048)) * 2).to(torch.bfloat16).npu()

    # Dynamic Per-Tensor: do not pass scale, calculate the coefficient in real time based on amax, and output y_scale
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, None, None, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("y:", y.shape, y.dtype)            # [8192, 2048] uint8 (HIFLOAT8 bit pattern)
    print("amax:", amax.shape, amax.dtype)   # [1] bfloat16
    print("y_scale:", y_scale.shape)          # [1] float32

    # Dynamic Per-Group: group_list is the cumulative end row of 48 groups
    group_list = torch.tensor([((i + 1) * 8192) // 48 for i in range(48)], dtype=torch.int64).npu()
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, None, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("amax:", amax.shape)               # [48] bfloat16
    print("y_scale:", y_scale.shape)          # [48] float32

    # Static quantization: pass in scale (= 1/s), do not output y_scale (return [0] placeholder)
    scale = torch.full((48,), 0.125, dtype=torch.float32).npu()
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, scale, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("static y_scale:", y_scale.shape)   # [0]
    ```

- aclgraph capture/replay

    ```python
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, y_scale, amax = torch.ops.cann_ops_nn.quant_max(
            x, None, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    graph.replay()   # Output is unreadable within the capture window; the result is valid after replay
    ```
