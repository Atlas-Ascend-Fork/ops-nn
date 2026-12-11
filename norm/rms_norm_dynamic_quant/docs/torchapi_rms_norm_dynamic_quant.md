# rms_norm_dynamic_quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：

    融合RMS Normalization与对称动态量化（INT8），封装aclnnRmsNormDynamicQuant。将输入x先做RMSNorm归一化（可选加smooth_scales缩放和beta偏置），再按行做动态INT8量化，输出INT8量化结果和FLOAT32的scale因子。

- 计算公式：

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma + beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  - 若smooth_scales不输入，则直接对RMSNorm输出做量化：

  $$
   scaleOut=row\_max(abs(y))/max\_val
  $$

  $$
   yOut=round(y/scaleOut)
  $$

  - 若输入smooth_scales，则先做smooth缩放再量化：

  $$
    input = y\cdot smooth\_scales
  $$

  $$
   scaleOut=row\_max(abs(input))/max\_val
  $$

  $$
   yOut=round(input/scaleOut)
  $$

  其中row\_max代表每行求最大值。max\_val在INT8时为127。

## 函数原型

```python
cann_ops_nn.rms_norm_dynamic_quant(x, gamma, smooth_scales=None, beta=None, *, epsilon=1e-6, dst_type=2)
    -> (Tensor y, Tensor scale)
```

## 参数说明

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
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>标准化过程中的源数据张量，公式中的x。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>(..., D)</td>
    </tr>
    <tr>
        <td>gamma</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>标准化过程中的权重张量，公式中的gamma。shape需与x最后一维一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>(D,)</td>
    </tr>
    <tr>
        <td>smooth_scales</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>量化过程中使用的smooth_scales张量，公式中的smooth_scales，shape和dtype需与gamma一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>(D,)</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>标准化过程中的偏置项，公式中的beta，shape和dtype需与gamma一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>(D,)</td>
    </tr>
    <tr>
        <td>epsilon</td>
        <td>float</td>
        <td>可选</td>
        <td>用于防止除0错误，公式中的epsilon，必须大于零。默认值：1e-6。</td>
        <td>FLOAT32</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type</td>
        <td>int</td>
        <td>可选</td>
        <td>输出y的数据类型枚举值。当前仅支持INT8量化，默认值：2。</td>
        <td>int</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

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
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>量化输出，公式中的yOut，shape与x一致。</td>
        <td>INT8</td>
        <td>(..., D)</td>
    </tr>
    <tr>
        <td>scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>量化scale因子，公式中的scaleOut，shape为x去掉最后一维。</td>
        <td>FLOAT32</td>
        <td>(...,)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- 输入`x`的最后一维必须小于等于8192，否则可能会出现精度问题。
- `x`不支持全0输入。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

  单算子模式下，`x`为shape[16, 64]的FP16随机张量，`gamma`为shape[64]的FP16全1张量，可选输入`smooth_scales`为shape[64]的FP16全1张量、`beta`为shape[64]的FP16全0张量；调用输出INT8量化结果`y`与FLOAT32的`scale`因子，并打印其值便于核对。

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # 输入x：shape[16, 64]的FP16随机张量；gamma：shape[64]的FP16全1张量
    rows, hidden = 16, 64
    x = torch.randn(rows, hidden, dtype=torch.float16).npu()
    gamma = torch.ones(hidden, dtype=torch.float16).npu()
    # 不带可选输入的调用（smooth_scales、beta均为None）
    # y, scale = cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    # 可选输入smooth_scales：shape[64]的FP16全1张量；beta：shape[64]的FP16全0张量
    smooth = torch.ones(hidden, dtype=torch.float16).npu()
    beta = torch.zeros(hidden, dtype=torch.float16).npu()
    # 带可选输入的调用，epsilon自定义
    y, scale = cann_ops_nn.rms_norm_dynamic_quant(
        x, gamma, smooth_scales=smooth, beta=beta, epsilon=1e-5)

    print("y: ", y)
    print("scale: ", scale)
    ```

- 图模式（torchair）调用

  图模式下通过`torch.compile`（NPU后端）将算子封装进`func`函数整图编译执行，与单算子模式等价；`x`为shape[4, 64]的FP16随机张量，`gamma`为shape[64]的FP16全1张量，输出含义与单算子模式相同。

    ```python
    import torch, torch_npu, cann_ops_nn

    # 图模式（torchair）：与单算子模式等价，经torch.compile整图编译执行
    @torch.compile(backend="npu")
    def func(x, gamma):
        return cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    # 输入x：shape[4, 64]的FP16随机张量；gamma：shape[64]的FP16全1张量
    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()
    y, scale = func(x, gamma)
    print("y: ", y)
    print("scale: ", scale)
    ```
