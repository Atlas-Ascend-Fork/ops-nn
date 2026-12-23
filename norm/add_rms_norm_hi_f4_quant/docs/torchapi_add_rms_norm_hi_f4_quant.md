# add_rms_norm_hi_f4_quant

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：`cann_ops_nn.add_rms_norm_hi_f4_quant`是Add、RMSNorm归一化与HiFloat4（HiF4）动态量化三者的融合接口。先将x1与x2逐元素相加得到s，对s做RMSNorm归一化，随后按HiF4三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4）量化，输出量化结果、加法结果、缩放因子以及标准差倒数。
- 计算公式：

  Add计算公式，其中s表示x1与x2逐元素相加的结果：

  $$
  s = x1 + x2
  $$

  RMSNorm归一化计算公式，其中N表示归一化轴（尾轴）的元素个数，$s_i$表示s在归一化轴上的第$i$个元素，gamma表示缩放参数，beta表示偏置参数，epsilon表示防止除零的小常数，rstd表示方差加epsilon后的平方根的倒数：

  $$
  variance = \frac{1}{N} \sum_{i=1}^{N} s_i^2
  $$

  $$
  rstd = \frac{1}{\sqrt{variance + epsilon}}
  $$

  $$
  y_{norm} = s \times rstd \times gamma + beta
  $$

  HiF4三层缩放量化计算公式，其中$Vmax_{64}$表示每个Block（64个元素）内的最大绝对值，$Vmax_{8}$表示每8个元素内的最大绝对值，$Vmax_{4}$表示每4个元素内的最大绝对值，$thd_{Eb}$和$thd_{Ec}$表示由scale_alg选定的比较阈值：

  $$
  E_a = \text{E6M2Encode}(Vmax_{64} \times \frac{1}{7})
  $$

  $$
  E_b = \begin{cases} 1 & \text{if } Vmax_8 \times E_a^{-1} \geq thd_{Eb} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  E_c = \begin{cases} 1 & \text{if } Vmax_4 \times E_a^{-1} \times 2^{-E_b} \geq thd_{Ec} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  y = \text{S1P2Encode}(y_{norm} \times E_a^{-1} \times 2^{-E_b} \times 2^{-E_c})
  $$

  当scale_alg=0（mse_first）时：

  $$
  thd_{Eb} = 4; \quad thd_{Ec} = 2
  $$

  当scale_alg=1（unbiased）时：

  $$
  thd_{Eb} = 3.75; \quad thd_{Ec} = 1.875
  $$

## 函数原型

```python
cann_ops_nn.add_rms_norm_hi_f4_quant(
    x1,
    x2,
    gamma,
    *,
    beta_optional=None,
    epsilon=1e-6,
    output_rstd=False,
    scale_alg=0
) -> Tensor, Tensor, Tensor, Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| x1 | Tensor | 必选 | 表示输入张量1，对应公式中的x1。 | float16、bfloat16 | 2~7维，尾轴为量化轴，且需为64的倍数 |
| x2 | Tensor | 必选 | 表示输入张量2，对应公式中的x2，shape和数据类型与x1一致。 | 与x1一致 | 与x1一致 |
| gamma | Tensor | 必选 | 表示RMSNorm缩放参数，对应公式中的gamma，轴长与x1尾轴一致。 | float16、bfloat16、float32 | [N]，N与x1尾轴一致 |
| beta_optional | Tensor | 可选 | 表示RMSNorm偏置参数，对应公式中的beta，默认值为None，表示不使用偏置。 | 与gamma一致 | [N]，与gamma一致 |
| epsilon | float | 可选 | 表示防止除零的小常数，对应公式中的epsilon，默认值为1e-6。 | float32 | - |
| output_rstd | bool | 可选 | 表示是否计算并输出rstd的真实值（RMS倒数），默认值为False；为False时不计算rstd，该输出保持为全零。 | bool | - |
| scale_alg | int | 可选 | 表示HiF4中Eb/Ec的比较阈值策略，默认值为0；取值为0时表示mse_first（mse最小门限，建议PTQ推理场景使用），取值为1时表示unbiased（无偏门限，建议训练场景使用）。 | int64 | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| y | Tensor | 必选 | 表示RMSNorm归一化并HiF4量化后的结果，S1P2编码，每2个4-bit元素打包为1个uint8。 | uint8 | x1.shape[:-1] + [ceil(x1尾轴/2)] |
| x | Tensor | 必选 | 表示x1与x2逐元素相加的和，对应公式中的s。 | 与x1一致 | 与x1一致 |
| scale | Tensor | 必选 | 表示三层缩放因子Ea、Eb、Ec的打包输出。 | float32 | x1.shape[:-1] + [ceil(x1尾轴/64), 1] |
| rstd | Tensor | 必选 | 表示RMS倒数，对应公式中的rstd；output_rstd为False时保持为全零。 | float32 | x1.shape[:-1] + [1] |

## 约束说明

- 该接口支持训练和推理场景下的前向计算使用，不提供反向接口。
- 该接口支持单算子模式和TorchAir图模式调用。
- 不支持非连续Tensor，x1、x2、gamma以及beta_optional（若提供）均必须为连续Tensor。
- 仅支持尾轴量化，x1尾轴的值必须为64的倍数。
- x1尾轴维度需与gamma以及beta_optional（若提供）的维度一致。
- gamma的数据类型需与x1一致或者为float32；beta_optional（若提供）的shape和数据类型需与gamma一致。
- 输出格式固定为S1P2（HiF4的4-bit元素格式），不支持配置。
- scale_alg的取值范围为{0, 1}。
- epsilon必须为float32精度下的有限正数。
- 支持空Tensor；若仅尾轴长度为0且output_rstd为True，则rstd输出元素为NaN。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # 创建输入，尾轴需为64的倍数
    x1 = torch.randn(2, 128, dtype=torch.float16).npu()
    x2 = torch.randn(2, 128, dtype=torch.float16).npu()
    gamma = torch.ones(128, dtype=torch.float16).npu()
    beta = torch.zeros(128, dtype=torch.float16).npu()

    # 调用add_rms_norm_hi_f4_quant执行算子计算
    y, x, scale, rstd = cann_ops_nn.add_rms_norm_hi_f4_quant(
        x1, x2, gamma,
        beta_optional=beta, epsilon=1e-6, output_rstd=True, scale_alg=0,
    )
    print(y.shape, x.shape, scale.shape, rstd.shape)
    ```

- 图模式（TorchAir）调用

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, gamma, beta):
        return cann_ops_nn.add_rms_norm_hi_f4_quant(
            x1, x2, gamma,
            beta_optional=beta, epsilon=1e-6, output_rstd=True, scale_alg=0,
        )

    x1 = torch.randn(2, 128, dtype=torch.float16).npu()
    x2 = torch.randn(2, 128, dtype=torch.float16).npu()
    gamma = torch.ones(128, dtype=torch.float16).npu()
    beta = torch.zeros(128, dtype=torch.float16).npu()

    y, x, scale, rstd = func(x1, x2, gamma, beta)
    print(y.shape, x.shape, scale.shape, rstd.shape)
    ```
