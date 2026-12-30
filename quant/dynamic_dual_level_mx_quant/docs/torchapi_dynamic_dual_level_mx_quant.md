# dynamic_dual_level_mx_quant

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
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

- 接口功能：`cann_ops_nn.dynamic_dual_level_mx_quant`执行目的数据类型为FLOAT4_E2M1的MX二级量化。只对尾轴进行量化，先按`level0_block_size`执行一级量化输出`level0_scale`，再将一级量化结果按`level1_block_size`执行二级量化输出`level1_scale`，并按`round_mode`转换为FLOAT4_E2M1输出`y`。支持可选的smooth scale融合乘法。底层封装[aclnnDynamicDualLevelMxQuant](aclnnDynamicDualLevelMxQuant.md)和[aclnnDynamicDualLevelMxQuantV2](aclnnDynamicDualLevelMxQuantV2.md)。
- 计算公式：
  - 若提供`smooth_scale`，先执行`x = x * smooth_scale`（沿尾轴广播逐元素乘法）。
  - 将`x`在尾轴上按$k_0=level0\_block\_size$分组：

    $$
    input\_max_i = \max_i(|x_i|)
    $$

    $$
    level0\_scale_i = \frac{input\_max_i}{6}
    $$

    $$
    temp_i = cast\_to\_x\_type\left(\frac{x_i}{level0\_scale_i}\right)
    $$

  - 将`temp`在尾轴上按$k_1=level1\_block\_size$分组，根据`scale_alg`计算`level1_scale`：
    - `scale_alg=0`（OCP Microscaling Formats (Mx) Specification）：$shared\_exp_i = \lfloor log_2(\max_i(|temp_i|)) \rfloor - 2$，$level1\_scale_i = 2^{shared\_exp_i}$。
    - `scale_alg=1`（ceil向上取整）：$S_{fp32} = \max_i(|temp_i|) / 6$，对其无偏指数向上取整得到$level1\_scale_i = 2^{E_{int}}$。
    - `scale_alg=2`（Dynamic Dtype Range）：$S_{fp32} = \max_i(|temp_i|) / Amax(DType)$，其中$Amax(DType)$由`dst_type_max`指定，取0.0时使用FLOAT4_E2M1的最大值6；`dst_type_max`为0.0、6.0或7.0时按BF16尾数高位进位方式向上取整，其它取值时仅正规数且尾数大于0时指数加1，得到$level1\_scale_i = 2^{E_{int}}$。
  - 量化输出：

    $$
    y_i = cast\_to\_FP4\_E2M1\left(\frac{temp_i}{level1\_scale_i}, round\_mode\right)
    $$

## 函数原型

```python
cann_ops_nn.dynamic_dual_level_mx_quant(
    x,
    smooth_scale=None,
    *,
    round_mode="rint",
    level0_block_size=512,
    level1_block_size=32,
    scale_alg=0,
    dst_type_max=0.0
) -> (Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待量化的输入Tensor，对应公式中的$x_i$。 | float16、bfloat16 | 1~7维；最后一维为偶数 |
| smooth_scale | Tensor | 可选 | 可选的smooth scale乘法因子，对应公式中的smooth_scale；不传入时不执行smooth scale运算，默认值为None。 | float16、bfloat16 | 1维，`[N]`，N等于`x`最后一维长度 |
| round_mode | str | 可选 | 二级量化元素转换的舍入模式，支持"rint"、"round"和"floor"，默认值为"rint"。 | str | - |
| level0_block_size | int | 可选 | 一级量化块大小，当前仅支持512，默认值为512。 | int | - |
| level1_block_size | int | 可选 | 二级量化块大小，当前仅支持32，默认值为32。 | int | - |
| scale_alg | int | 可选 | `level1_scale`计算算法，0表示OCP Microscaling Formats (Mx) Specification，1表示ceil向上取整，2表示Dynamic Dtype Range，默认值为0。 | int | - |
| dst_type_max | float | 可选 | 目标数据类型最大值Amax(DType)，仅在`scale_alg=2`时生效；取0.0或[6.0, 12.0]范围内的值，取0.0时使用FLOAT4_E2M1的最大值6，默认值为0.0。 | float | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 量化结果，对应公式中的$y_i$，每字节打包2个FLOAT4_E2M1元素。 | uint8 | `x.shape[:-1] + [x.shape[-1] // 2]` |
| level0_scale | Tensor | 必选 | 一级量化缩放因子，对应公式中的$level0\_scale_i$。 | float32 | `x.shape[:-1] + [ceil(x.shape[-1] / 512)]` |
| level1_scale | Tensor | 必选 | 二级量化缩放因子，对应公式中的$level1\_scale_i$；每个E8M0对应一个`level1_block_size=32`的量化块，按2个E8M0为一个对齐对存储。 | float8_e8m0fnu | `x.shape[:-1] + [ceil(x.shape[-1] / 64), 2]` |

## 约束说明

- 该接口支持训练和推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- `x`需为NPU Tensor，仅支持1~7维，最后一维需为偶数；不支持空Tensor。
- `smooth_scale`提供时需与`x`位于同一NPU设备、数据类型与`x`一致，且为1维、长度等于`x`最后一维；不提供时不做smooth scale运算。
- 当`scale_alg`不为2时，`dst_type_max`必须为0.0。
- 输出`y`、`level0_scale`和`level1_scale`的数据格式均为ND；`level1_scale`的末两维为`[ceil(x.shape[-1] / 64), 2]`，即先按`level1_block_size=32`计算`ceil(x.shape[-1] / 32)`个E8M0缩放因子，再按2个一组对齐存储，所需缩放因子个数为奇数时末尾补0。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # x最后一维为偶数，且满足level0/level1分块要求
  x = torch.randn(2, 512, dtype=torch.bfloat16).npu()
  smooth_scale = torch.ones(512, dtype=torch.bfloat16).npu()

  # 调用二级MX量化接口
  y, level0_scale, level1_scale = cann_ops_nn.dynamic_dual_level_mx_quant(
      x, smooth_scale, round_mode="rint", scale_alg=0)
  print(y.shape, level0_scale.shape, level1_scale.shape)
  # torch.Size([2, 256]) torch.Size([2, 1]) torch.Size([2, 8, 2])
  ```

- TorchAir图模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  @torch.compile(backend="npu")
  def run(x, smooth_scale):
      # 在图模式中调用二级MX量化接口
      return cann_ops_nn.dynamic_dual_level_mx_quant(
          x, smooth_scale, round_mode="rint", scale_alg=0)

  x = torch.randn(2, 512, dtype=torch.bfloat16).npu()
  smooth_scale = torch.ones(512, dtype=torch.bfloat16).npu()
  y, level0_scale, level1_scale = run(x, smooth_scale)
  print(y.shape, level0_scale.shape, level1_scale.shape)
  ```
