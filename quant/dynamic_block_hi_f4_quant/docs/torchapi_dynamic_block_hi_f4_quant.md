# dynamic_block_hi_f4_quant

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

- 接口功能：`cann_ops_nn.dynamic_block_hi_f4_quant`对输入Tensor沿-1轴和-2轴执行动态分块HiFloat4（HiF4）量化，基本块粒度为64。每64个元素块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出打包的HiFloat4结果（S1P2格式，即1位符号位、1位指数位、2位尾数，每字节2个元素）以及两个方向的缩放因子。底层封装[aclnnDynamicBlockHiF4Quant](aclnnDynamicBlockHiF4Quant.md)。
- 计算公式：

  $$
  y, scale1, scale2 = \operatorname{HiF4BlockQuant}(x, round\_mode, scale\_alg)
  $$

  其中`round_mode`指定量化舍入模式，`scale_alg`指定三级缩放因子的阈值策略，0表示标准阈值（4/2），1表示放宽阈值（3.75/1.875）。

## 函数原型

```python
cann_ops_nn.dynamic_block_hi_f4_quant(
    x,
    *,
    round_mode="rint",
    scale_alg=0
) -> (Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待量化的输入Tensor，对应公式中的x。 | float16、bfloat16 | 2~7维，且-1轴和-2轴长度均为64的倍数 |
| round_mode | str | 可选 | 量化舍入模式，仅支持"rint"和"trunc"，默认值为"rint"。 | str | - |
| scale_alg | int | 可选 | 缩放因子阈值策略，0表示标准阈值（4/2），1表示放宽阈值（3.75/1.875），默认值为0。 | int | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 量化后的HiFloat4结果，对应公式中的y，每字节打包2个S1P2元素。 | uint8 | `x.shape[:-1] + [x.shape[-1] // 2]` |
| scale1 | Tensor | 必选 | 沿-1轴方向的三级缩放因子，对应公式中的scale1，按float32打包存储。 | float32 | `x.shape[:-1] + [ceil(x.shape[-1] / 64), 1]` |
| scale2 | Tensor | 必选 | 沿-2轴方向的三级缩放因子，对应公式中的scale2，按float32打包存储。 | float32 | `x.shape[:-2] + [ceil(x.shape[-2] / 64), x.shape[-1], 1]` |

## 约束说明

- 该接口支持训练和推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- `x`需为NPU Tensor。
- 两种策略下生成的scale打包格式与反量化方式一致。
- 输出`y`和`scale1`、`scale2`的数据格式均为ND。
- 支持空Tensor；非空Tensor场景下各维长度需大于0。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # x的-1轴和-2轴均为64的倍数
  x = torch.randn(2, 128, 128, dtype=torch.float16).npu()

  # 调用双轴分块HiF4量化接口
  y, scale1, scale2 = cann_ops_nn.dynamic_block_hi_f4_quant(
      x, round_mode="rint", scale_alg=0)
  print(y.shape, scale1.shape, scale2.shape)
  # torch.Size([2, 128, 64]) torch.Size([2, 128, 2, 1]) torch.Size([2, 2, 128, 1])
  ```

- TorchAir图模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  @torch.compile(backend="npu")
  def run(x):
      # 在图模式中调用双轴分块HiF4量化接口
      return cann_ops_nn.dynamic_block_hi_f4_quant(x, round_mode="rint", scale_alg=0)

  x = torch.randn(2, 128, 128, dtype=torch.float16).npu()
  y, scale1, scale2 = run(x)
  print(y.shape, scale1.shape, scale2.shape)
  ```
