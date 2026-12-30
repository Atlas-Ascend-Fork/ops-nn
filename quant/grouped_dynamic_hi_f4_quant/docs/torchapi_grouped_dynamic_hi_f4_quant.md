# grouped_dynamic_hi_f4_quant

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

- 接口功能：`cann_ops_nn.grouped_dynamic_hi_f4_quant`对二维分组输入`x`按`group_index`执行动态HiFloat4（HiF4）量化，量化粒度为64。输入按64个元素分块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，并结合`group_index`描述的分组结构输出打包的HiFloat4结果（S1P2格式，即1位符号位、1位指数位、2位尾数，每字节2个元素）及三级缩放因子。底层封装[aclnnGroupedDynamicHiF4Quant](aclnnGroupedDynamicHiF4Quant.md)。
- 计算公式：

  $$
  y, scale = \operatorname{GroupedHiF4Quant}(x, group\_index, scale\_alg)
  $$

  其中`group_index`描述分组行边界，`scale_alg`指定三级缩放因子的阈值策略，0表示标准阈值（4/2），1表示放宽阈值（3.75/1.875）。

## 函数原型

```python
cann_ops_nn.grouped_dynamic_hi_f4_quant(
    x,
    group_index,
    scale_alg=0
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待量化的二维分组输入Tensor，对应公式中的x。 | float16、bfloat16 | `[M, N]`，N为64的倍数 |
| group_index | Tensor | 必选 | 分组索引Tensor，对应公式中的group_index，采用非递减累计行边界描述分组，不支持空Tensor。 | int32 | `[groupNum]`，`groupNum > 0` |
| scale_alg | int | 可选 | 缩放因子阈值策略，0表示标准阈值（4/2），1表示放宽阈值（3.75/1.875），默认值为0。 | int | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 量化后的HiFloat4结果，对应公式中的y，每字节打包2个S1P2元素。 | uint8 | `[M, N // 2]` |
| scale | Tensor | 必选 | 三级缩放因子输出，对应公式中的scale，按float32打包存储；第一维按分组预留布局计算，M无需为64的倍数。 | float32 | `[M // 64 + groupNum, N, 1]` |

## 约束说明

- 该接口支持训练和推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- `x`和`group_index`需位于同一NPU设备。
- `group_index`中每个元素需大于0且不大于`M`，按非递减顺序排列，最后一个元素需等于`M`。
- `M`为`x.shape[0]`，无需为64的倍数；`scale`第一维按分组预留布局计算为`M // 64 + groupNum`（整除）。
- 两种策略下生成的scale打包格式与反量化方式一致。
- 输出`y`和`scale`的数据格式均为ND。
- 支持空Tensor（`group_index`除外）；非空Tensor场景下各维长度需大于0。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # 2维输入，最后一维为64的倍数
  x = torch.randn(256, 128, dtype=torch.float16).npu()
  # 累计行边界，表示2个分组，分别覆盖[0, 128)和[128, 256)
  group_index = torch.tensor([128, 256], dtype=torch.int32).npu()

  # 调用分组动态HiF4量化接口
  y, scale = cann_ops_nn.grouped_dynamic_hi_f4_quant(x, group_index, scale_alg=0)
  print(y.shape, scale.shape)  # torch.Size([256, 64]) torch.Size([6, 128, 1])
  ```

- TorchAir图模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  @torch.compile(backend="npu")
  def run(x, group_index):
      # 在图模式中调用分组动态HiF4量化接口
      return cann_ops_nn.grouped_dynamic_hi_f4_quant(x, group_index, scale_alg=0)

  x = torch.randn(256, 128, dtype=torch.float16).npu()
  group_index = torch.tensor([128, 256], dtype=torch.int32).npu()
  y, scale = run(x, group_index)
  print(y.shape, scale.shape)
  ```
