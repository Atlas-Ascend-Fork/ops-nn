# anti_hi_f4_quant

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

- 接口功能：`cann_ops_nn.anti_hi_f4_quant`对打包存储的HiFloat4（HiF4，S1P2格式，即1位符号位、1位指数位、2位尾数，每字节存储2个元素）输入`x`执行反量化。`scale`提供Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出由`dst_type`指定精度的浮点结果。底层封装[aclnnAntiHiF4Quant](aclnnAntiHiF4Quant.md)。
- 计算公式：

  $$
  y = \operatorname{dequant}(x, scale)
  $$

  其中`dequant`解码打包的HiFloat4元素，并使用`scale`中的三级缩放因子还原数值。

## 函数原型

```python
cann_ops_nn.anti_hi_f4_quant(
    x,
    scale,
    *,
    dst_type=27
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待反量化的打包HiFloat4输入，对应公式中的x；每字节存储2个HiF4元素，逻辑最后一维为`2 * x.shape[-1]`。 | uint8 | 2~7维；物理最后一维为32的倍数、倒数第二维为64的倍数 |
| scale | Tensor | 必选 | 三级缩放因子输入，对应公式中的scale；Ea、Eb、Ec打包存储为float32。 | float32 | 3~8维；`rank(scale) = rank(x) + 1`，最后一维固定为1 |
| dst_type | int | 可选 | 输出数据类型选择，1表示float16，27表示bfloat16，默认值为27。 | int | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 反量化结果，对应公式中的y。 | float16、bfloat16 | `x.shape[:-1] + [2 * x.shape[-1]]` |

## 约束说明

- 该接口支持训练和推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- `x`和`scale`需位于同一NPU设备；二者均需为连续Tensor，不支持非连续输入。
- 记`x`的逻辑形状（HiFloat4元素）为`X`，则`X[-1] = 2 * x.shape[-1]`，其余维与`x`一致。`X`的最后一维和倒数第二维均需为64的倍数。
- `scale`的前`rank(x) - 2`维与`X`对应维一致，最后一维固定为1。PER_CHANNEL对应沿最后一维量化（`axis=-1`）：`scale[-2] = ceil(X[-1] / 64)`且`scale[-3] = X[-2]`；PER_HEAD对应沿倒数第二维量化（`axis=-2`）：`scale[-2] = X[-1]`且`scale[-3] = ceil(X[-2] / 64)`。反量化时根据`scale`的形状判定模式：`scale[-2] == X[-1]`为PER_HEAD，`scale[-2] == ceil(X[-1] / 64)`为PER_CHANNEL。
- `dst_type`仅支持1和27，且输出`y`的数据类型需与`dst_type`对应。
- 支持空Tensor；非空Tensor场景下各维长度需大于0。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # x以uint8打包存储HiFloat4数据，逻辑形状为[2, 64, 64]
  x = torch.randint(0, 256, (2, 64, 32), dtype=torch.uint8).npu()
  # scale采用PER_CHANNEL布局：[2, 64, ceil(64 / 64), 1]
  scale = torch.ones((2, 64, 1, 1), dtype=torch.float32).npu()

  # 调用反量化接口，指定输出为bfloat16
  y = cann_ops_nn.anti_hi_f4_quant(x, scale, dst_type=27)
  print(y.shape, y.dtype)  # torch.Size([2, 64, 64]) torch.bfloat16
  ```

- TorchAir图模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  @torch.compile(backend="npu")
  def run(x, scale):
      # 在图模式中调用同一个接口
      return cann_ops_nn.anti_hi_f4_quant(x, scale, dst_type=27)

  x = torch.randint(0, 256, (2, 64, 32), dtype=torch.uint8).npu()
  scale = torch.ones((2, 64, 1, 1), dtype=torch.float32).npu()
  y = run(x, scale)
  print(y.shape, y.dtype)
  ```
