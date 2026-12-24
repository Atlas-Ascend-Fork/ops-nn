# chunk_loss

## 产品支持情况

<!-- npu="960" id7 -->
- <term>Ascend 960DT系列产品</term>：不支持
<!-- end id7 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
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

融合计算一个分块的语言模型头投影和交叉熵，无需保存完整的logits。设$Z=hidden\,weight^T$，$I$为标签不等于`ignore_index`的行集合。

$$
m_i=\max_j Z_{ij},\quad s_i=\sum_j\exp(Z_{ij}-m_i),\quad
loss=\alpha\sum_{i\in I}(m_i+\log s_i-Z_{i,labels_i}).
$$

## 函数原型

```python
loss, softmax_max, softmax_sum, dh = cann_ops_nn.chunk_loss(
    hidden, weight, labels, alpha=1.0, ignore_index=-100
)
```

## 参数说明

M为分块内的token数，H为隐藏层维度，V为词表大小。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | 必选 | 隐藏状态。 | float16、bfloat16 | `[M, H]` |
| weight | Tensor | 必选 | 投影权重，数据类型须与hidden一致。 | float16、bfloat16 | `[V, H]` |
| labels | Tensor | 必选 | 标签值为ignore_index或[0, V)内的整数。 | int64 | `[M]` |
| alpha | float | 可选 | 损失乘子，默认为1.0，转换为float32后仍须为有限正数。 | float | - |
| ignore_index | int | 可选 | 忽略的标签值，默认为-100。 | int | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| loss | Tensor | 必选 | 乘以alpha后的交叉熵之和。 | float32 | `[]` |
| softmax_max | Tensor | 必选 | 逐行最大值$m_i$。 | float32 | `[M]` |
| softmax_sum | Tensor | 必选 | 逐行稳定化指数和$s_i$。 | float32 | `[M]` |
| dh | Tensor | 必选 | loss对hidden的梯度，已包含alpha，数据类型与hidden一致。 | float16、bfloat16 | `[M, H]` |

只有loss参与自动求导。对于上游梯度q，隐藏层梯度为`q × dh`。需要权重梯度时，框架将前向统计量和q传给`chunk_loss_grad`。

## 约束说明

- 本接口用于训练场景，支持单算子模式（eager），暂不支持TorchAir图模式。
- 所有输入张量须在同一NPU上。M、H、V均为正数。支持非连续输入。
- 不支持投影偏置或标签平滑。调用方负责保证标签有效。
- 计算全局平均损失时，所有分块共用有效标签总数的倒数作为alpha，再将各块loss相加。全部标签均被忽略时，使用默认alpha，损失为零。
- 前向和权重反向的底层接口分别为[aclnnChunkLoss](aclnnChunkLoss.md)和[aclnnChunkLossBackward](../../chunk_loss_grad/docs/aclnnChunkLossBackward.md)。

## 确定性/Batch一致性

分块方式相同时，默认支持确定性计算。改变分块方式可能因浮点求和顺序不同产生舍入差异。

## 调用示例

### 单算子模式（eager）

按[安装说明](../../../torch_extension/README.md)安装扩展。以下示例使用整包，导入语句为`import cann_ops_nn as ops`。若使用`--ops=chunk_loss,chunk_loss_grad`按需构建且未指定厂商名，请将该行替换为`import cann_ops_nn_custom as ops`。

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

也可复用上述输入和统计量单独计算权重梯度。上游梯度为float32标量或形状为[1]的张量。

```python
with torch.no_grad():
    dw = ops.chunk_loss_grad(
        hidden, weight, labels, softmax_max, softmax_sum, torch.ones_like(loss),
        alpha=1 / 32, ignore_index=-100
    )
```
