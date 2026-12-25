# InplaceApplyRMSProp

## 产品支持情况

| 产品 | 是否支持 |
|:-----------------------------------------|:------:|
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

`InplaceApplyRMSProp`是RMSProp自适应学习率优化器的参数更新算子。每次迭代就地更新三个状态张量，分别为权重`var`、梯度平方的滑动平均值`ms`和动量`mom`。三个输出分别返回同名输入的更新结果。

本算子支持GE图模式调用，无独立的`aclnn`接口。

计算公式如下：

$$
\begin{aligned}
\text{ms}_t &= \rho \cdot \text{ms}_{t-1} + (1 - \rho) \cdot \text{grad}^2 \\
\text{mom}_t &= \text{momentum} \cdot \text{mom}_{t-1} +
\frac{\text{lr} \cdot \text{grad}}{\sqrt{\text{ms}_t + \epsilon}} \\
\text{var}_t &= \text{var}_{t-1} - \text{mom}_t
\end{aligned}
$$

其中，`lr`为学习率，`rho`为衰减系数，`momentum`为动量系数，`epsilon`为数值稳定性常数。

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出/属性</th>
<th>描述</th>
<th>数据类型</th>
<th>数据格式</th>
</tr>
</thead>
<tbody>
<tr>
<td>var</td>
<td>输入</td>
<td>待更新的权重张量，对应公式中的var，就地更新。形状和数据类型与ms、mom、grad一致。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>ms</td>
<td>输入</td>
<td>梯度平方的滑动平均值，对应公式中的ms。调用方须保证各元素非负，结果就地更新。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>mom</td>
<td>输入</td>
<td>动量缓冲区，对应公式中的mom，就地更新。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>输入</td>
<td>学习率，对应公式中的lr。形状为{1}的一维ND张量。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>rho</td>
<td>输入</td>
<td>衰减系数，对应公式中的rho。形状为{1}的一维ND张量，建议取值范围为[0, 1)。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>momentum</td>
<td>输入</td>
<td>动量系数，对应公式中的momentum。形状为{1}的一维ND张量。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>epsilon</td>
<td>输入</td>
<td>数值稳定性常数，对应公式中的epsilon。形状为{1}的一维ND张量。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>输入</td>
<td>当前梯度张量，对应公式中的grad。形状和数据类型与var一致。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>var</td>
<td>输出</td>
<td>更新后的参数，就地写回对应的输入var。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>ms</td>
<td>输出</td>
<td>更新后的梯度平方滑动平均，就地写回对应的输入ms。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>mom</td>
<td>输出</td>
<td>更新后的动量缓冲区，就地写回对应的输入mom。</td>
<td>FLOAT、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>use_locking</td>
<td>可选属性</td>
<td>兼容性属性，默认值为false。并发更新要求见下文约束说明。</td>
<td>BOOL</td>
<td>-</td>
</tr>
</tbody>
</table>

## 约束说明

- `var`、`ms`、`mom`和`grad`的形状和数据类型须一致，维数范围为1至8。调用方须保证`ms`各元素非负。负值可能导致结果为NaN。
- 动态形状可用`-1`表示未知维度，用`-2`表示未知维数。执行时须提供具体形状，各维度大小均为非负整数。
- 状态张量和`grad`可以为空。此时三个输出也为空，四个标量输入仍须各含一个元素。
- `lr`、`rho`、`momentum`和`epsilon`的形状须为`{1}`，数据类型与`var`一致。`rho`的建议取值范围为[0, 1)。
- 所有输入须为内存连续的ND张量，支持的数据类型为FLOAT、FLOAT16和BFLOAT16。
- 当`epsilon`为NaN或小于等于$2^{-126}$时，公式中取$2^{-126}$。
- 对于FLOAT和BFLOAT16输入，当梯度绝对值超过约$1.84 \times 10^{19}$时，更新结果可能溢出或偏离公式的数学值。
- `use_locking`的取值不影响计算结果。无论取值如何，并发写入同一组状态张量时均须由调用方同步。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [GE图模式调用示例](./examples/test_geir_inplace_apply_rms_prop.cpp) | 构建GE图并读取更新后的三个状态张量。输入、输出和属性见[算子IR定义](./op_graph/inplace_apply_rms_prop_proto.h)。 |

在<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>上，可通过TensorFlow的`ApplyRMSProp`或`ResourceApplyRMSProp`更新`var`、`ms`和`mom`。当前无ACLNN、PyTorch、ONNX或融合规则接口。
