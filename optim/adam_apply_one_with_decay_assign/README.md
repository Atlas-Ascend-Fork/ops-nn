# AdamApplyOneWithDecayAssign

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 960DT系列产品</term>       | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：对模型中的一个参数（如权重）完成 Adam 优化算法的单步计算和原地更新。算子包含 11 个输入和 3 个输出，支持广播。
- 输出端口名 `input1`、`input2`、`input3` 与对应输入同名（GE inplace 别名），分别表示更新后的二阶矩、一阶矩和待更新参数；调用后原输入值被覆盖。
- 计算公式：

$out\_input1 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$out\_input2 = input2 \times mul0\_x + input0 \times mul1\_x$

$out\_input3 = input3 - \left(\frac{out\_input2}{\sqrt(out\_input1) + add2\_y} + input3 \times mul4\_x\right) \times input4$

- 广播规则：`input0`、`input1`、`input2`、`input3` 必须能够广播到一个公共形状。由于 `input1`、`input2`、`input3` 是原地更新状态，它们的形状必须分别等于该公共形状；`input0` 可以广播到该形状。三个输出的形状均为公共形状。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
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
    </tr></thead>
<tbody>
    <tr><td>input0</td><td>输入</td><td>梯度，对应公式中的 input0。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input1</td><td>输入</td><td>二阶矩。与同名输出共享 Device 内存，计算后被覆盖。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input2</td><td>输入</td><td>一阶矩。与同名输出共享 Device 内存，计算后被覆盖。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input3</td><td>输入</td><td>待更新参数。与同名输出共享 Device 内存，计算后被覆盖。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input4</td><td>输入</td><td>学习率，对应公式中的 input4。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul0_x</td><td>输入</td><td>一阶矩衰减系数 beta1。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul1_x</td><td>输入</td><td>一阶矩梯度系数 1-beta1。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul2_x</td><td>输入</td><td>二阶矩衰减系数 beta2。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul3_x</td><td>输入</td><td>二阶矩梯度系数 1-beta2。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul4_x</td><td>输入</td><td>权重衰减系数 weight，对应公式中的 mul4_x。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>add2_y</td><td>输入</td><td>数值稳定项 epsilon，加在二阶矩平方根上。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input1</td><td>输出</td><td>更新后的二阶矩，对应 out_input1；与输入 input1 为 inplace 别名。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input2</td><td>输出</td><td>更新后的一阶矩，对应 out_input2；与输入 input2 为 inplace 别名。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input3</td><td>输出</td><td>更新后的参数，对应 out_input3；与输入 input3 为 inplace 别名。</td><td>BFLOAT16、FLOAT16、FLOAT</td><td>ND</td></tr>
</tbody></table>

## 约束说明

- 所有输入和输出的数据类型必须一致，仅支持 BFLOAT16、FLOAT16、FLOAT，数据格式为 ND。
- `input4`、`mul0_x`、`mul1_x`、`mul2_x`、`mul3_x`、`mul4_x`、`add2_y` 必须为 rank 0 标量或元素数为 1 的张量。
- 合法值域为：`input4 > 0`、`mul0_x > 0`、`mul2_x > 0`、`mul1_x` 和 `mul3_x` 属于 `[0, 1]`、`mul4_x >= 0`、`add2_y > 0`。
- `input0`～`input3` 必须可广播到公共形状，且原地状态 `input1`、`input2`、`input3` 的形状必须等于公共形状。不可广播或状态形状不匹配时，InferShape/Tiling 返回失败并记录 GE 错误日志。
- 支持动态 Shape 和动态 Rank；未知维使用 `-1`，未知 Rank 使用 `-2`。实际执行前形状必须具体化，并满足上述广播及原地更新约束。具体 Rank 和维度上限同时受 GE 与 Broadcast 框架约束。
- 输入和输出应为连续 ND 张量；非连续视图需先转换为连续张量。不支持包含零长度维的空 Tensor。七个超参数支持 rank 0 标量，`input0`～`input3` 也可在符合公共形状与原地约束时使用标量。
- FLOAT16/BFLOAT16 输入在核内提升为 FLOAT32 完成中间计算，再转换回输入类型。调用方应避免使 `out_input1 < 0` 或分母为零的输入；此类情况以及 NaN/Inf 输入会按设备 Sqrt、Div 等运算规则传播特殊值，不属于正常 Adam 更新值域。
- GE 图模式中，`RunGraph` 返回成功后才可读取输出；Graph、Session 以及输入输出 Tensor 的生命周期必须覆盖整个调用过程。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:---|:---|:---|
| GE图模式 | [test_geir_adam_apply_one_with_decay_assign](./examples/test_geir_adam_apply_one_with_decay_assign.cpp) | 通过[算子IR](./op_graph/adam_apply_one_with_decay_assign_proto.h)构图方式调用 AdamApplyOneWithDecayAssign 算子。 |
