# AdamApplyOneWithDecay

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>         |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。

- 计算公式：

$output0 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$output1 = input2 \times mul0\_x + input0 \times mul1\_x$

$output2 = input3 - ((\frac{output1}{\sqrt{output0} + add2\_y}) + input3 \times mul4\_x) \times input4$

## 参数说明

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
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
    <tr>
    <td>input0</td>
    <td>输入</td>
    <td>梯度数据，公式中的input0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>输入</td>
    <td>二阶矩，公式中的input1。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>输入</td>
    <td>一阶矩，公式中的input2。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>输入</td>
    <td>待更新的参数，公式中的input3。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>输入</td>
    <td>学习率，公式中的input4，取值必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>输入</td>
    <td>β1系数，公式中的mul0_x，取值必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>输入</td>
    <td>1-β1系数，公式中的mul1_x，取值范围为[0,1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>输入</td>
    <td>β2系数，公式中的mul2_x，取值必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>输入</td>
    <td>1-β2系数，公式中的mul3_x，取值范围为[0,1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul4_x</td>
    <td>输入</td>
    <td>权重衰减系数，公式中的mul4_x，取值必须大于等于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>输入</td>
    <td>数值稳定项，公式中的add2_y，取值必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>输出</td>
    <td>更新后的二阶矩，公式中的output0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>输出</td>
    <td>更新后的一阶矩，公式中的output1。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output2</td>
    <td>输出</td>
    <td>更新后的参数，公式中的output2。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- 全部输入与输出的数据类型必须一致（与input0相同）。
- 前四个输入（input0至input3）的shape必须可广播到输出shape；三个输出shape相同，为前四个输入广播后的结果；其余7个输入（input4、mul0_x、mul1_x、mul2_x、mul3_x、mul4_x、add2_y）须为标量（单元素张量）。
- input4取值必须大于0；mul0_x、mul2_x取值必须大于0；mul1_x、mul3_x取值范围为[0,1]；mul4_x取值必须大于等于0；add2_y取值必须大于0。
- 输入与输出的shape维度上限为8（广播框架限制）。
- 支持动态Shape（-1）与动态Rank（-2）。
- 不支持空Tensor输入（存在零长度维、元素数为零的输入在Tiling阶段被拒绝）；rank为0的标量Tensor输入受支持（参与广播）。
- 不支持非连续Tensor输入，输入应为连续的ND格式张量。
- 算子为非原地更新：三个输出独立分配，无输入写回路径，调用后输入张量数据保持原值。
- 精度行为：FLOAT16、BFLOAT16输入经FP32中间量计算后写回原数据类型。
- 特殊值：对NaN/Inf输入按浮点运算规则传播，不做特殊处理；当output0为负或输入含NaN/Inf时，sqrt/除法按浮点规则产生NaN或Inf。
- shape不可广播或数据类型不一致的非法输入将导致调用失败，分别在InferShape/Tiling阶段被拒绝。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE图模式 | [test_geir_adam_apply_one_with_decay](./examples/test_geir_adam_apply_one_with_decay.cpp)   | 通过[算子IR](./op_graph/adam_apply_one_with_decay_proto.h)构图方式调用AdamApplyOneWithDecay算子。 |
