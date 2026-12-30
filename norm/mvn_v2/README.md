# MVNV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 960DT系列产品</term>       | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：对4-D NCHW输入张量`x`沿`axes`指定的轴计算均值与方差，并执行归一化。

- 计算公式：

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

  其中，`mean`和`var`为`x`沿`axes`的均值和方差，`eps`直接加在标准差上。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 公式中的输入`x`，4-D NCHW张量，支持空Tensor。 | FLOAT16、FLOAT | NCHW |
| y | 输出 | 公式中的输出`y`，shape和数据类型与`x`相同。 | FLOAT16、FLOAT | NCHW |
| eps | 可选属性 | 公式中的`eps`，加在标准差上，默认值为`1e-9`。 | FLOAT | - |
| axes | 可选属性 | 规约轴列表，默认值为`[0, 2, 3]`；元素取值范围为`[-4, 4)`，负值表示`axis + 4`。 | INT64 | - |

## 约束说明

- `x`必须为4-D张量，`y`的shape和数据类型必须与`x`一致；数据类型仅支持FLOAT16、FLOAT，数据格式仅支持NCHW。
- `axes`未传入或为空列表时使用默认值`[0, 2, 3]`；重复轴按集合处理，顺序不影响结果。
- `eps`支持负值、NaN和Inf，按公式字面计算。
- 支持空Tensor：`x`任一维为0时，直接返回同shape的空Tensor，不执行计算。
- 支持动态shape：图上允许维为`-1`，执行前需推导为具体的4-D shape。
- FLOAT16输入在算子内部提升为FLOAT计算，输出转回FLOAT16。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | 通过算子IR定义[op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h)接入Graph Engine图模式。 |
