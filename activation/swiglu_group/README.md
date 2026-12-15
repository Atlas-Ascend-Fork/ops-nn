# SwigluGroup

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 960DT系列产品</term> | √ |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：实现SwiGLU激活。输入`x`的最后一维被均分为`A`和`B`，计算`silu(A) * B`，直接输出与输入`x`相同数据类型的激活结果。

- 计算公式：

  $$
  y=silu(A) \times B
  $$

  当传入`clamp_limit`时：

  $$
  A=min(A, clamp\_limit)
  $$

  $$
  B=min(max(B, -clamp\_limit), clamp\_limit)
  $$

  当传入`weight`时：

  $$
  y=y \times weight
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 待计算的输入张量，最后一维被均分为两部分用于SwiGLU，需能被2整除。 | FLOAT16、BFLOAT16、FLOAT32 | ND |
| weight | 可选输入 | 每个token的权重，乘到SwiGLU结果上。元素个数需等于`x`除最后一维外的维度乘积。 | FLOAT32 | ND |
| group_index | 可选输入 | count模式下的分组token数量。 | INT64 | ND |
| y | 输出 | SwiGLU计算结果，数据类型与`x`一致，最后一维为`x`最后一维的一半，其余维度与`x`一致。 | FLOAT16、BFLOAT16、FLOAT32 | ND |
| clamp_limit | 可选属性 | 在激活前对A、B进行截断，默认值-1.0，传入-1.0表示不进行截断，启用截断时必须传入大于0的值。 | FLOAT | - |

## 约束说明

- 当传入`group_index`时，数据类型为INT64，为count模式分组token数，`group_index`中的值须大于等于0，实际处理行数为`group_index`所有元素之和与`bs`两者中的较小值（`bs`为`x`除最后一维外的维度乘积）。仅前`min(sum, bs)`行的计算结果写入`y`；元素之和小于`bs`（含和为0）时，`y`中其余行不被写出，内容为未定义（不保证保留原值或清零）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_swiglu_group](./examples/test_aclnn_swiglu_group.cpp) | 通过[aclnnSwigluGroup](./docs/aclnnSwigluGroup.md)接口方式调用SwigluGroup算子。 |
| GE图模式 | [test_geir_swiglu_group](./examples/test_geir_swiglu_group.cpp) | 通过[算子IR](./op_graph/swiglu_group_proto.h)构图方式调用SwigluGroup算子。 |
| PyTorch API | - | 通过[swiglu_group](./docs/torchapi_swiglu_group.md)接口调用SwigluGroup算子。 |
