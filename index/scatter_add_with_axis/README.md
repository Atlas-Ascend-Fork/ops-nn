# ScatterAddWithAxis

简体中文 | [English](./README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

沿指定轴将 `updates` 中的元素累加到 `var`。对 `indices` 中的每个坐标，保留非轴维度的坐标，将轴维度的坐标替换为该处的索引值，得到目标位置。重复索引对应的更新依次累加，未命中的位置保持原值。

例如，`var = [10, 20, 30]`，`indices = [1, 1, -1]`，`updates = [1, 2, 3]`，`axis = 0` 时，结果为 `[10, 23, 33]`。

## 参数说明

下表列出图模式算子原型支持的数据类型。令 $r$ 为 `var` 的维数，$n$ 为指定轴的长度。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `var` | 输入 | 待更新的张量。 | FLOAT16、BFLOAT16、FLOAT、INT32、INT8、UINT8 | ND |
| `indices` | 输入 | 索引值须在 $[-n,n)$ 内。负索引加 $n$ 后使用。任一索引越界时，在写入前报错。 | INT32、INT64 | ND |
| `updates` | 输入 | 待累加的值，类型与 `var` 相同。 | FLOAT16、BFLOAT16、FLOAT、INT32、INT8、UINT8 | ND |
| `axis` | 必选属性 | 指定索引轴，范围为 $[-r,r)$。负轴加 $r$ 后使用。 | INT | - |
| `var` | 输出 | 形状和类型与输入 `var` 相同。共享存储时原地更新，存储独立时保留输入原值。 | FLOAT16、BFLOAT16、FLOAT、INT32、INT8、UINT8 | ND |

## 约束说明

- 三个输入张量的维数必须相同。每个维度上，`indices` 的长度不得超过 `updates` 的长度。
- 除指定轴外，`indices` 在各维度上的长度不得超过 `var` 在对应维度上的长度。
- 整数累加溢出时，结果按 `var` 的数据类型位宽回绕。例如，INT32 的最大值加 1 得到 INT32 的最小值。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_scatter_add_with_axis](./examples/test_geir_scatter_add_with_axis.cpp) | 使用[算子原型](./op_graph/scatter_add_with_axis_proto.h)构图，验证负轴、负索引和重复索引。 |
