# ActiveRotatedFilter

简体中文 | [English](./README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | × |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

按旋转索引表重排卷积核元素，为每次旋转生成一组卷积核。

将方向、高度和宽度三个维度按行优先顺序展平为长度$E=AHW$的维度。设$o$为输出通道索引，$i$为输入通道索引，$p$为展平后的位置，$k$为旋转索引，均从0开始。第$k$次旋转将位置$p$映射到$q(p,k)=\mathrm{indices}[p,k]-1$。下式将旋转后的张量视为形状为`[O*R,I,E]`的三维张量。

$$
Y[oR+k,i,q(p,k)]=X[o,i,p].
$$

## 参数说明

下表中，`O`和`I`分别表示输出和输入通道数，`A`为方向数，`H`和`W`为卷积核的高度和宽度，`R`为旋转次数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 原卷积核，形状为`[O,I,A,H,W]`。 | FLOAT16、FLOAT、INT32 | ND |
| `indices` | 输入 | 旋转索引表，形状为`[A,H,W,R]`，索引值从1开始。 | INT32、INT64 | ND |
| `y` | 输出 | 旋转后的卷积核，形状为`[O*R,I*A,H,W]`，类型与`x`相同。 | FLOAT16、FLOAT、INT32 | ND |

## 约束说明

- 所有维度的大小均须为正。
- 将`indices`重排为`[A*H*W,R]`后，每列必须是1到`A*H*W`的一个排列。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_active_rotated_filter](./examples/test_geir_active_rotated_filter.cpp) | 通过[算子IR](./op_graph/active_rotated_filter_proto.h)构图调用ActiveRotatedFilter算子。 |
