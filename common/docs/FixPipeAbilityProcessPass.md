# FixPipeAbilityProcessPass

## 融合模式

该融合规则为fixpipe系列融合的前置处理：对图中Conv2D、Conv3D、MatMul等cube算子，按平台能力与算子形态设置PostCube能力属性（GM原子写、多输出支持、不可进入fixpipe等），供后续fixpipe系列融合规则及后继融合pass消费。该融合规则不改变图结构，仅设置节点属性。

## 使用约束

该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
