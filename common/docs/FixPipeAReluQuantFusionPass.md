# FixPipeAReluQuantFusionPass

## 融合模式

该融合规则处理量化场景下cube算子（Conv2D、Conv3D、MatMul等）后继的Relu→AscendQuant结构：利用scale大于0时Relu与量化可交换的特性，交换Relu与AscendQuant的顺序，使AscendQuant紧跟cube算子执行，Relu以克隆节点在int8上执行。

以Conv2D为例，融合前后如下图所示：

![](../../docs/zh/figures/FixPipeAReluQuantFusionPass.png)

## 使用约束

仅当平台支持fixpipe的pre_conv与pre_act单元时该融合规则生效。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
