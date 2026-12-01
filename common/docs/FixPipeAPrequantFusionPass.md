# FixPipeAPrequantFusionPass

## 融合模式

该融合规则处理量化场景下cube算子（Conv2D、Conv3D、MatMul等）后继的AscendDequant→（Relu族）→AscendQuant链：将链尾AscendQuant吸收进AscendDequant，克隆生成增强版AscendDequant直接输出int8，AscendQuant的scale/offset折叠为其属性，deq_scale输入由新增的VectorMulScalar算子预乘quant scale；链中的Relu（Relu/LeakyRelu/PRelu/Relu6）随分支一同克隆。

以Conv2D为例，融合前后如下图所示：

![](../../docs/zh/figures/FixPipeAPrequantFusionPass.png)

## 使用约束

仅当平台支持fixpipe的pre_conv与pre_act单元时该融合规则生效。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
