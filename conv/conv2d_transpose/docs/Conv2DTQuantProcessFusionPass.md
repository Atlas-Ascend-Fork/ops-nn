# Conv2DTQuantProcessFusionPass

## 融合模式

该融合规则为Conv2DTranspose算子量化场景，当输入x和filter是INT8类型时，对bias值做量化部署和修正。

融合前后如下图所示：

![](../../../docs/zh/figures/Conv2DTQuantProcessFusionPass.png)

## 使用约束

该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT系列产品
<!-- end id2 -->
