# Conv2DTransposeFixpipeFusionPass

## 融合模式

该融合规则为Conv2DTranspose算子量化场景，当输入x和filter是INT8类型时，将Conv2DTranspose算子进行2D升3D处理转换为ExtendConvTranspose算子，并将其后跟着的Dequant、Relu、Quant等算子按指定规则融合到ExtendConvTranspose算子内。

### 场景1：Conv2DTranspose+Dequant

将Conv2DTranspose进行升3D处理，并将Dequant融合到ExtendConvTranspose算子内处理。

融合前后如下图所示：

![](../../../docs/zh/figures/Conv2DTransposeFixpipeFusionPass_1.png)

### 场景2：Conv2DTranspose+Dequant+Relu

将Conv2DTranspose进行升3D处理，并将Dequant+Relu融合到ExtendConvTranspose算子内处理。

融合前后如下图所示：

![](../../../docs/zh/figures/Conv2DTransposeFixpipeFusionPass_2.png)

### 场景3：Conv2DTranspose+Dequant+Relu+Quant

将Conv2DTranspose进行升3D处理，并将Dequant+Relu+Quant融合到ExtendConvTranspose算子内处理。

融合前后如下图所示：

![](../../../docs/zh/figures/Conv2DTransposeFixpipeFusionPass_3.png)

## 使用约束

该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->

<!-- npu="960" id2 -->
Ascend 960DT系列产品
<!-- end id2 -->
