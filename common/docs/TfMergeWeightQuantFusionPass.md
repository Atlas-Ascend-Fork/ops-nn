# TfMergeWeightQuantFusionPass

## 融合模式

量化场景，在下列图结构中，对于匹配到的Cube类算子（包括Conv2D/DepthwiseConv2D/Conv3D/Deconvolution/Conv2DTransposeD/MatMulV2/BatchMatMulV2），做如下图中处理。

- 如果AscendWeightQuant存在输入节点是Sub时，则将Sub融合。
- 如果AscendWeightQuant不存在输入节点是Sub时，更新AscendWeightQuant的format为HWCN格式。
- 如果Cube类算子后面连接BiasAdd节点，则将BiasAdd融合。

### 融合模式一

![TfMergeWeightQuantFusionPass融合模式一](../../docs/zh/figures/TfMergeWeightQuantFusionPass_1.png)

### 融合模式二

![TfMergeWeightQuantFusionPass融合模式二](../../docs/zh/figures/TfMergeWeightQuantFusionPass_2.png)

### 融合模式三

![TfMergeWeightQuantFusionPass融合模式三](../../docs/zh/figures/TfMergeWeightQuantFusionPass_3.png)

### 融合模式四

![TfMergeWeightQuantFusionPass融合模式四](../../docs/zh/figures/TfMergeWeightQuantFusionPass_4.png)

### 融合模式五

![TfMergeWeightQuantFusionPass融合模式五](../../docs/zh/figures/TfMergeWeightQuantFusionPass_5.png)

### 融合模式六

![TfMergeWeightQuantFusionPass融合模式六](../../docs/zh/figures/TfMergeWeightQuantFusionPass_6.png)

## 使用约束

- 融合条件存在AscendWeightQuant算子时，AscendWeightQuant算子需要至少两个输入。
- split的输出需要和concat的输入数量需要一致，同时split的输出需要接concat的输入。

## 支持的型号

<!-- npu="960" id1 -->
Ascend 960DT系列产品
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950PR&950DT系列产品
<!-- end id2 -->
