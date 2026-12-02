# TfTagNoConstFoldingFusionPass

## 融合模式

该融合规则在常量折叠阶段之前，对匹配上的量化图结构中的节点设置`no_need_constant_folding=true`属性，防止将AscendQuant、AscendWeightQuant等节点的常量折叠为单一Const节点，从而进一步破坏后续量化图融合pass的结构匹配。本pass仅涉及写入节点属性，且该属性在后续`DeleteNoConstFolding` pass中会被统一删除。

### 融合模式一

![TfTagNoConstFoldingFusionPass融合模式一](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_1.png)

### 融合模式二

![TfTagNoConstFoldingFusionPass融合模式二](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_2.png)

### 融合模式三

![TfTagNoConstFoldingFusionPass融合模式三](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_3.png)

### 融合模式四

![TfTagNoConstFoldingFusionPass融合模式一](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_4.png)

### 融合模式五

![TfTagNoConstFoldingFusionPass融合模式二](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_5.png)

### 融合模式六

![TfTagNoConstFoldingFusionPass融合模式三](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_6.png)

### 融合模式七

![TfTagNoConstFoldingFusionPass融合模式三](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_7.png)

### 融合模式八

![TfTagNoConstFoldingFusionPass融合模式三](../../docs/zh/figures/TfTagNoConstFoldingFusionPass_patten_8.png)

## 使用约束

- AscendDequant节点必须为非孤立节点（有输入且有输出）。
- AscendWeightQuant算子需要至少有两个输入。
- split的输出需要和concat的输入数量保持一致，同时split的输出需要接concat的输入。

## 支持的型号

<!-- npu="310p" id1 -->
Atlas推理系列产品
<!-- end id1 -->

<!-- npu="310b" id2 -->
Atlas 200I/500 A2推理产品
<!-- end id2 -->

<!-- npu="910" id3 -->
Atlas训练系列产品
<!-- end id3 -->

<!-- npu="910b" id4 -->
Atlas A2系列产品
<!-- end id4 -->

<!-- npu="950" id5 -->
Ascend 950PR&950DT系列产品
<!-- end id5 -->
