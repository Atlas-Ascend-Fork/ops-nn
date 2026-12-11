# Conv2DFixPipeToExtendConv2DFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:53:19.734Z pushedAt=2026-11-25T07:56:35.299Z nl=2 -->

## Fusion Pattern

This fusion rule merges Conv2D+FixPipe into ExtendConv2D.

### Single-Output Fusion

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 1](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_1.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 2](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_2.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 3](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_3.png)

### Dual-Output Fusion

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 4](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_4.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 5](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_5.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 6](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_6.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 7](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_7.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 8](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_8.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 9](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_9.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 10](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_10.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 11](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_11.png)

![Conv2DFixPipeToExtendConv2DFusionPass fusion mode 12](../../../docs/en/figures/Conv2DFixPipeToExtendConv2DFusionPass_12.png)

## Constraints

- Only the following Conv2D input/output Dtypes combinations are supported: int8 input with int32 output, or fp16 input with fp16 output.
- Only NCHW or NHWC is supported for the Conv2D input/output Formats.

## Applicable Products

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
