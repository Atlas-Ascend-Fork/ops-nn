# BatchNorm3DGrad

## 产品支持情况

|产品 | 是否支持 |
|---|---|
|<term>Ascend 960DT系列产品</term>|√|
|<term>Ascend 950PR&950DT系列产品</term>|√|
|<term>Atlas A3系列产品</term>|√|
|<term>Atlas A2系列产品</term>|√|
|<term>Atlas 200I/500 A2推理产品</term>|√|
|<term>Atlas推理系列产品</term>|√|
|<term>Atlas训练系列产品</term>|√|

## 功能说明

BatchNorm3DGrad对BatchNorm3D的反向梯度进行计算，输出输入梯度、scale梯度、offset梯度以及辅助输出。

输入支持4D/5D张量，支持NCDHW/NCHW/NHWC/NDHWC格式。

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|---|---|---|---|---|
|y_backprop|输入|反向传播梯度。|FLOAT16、FLOAT32|NCDHW、NCHW、NHWC、NDHWC|
|x|输入|正向输入。|FLOAT16、FLOAT32|NCDHW、NCHW、NHWC、NDHWC|
|scale|输入|通道缩放系数。|FLOAT32|ND|
|reserve_space_1|输入|正向保存的均值。|FLOAT32|ND|
|reserve_space_2|输入|正向保存的标准差倒数或等价统计量。|FLOAT32|ND|
|x_backprop|输出|输入梯度。|FLOAT16、FLOAT32|NCDHW、NCHW、NHWC、NDHWC|
|scale_backprop|输出|scale梯度。|FLOAT32|ND|
|offset_backprop|输出|offset梯度。|FLOAT32|ND|
|reserve_space_4|输出|辅助输出。|FLOAT32|ND|
|reserve_space_5|输出|辅助输出。|FLOAT32|ND|
|epsilon|属性|默认0.0001。|FLOAT32|-|
|data_format|属性|默认NCDHW。|STRING|-|
|is_training|属性|默认true。|BOOL|-|

## 约束说明

- `y_backprop`和`x`的shape一致。
- `scale`、`reserve_space_1`、`reserve_space_2`均为1D，长度等于C。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_batch_norm3d_grad](examples/test_geir_batch_norm3d_grad.cpp) | 通过[算子IR](op_graph/batch_norm3_d_grad_proto.h)构图方式调用BatchNorm3DGrad算子。 |
