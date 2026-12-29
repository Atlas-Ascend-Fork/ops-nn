# BatchNormGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：计算 BatchNorm 的反向传播梯度，输出输入 x 的梯度以及对 scale、offset 的梯度。
- 输入 y_backprop、x 与输出 x_backprop 支持 FLOAT、FLOAT16、BF16，其余输入输出为 FLOAT。
- 计算公式（`dy`表示y_backprop，`γ`表示scale，`m`表示每个通道的元素个数，`Σ_R`表示对同一通道内的所有元素求和）：

  训练模式（is_training=true，`mean`取reserve_space_1，`rstd`取reserve_space_2）：

  $$
  \hat{x} = (x - mean) \times rstd
  $$

  $$
  scale\_backprop = \sum_R dy \times \hat{x}, \qquad offset\_backprop = \sum_R dy
  $$

  $$
  x\_backprop = \gamma \times rstd \times \left(dy - \frac{\hat{x} \times scale\_backprop + offset\_backprop}{m}\right)
  $$

  推理模式（is_training=false，`running_mean`取reserve_space_1，`running_var`取reserve_space_2）：

  $$
  rstd = \frac{1}{\sqrt{running\_var + \epsilon}}
  $$

  $$
  x\_backprop = dy \times rstd \times \gamma, \qquad scale\_backprop = \sum_R dy \times (x - running\_mean) \times rstd, \qquad offset\_backprop = \sum_R dy
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| y_backprop | 输入 | 输出梯度的反向传播值。NCHW、NHWC格式为4维，NCDHW、NDHWC格式为5维；不支持ND格式；不支持空Tensor，每一维必须大于0。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| x | 输入 | 前向计算的输入。shape、数据格式与y_backprop相同。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| scale | 输入 | 前向计算的缩放参数。一维张量，长度等于通道数C。 | FLOAT | ND |
| reserve_space_1 | 输入 | BatchNorm前向保存的中间量，一维张量，长度等于通道数C：训练模式下为x的保存均值，推理模式下为x的运行均值。 | FLOAT | ND |
| reserve_space_2 | 输入 | BatchNorm前向保存的中间量，一维张量，长度等于通道数C：训练模式下为x的逆标准差，推理模式下为x的运行方差。 | FLOAT | ND |
| reserve_space_3 | 可选输入 | 未使用的占位输入，前向保留的中间结果，当前不参与计算。 | FLOAT | ND |
| x_backprop | 输出 | 输入x的梯度。shape、数据格式与x相同。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| scale_backprop | 输出 | scale的梯度。一维张量，长度等于通道数C。 | FLOAT | ND |
| offset_backprop | 输出 | offset的梯度。一维张量，长度等于通道数C。 | FLOAT | ND |
| reserve_space_4 | 输出 | 未使用的占位输出（与 TensorFlow FusedBatchNormGradV3 对齐），形状固定为一维零长度 {0}，不含有效数据。 | FLOAT | ND |
| reserve_space_5 | 输出 | 未使用的占位输出（与 TensorFlow FusedBatchNormGradV3 对齐），形状固定为一维零长度 {0}，不含有效数据。 | FLOAT | ND |
| epsilon | 属性 | 数值稳定性参数，默认1e-4。仅推理模式参与计算，训练模式不使用；算子不校验其取值。 | FLOAT | - |
| data_format | 属性 | 为框架兼容而保留，默认NHWC，合法取值为NHWC、NCHW、NDHWC、NCDHW。算子不依据该属性判定数据布局，实际布局以y_backprop、x的数据格式为准。 | STRING | - |
| is_training | 属性 | 是否为训练模式，默认 true。 | BOOL | - |
| output_mask | 属性 | 输出掩码，默认{true, false, false}，推理模式下长度必须为3，三位依次对应x_backprop、scale_backprop、offset_backprop。仅推理模式有效，决定x_backprop、scale_backprop、offset_backprop是否包含实际结果；训练模式下该属性不生效。 | LIST_BOOL | - |

## 约束说明

- 本算子前一层必须是 BatchNorm 算子。
- y_backprop、x、x_backprop三者的维度数、shape与数据格式必须相同，不支持ND格式、标量（0维）输入和空Tensor。
- 数据类型：y_backprop、x、x_backprop的数据类型必须相同；scale、reserve_space_1、reserve_space_2、reserve_space_3、scale_backprop、offset_backprop仅支持FLOAT32。
- reserve_space_3为可选输入，不参与计算。
- 推理模式下output_mask长度必须为3；训练模式下output_mask不生效，长度不作校验。
- 算子不校验epsilon取值，epsilon仅在推理模式下参与计算。
- 数据布局以y_backprop、x的数据格式为准，属性data_format不参与布局判定。
- 图编译期允许用`-1`表示待确定维度、`[-2]`表示待确定秩；执行前必须具体化为满足上述约束的shape，未解析的负维在tiling阶段被拒绝。
- 输入声明为自动连续化（AutoContiguous）：非连续输入由框架自动转换为连续布局后再参与计算。
- 产品清单`Data Types`一栏中，仅<term>Ascend 950PR&950DT系列产品</term>与<term>Ascend 960DT系列产品</term>的AI Core列出bfloat16，Atlas A2/A3的AI Core与AI CPU均只列float16、float32。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | - | 通过[算子IR](./op_graph/batch_norm_grad_proto.h)构图方式调用BatchNormGrad算子 |
