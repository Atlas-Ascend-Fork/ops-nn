# SoftmaxCrossEntropyLoss

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     ×    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>     |     ×    |

## 功能说明

- 算子功能：计算分类交叉熵损失（兼容ONNX SoftmaxCrossEntropyLoss算子）。对scores做数值稳定的log_softmax后按labels收取负对数概率，支持weights逐类别加权、ignore_index样本掩蔽与none、sum、mean三种归约方式，同时输出log_softmax结果log_prop。

- 计算公式：

  设scores为$x$（形状为$(D_0, \ldots, D_{k-2}, C)$，最后一维为类别维$C$，更高维展平为样本维$N$），labels为$y$（形状为$(D_0, \ldots, D_{k-2})$），weights为$w$（形状为$[C]$）。对第$n$个样本：

  $$
  m_n = \max_{c} x_{n,c}
  $$

  $$
  s_n = \sum_{c=0}^{C-1}\exp(x_{n,c} - m_n)
  $$

  $$
  lse_n = m_n + \log s_n
  $$

  $$
  log\_prop_{n,c} = x_{n,c} - lse_n
  $$

  $$
  W_n = \mathbb{1}\{y_n \neq ignore\_index\} \cdot w_{y_n}
  $$

  $$
  l_n = -W_n \cdot log\_prop_{n,y_n}
  $$

  $$
  loss=\begin{cases}\{l_0, l_1, \ldots, l_{N-1}\}, & \text{if reduction = 'none'} \\ \sum_{n=0}^{N-1} l_n, & \text{if reduction = 'sum'} \\ \sum_{n=0}^{N-1} l_n \Big/ \sum_{n=0}^{N-1} W_n, & \text{if reduction = 'mean'}\end{cases}
  $$

  其中，$N$为样本数，$C$为类别数；未提供weights时，$w$视为全1。被ignore_index掩蔽的样本（$y_n = ignore\_index$）对应$W_n=0$，其损失为0，且不计入mean的归约分母。

## 参数说明

参数名与排列顺序与算子定义（op_host/softmax_cross_entropy_loss_def.cpp）保持一致，顺序为输入、输出、属性。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| scores | 输入 | 未归一化的logits，对应公式中的$x$，形状为$(D_0, \ldots, D_{k-2}, C)$。最后一维为类别维$C$，更高维展平为样本维$N$。 | FLOAT16、FLOAT32、BFLOAT16 | ND |
| labels | 输入 | 类别索引，对应公式中的$y$，形状为$(D_0, \ldots, D_{k-2})$，与scores去掉最后一维后的形状一致。取值范围为$[0, C)$，指定ignore_index时也可等于ignore_index。 | INT32、INT64 | ND |
| weights | 可选输入 | 逐类别权重，对应公式中的$w$，形状为$[C]$。未提供时等效于全1。数据类型与scores一致。 | FLOAT16、FLOAT32、BFLOAT16 | ND |
| loss | 输出 | 损失结果，对应公式中的loss。reduction为none时形状与labels相同，为mean或sum时形状为$[1]$。 | 与scores相同 | ND |
| log_prop | 输出 | log_softmax结果，对应公式中的log_prop，形状与scores相同。 | 与scores相同 | ND |
| ignore_index | 可选属性 | 指定被掩蔽的标签值，默认0。labels取值等于该值的样本损失置0，且不计入mean的归约分母。 | INT | - |
| reduction | 可选属性 | loss的归约方式，支持none、mean、sum，默认mean。 | STRING | - |

## 约束说明

- 本算子kernel由PyPTO DSL编写（op_kernel/softmax_cross_entropy_loss.py），host侧tiling为AscendC方式，与kernel共享PyPTO生成的tiling结构与tiling key。算子仅注册ascend950；其余产品不编译内核（算子定义与aclnn接口仍随算子包交付，调用时按不支持处理）。
- 输入、输出仅支持ND格式。scores、weights、loss、log_prop的数据类型相同，支持FLOAT16、FLOAT32、BFLOAT16；labels支持INT32、INT64，可与scores的数据类型任意组合。op_proto中声明的DOUBLE本仓实现不支持，Tiling阶段校验拒绝。
- scores至少为1维，且最后一维（类别维$C$）必须大于0；labels的秩必须等于scores的秩减1，且各维大小必须与scores对应维一致；提供weights时必须为1维、形状为$[C]$。不支持广播。
- 输出的shape与数据类型由Host侧推导：log_prop与scores同形；loss在reduction为none时与labels同形，为mean或sum时为$[1]$；loss与log_prop的数据类型与scores相同。
- 支持动态shape与动态rank：scores或labels为未知秩（-2）时，loss与log_prop同样推导为未知秩；labels、weights与scores对应维任一侧为未知维（-1）时跳过该维的相等比较。具体shape关系由Tiling侧校验兜底，Tiling阶段要求各输入shape的具体维均已确定。
- reduction不在{none, mean, sum}内时，Tiling校验失败。
- ignore_index默认值为0（与op_proto一致），与PyTorch CrossEntropyLoss的默认值-100不同：未显式传参时，labels中等于0的样本会被掩蔽。从PyTorch等框架迁移时需注意。
- labels的取值范围约束由调用方保证：算子不在运行期校验labels元素取值，越界取值的行为未定义。
- 计算在FLOAT32精度下进行，log_softmax采用减最大值的稳定形式；FLOAT16、BFLOAT16输入先转FLOAT32计算，输出再转回输入类型。
- 归约方式为mean且有效权重之和为0（例如所有样本均被ignore_index掩蔽）时，结果为NaN（与除0语义一致）。
- 本算子以离线预编译二进制交付，编译适配需要CMake 3.19或更高版本。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_softmax_cross_entropy_loss.cpp](./examples/test_aclnn_softmax_cross_entropy_loss.cpp) | 通过aclnnSoftmaxCrossEntropyLossGetWorkspaceSize、aclnnSoftmaxCrossEntropyLoss接口方式调用SoftmaxCrossEntropyLoss算子。 |

编译、安装并运行该样例：

```bash
bash build.sh --pkg --soc=ascend950 --ops=softmax_cross_entropy_loss -j16
./build_out/cann-ops-nn-*linux*.run
bash build.sh --run_example softmax_cross_entropy_loss eager cust --vendor_name=custom --soc=ascend950
```

样例内置float双精度golden对拍（loss与log_prop），预期输出`RESULT: PASS`。
