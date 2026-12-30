# RNNTLoss

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

RNNTLoss用于语音识别等序列转录任务，计算循环神经网络转录器（Recurrent Neural Network Transducer，RNN-T）中每个样本的负对数似然损失及其对输入对数概率的梯度。

如果模型输出为未归一化的分数（logits），请先沿类别维执行`LogSoftmax`，再将结果传入`acts`。算子返回的`grads`对应`acts`，若需对原始logits求梯度，还需通过`LogSoftmax`反向传播。

### 计算公式

对单个样本，设$\tau$为有效时间步数，$\ell$为有效标签数，$y_u$为从0开始编号的第$u$个目标标签，$b$为空白标签。$a_{t,u,c}$表示在时间步$t$、已输出$u$个目标标签时，输出类别$c$的对数概率。

从状态$(0,0)$出发，输出空白标签时进入$(t+1,u)$，输出下一个目标标签$y_u$时进入$(t,u+1)$。所有有效路径都在状态$(\tau-1,\ell)$输出最后一个空白标签后结束。

记$\operatorname{LSE}(p,q)=\log(\exp(p)+\exp(q))$。前向递推量$\alpha_{t,u}$表示从起点到状态$(t,u)$的所有路径的概率之和的对数。令$\alpha_{0,0}=0$，其余状态按下式计算，省略超出边界的项。

$$
\alpha_{t,u}=\operatorname{LSE}\big(
    \alpha_{t-1,u}+a_{t-1,u,b},\;
    \alpha_{t,u-1}+a_{t,u-1,y_{u-1}}
\big).
$$

样本的对数似然$\lambda$和损失$L$为

$$
\lambda=\alpha_{\tau-1,\ell}+a_{\tau-1,\ell,b},
\qquad L=-\lambda.
$$

反向递推量$\beta_{t,u}$表示从状态$(t,u)$到结束的所有路径的概率之和的对数。令$\beta_{\tau-1,\ell}=a_{\tau-1,\ell,b}$，其余状态按下式计算。第一项仅在$t<\tau-1$时参与，第二项仅在$u<\ell$时参与。

$$
\beta_{t,u}=\operatorname{LSE}\big(
    a_{t,u,b}+\beta_{t+1,u},\;
    a_{t,u,y_u}+\beta_{t,u+1}
\big).
$$

对从状态$(t,u)$输出类别$c$并到达$(t',u')$的有效转移，损失对输入对数概率的梯度为

$$
\frac{\partial L}{\partial a_{t,u,c}}
=-\exp\big(\alpha_{t,u}+a_{t,u,c}+\beta_{t',u'}-\lambda\big).
$$

最后一次空白转移的后继反向递推量取0。未参与有效转移的类别和填充位置的梯度为0。

## 参数说明

设$B$为批大小，$T$为最大时间步数，$U$为最大标签数，$C$为包含空白标签在内的类别数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 | 形状 |
| --- | --- | --- | --- | --- | --- |
| `acts` | 输入 | 沿类别维归一化的对数概率，对应$a_{t,u,c}$。第三维包括尚未输出标签的初始状态。 | FLOAT | ND | `[B, T, U + 1, C]` |
| `labels` | 输入 | 各样本的目标标签序列，对应$y_u$。有效标签取值范围为`[0, C)`，且不能等于`blank_label`。尾部用0补齐。 | INT32 | ND | `[B, U]` |
| `input_lengths` | 输入 | 各样本的有效时间步数，对应$\tau$，取值范围为`[1, T]`。 | INT32 | ND | `[B]` |
| `label_lengths` | 输入 | 各样本的有效标签数，对应$\ell$，取值范围为`[0, U]`。 | INT32 | ND | `[B]` |
| `blank_label` | 可选属性 | 空白标签的类别编号，对应$b$，取值范围为`[0, C)`，默认值为0。 | INT | - | - |
| `costs` | 输出 | 各样本的负对数似然损失，对应$L$。 | FLOAT | ND | `[B]` |
| `grads` | 输出 | 各样本的损失对输入对数概率的梯度，对应$\partial L/\partial a_{t,u,c}$。 | FLOAT | ND | `[B, T, U + 1, C]` |

## 约束说明

- $B$、$T$、$C$均为正整数，$U$为非负整数。受张量索引和工作区大小限制，需满足$B\times T\times(U+1)\times C\leq 2^{31}-1$且$4\times T\times(U+1)\leq 2^{31}-1$。
- 第$i$个样本只使用`labels[i]`的前`label_lengths[i]`个标签。这些有效标签不能包含`blank_label`。该限制不适用于尾部填充的0。有效标签数为0时，该样本的对齐路径只包含空白转移。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| GE图模式 | [test_geir_rnnt_loss.cpp](./examples/test_geir_rnnt_loss.cpp) | 通过图引擎（Graph Engine，GE）按[算子IR定义](./op_graph/rnnt_loss_proto.h)构建RNNTLoss节点，获取损失和梯度。 |

以Atlas A2系列产品为例，按[算子调用指南](../../docs/zh/invocation/quick_op_invocation.md)准备环境并安装自定义算子包后，在仓库根目录执行以下命令。

```bash
bash build.sh --run_example rnnt_loss graph --soc=ascend910b
```

样例中只有一个时间步和一个目标标签。输出目标标签和终止空白标签的概率均为0.5，因此`costs`为$[-\log(0.5\times0.5)]$，约为`[1.386294]`，`grads`按存储顺序展开为`[0, -1, -1, 0]`。
