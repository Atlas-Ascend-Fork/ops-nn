# BinaryCrossEntropyGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：求二元交叉熵反向传播的梯度值。
- 计算公式:

  二元交叉熵的计算公式如下：

  $$
  z_i = - weight_i \cdot (y_i \cdot ln(x_i) + (1 - y_i) \cdot ln(1- x_i))
  $$

  其中$x$表示网络前一层的输出，即正向的预测值；$y$表示样本的标签值，求二元交叉熵对$x$的偏导：

  $$
  \begin{aligned}
  \frac {\partial z}{\partial x} &= -weight \cdot \frac {\partial ((y_i \cdot ln(x_i) + (1-y_i) \cdot ln(1-x_i))}{\partial x} \\
  &= -weight \cdot (\frac {\partial (y \cdot ln(x))}{\partial x} + \frac {\partial ((1-y) \cdot ln(1-x))}{\partial x}) \\
  &= -weight \cdot (\frac {y}{x} - \frac {(1-y)}{1-x}) \\
  &= -weight \cdot \frac {y(1-x)-x(1-y)}{x(1-x)} \\
  &= -weight \cdot \frac {y-x}{x(1-x)} \\
  &= weight \cdot \frac {x-y}{x(1-x)}
  \end{aligned}
  $$

  $$
  \begin{aligned}
  grad\_input &= grad\_output \cdot weight \cdot \frac {x-y}{x(1-x)} \\
  out &=
  \begin{cases}
  grad\_input & \text{if reduction = none} \\
  \frac{1}{N} \cdot grad\_input & \text{if reduction = mean} \\
  grad\_input & \text{if reduction = sum}
  \end{cases}
  \end{aligned}
  $$

  其中$N$为x展开后的元素总数。mean分支为逐元素缩放（输出shape不变），sum分支与none完全相同（无聚合操作）；分母$x(1-x)$按约束说明钳位到最小值$1e-12$。

## 参数说明

<table style="table-layout: fixed; width: 100%">
  <colgroup>
    <col style="width: 15%">
    <col style="width: 12%">
    <col style="width: 43%">
    <col style="width: 15%">
    <col style="width: 15%">
  </colgroup>
  <thead>
    <tr>
      <th style="white-space: nowrap">参数名</th>
      <th style="white-space: nowrap">输入/输出/属性</th>
      <th style="white-space: nowrap">描述</th>
      <th style="white-space: nowrap">数据类型</th>
      <th style="white-space: nowrap">数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>网络正向前一层的计算结果。数据类型要求参见约束说明中的“数据类型约束”。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>样本的标签值。数据类型要求参见约束说明中的“数据类型约束”，shape可以broadcast到x的shape。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_output</td>
      <td>输入</td>
      <td>网络反向传播前一步的梯度值。数据类型要求参见约束说明中的“数据类型约束”，shape可以broadcast到x的shape。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td>结果的权重。数据类型要求参见约束说明中的“数据类型约束”，shape可以broadcast到x的shape。不传（空指针）时视为权重全为1。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>存储梯度计算结果，shape为x、y、grad_output广播后的shape。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>表示对二元交叉熵反向求梯度计算结果做的reduce操作。可选属性，取值为none、mean或sum，默认值为mean。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>

  </tbody></table>

## 约束说明

- 数值稳定性：为避免除零，计算公式中的分母 $x(1-x)$ 被钳位到最小值 $1e-12$。
- 值域约束：虽然数学公式期望 $x \in [0,1]$ 和 $y \in \{0,1\}$，但实现不校验输入值域，用户应确保输入在合理范围内以避免未定义行为。
- 数据类型约束（两条调用入口的可用类型不同）：
  - 通过aclnn接口（aclnnBinaryCrossEntropyBackward）调用时，x、y、grad_output、weight的数据类型可以不同：框架先推导数据类型提升（promotion）后的类型，将各输入转换到该类型后再计算，计算结果再转换为output的数据类型。
  - 直接调用Kernel时，x、y、grad_output、weight、output的数据类型必须全部相同，仅注册了FLOAT16、BFLOAT16、FLOAT32三种同类型组合，每种组合均支持reduction为none、mean、sum。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_binary_cross_entropy_backward.cpp](examples/arch35/test_aclnn_binary_cross_entropy_backward.cpp) | 通过[aclnnBinaryCrossEntropyBackward](docs/aclnnBinaryCrossEntropyBackward.md)接口方式调用BinaryCrossEntropyGrad算子。 |
