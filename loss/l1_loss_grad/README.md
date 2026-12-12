# L1LossGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                            |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>                                |    √     |
| <term>Atlas A2系列产品</term>                                |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                       |    ×     |
| <term>Atlas推理系列产品</term>                               |    √     |
| <term>Atlas训练系列产品</term>                               |    √     |

## 功能说明

- 算子功能：计算L1损失（平均绝对误差）对输入predict的梯度。

- 计算公式：

  $$
  y = sign(predict - label) \times grads
  $$

  其中sign(x)表示x的符号函数：
  $$
  sign(x) =\begin{cases}
  1,& x>0 \\
  0,& x=0 \\
  -1,& x<0
  \end{cases}
  $$

  reduction取自前向损失，指定损失的归约方式：'mean'将每个梯度元素除以元素总数；'none'和'sum'不做额外缩放。三种模式下输出y均保留grads、predict、label广播后的形状。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td><ul><li>梯度反向输入，公式中的grad。</li><li>数据类型与predict、label满足数据类型推导规则，shape需满足broadcast关系（支持0~8维，0维表示标量）。支持非连续Tensor。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>predict</td>
      <td>输入</td>
      <td><ul><li>前向的输入张量，公式中的predict。</li><li>数据类型与grad、label满足数据类型推导规则，shape需满足broadcast关系（支持0~8维，0维表示标量）。支持非连续Tensor。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label</td>
      <td>输入</td>
      <td><ul><li>真实标签，公式中的label。</li><li>数据类型与grad、predict满足数据类型推导规则，shape需满足broadcast关系（支持0~8维，0维表示标量）。支持非连续Tensor。</li></ul></td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td><ul><li>逐类别缩放权重，公式中的weight。</li><li>默认为全1。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>可选属性</td>
      <td><ul><li>指定要应用的缩减方式，默认值为"mean"，取值为"none"、"mean"、"sum"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td><ul><li>梯度计算结果，公式中的y，shape为grad、predict、label广播后的结果。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：数据类型支持BFLOAT16、FLOAT16、FLOAT32。
- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT32，不支持BFLOAT16。


## 约束说明

### 参数名对应关系

本算子的aclnn接口参数名与算子原型（IR）端口名不同，对应关系如下：

| aclnn接口参数名 | IR端口名 | 说明 |
|:---|:---|:---|
| gradOutput | grads | 梯度反向输入 |
| self | predict | 预测值 |
| target | label | 真实标签 |
| gradInput | y | 输出梯度 |

### 通路与产品支持范围

- 本算子同时交付图模式与aclnn直调两条通路。上文“产品支持情况”为aclnn通路的支持范围。
- kernel二进制覆盖与"产品支持情况"一致的产品线（见op_kernel/CMakeLists.txt的COMPUTE_UNITS声明）。产品×dtype支持范围以"参数说明"各参数的产品差异为准，其中Atlas推理/训练系列产品经aclnn通路使用时数据类型降档为FLOAT16、FLOAT32。

### 数据类型与维度

- gradOutput、self、target三者的数据类型需满足[互推导关系](../../docs/zh/context/deduction_relationship.md)，推导结果需在对应产品支持的数据类型范围之内，且需可cast到gradInput的数据类型；否则返回161002。
- 各输入输出的shape支持0~8维，其中0维表示标量输入。超过8维返回161002。
- reduction取值范围为0('none')、1('mean')、2('sum')，超出该范围返回161002。

### 空Tensor

当gradOutput、self、target中任一输入为空Tensor（包含长度为0的轴）时，两条通路行为不同，使用时需按实际通路确认：

- aclnn通路：aclnnL1LossBackwardGetWorkspaceSize返回成功且workspaceSize为0，不对gradInput写入任何数据，gradInput保持调用前的内存内容。
- 图模式通路：仅当reduction为"mean"且target含长度为0的轴时，tiling阶段显式报错返回失败；其余空Tensor组合（如reduction为"none"/"sum"、或gradOutput/self为空）不会被tiling显式拦截，行为未定义。

上述差异为当前实现的实际行为，使用时不应假设两条通路对空Tensor的处置一致。

### inf/nan输入

输入包含inf或nan时的输出行为未定义，本算子不做保证。

### 动态shape与动态rank

算子注册了动态shape与动态rank能力标记（DynamicShapeSupportFlag、DynamicRankSupportFlag），但动态维标记-1、动态rank标记-2的公开语义未定义，不建议依赖。

### 数据格式

- 数据格式仅声明支持ND。
- aclnn通路对非ND的存储格式（如FRACTAL_NZ、NCHW）不做拦截，仅在FRACTAL_NZ场景打印告警日志，计算结果的精度不做保证。

### 非连续Tensor

- aclnn通路：支持非连续的Tensor。接口内部对gradOutput、self、target各做一次连续化转换，输出经ViewCopy写回，gradInput也可为非连续Tensor。上文“参数说明”中关于非连续Tensor的描述仅适用于该通路。
- 图模式通路：公开契约未声明非连续Tensor支持，当前kernel测试用例也仅覆盖连续Tensor，该通路的非连续支持度未定义。

### 确定性计算

- aclnnL1LossBackward默认确定性实现。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| :-------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| aclnn API | [test_aclnn_l1_loss_grad.cpp](examples/test_aclnn_l1_loss_grad.cpp) | 通过[aclnnL1LossBackward](docs/aclnnL1LossBackward.md)接口方式调用L1LossGrad算子。 |
| GE图模式  | -                                                            | 通过[算子IR](op_graph/l1_loss_grad_proto.h)构图方式调用L1LossGrad算子。 |
