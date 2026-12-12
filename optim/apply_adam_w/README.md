# ApplyAdamW

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>         |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：实现adamW优化器功能。

- 计算公式：

  $$
  g_t=\begin{cases}-g_t
  & \text{ if } maxmize= true\\
  g_t  & \text{ if } maxmize=false
  \end{cases}
  $$
  $$
  m_{t}=\beta_{1} m_{t-1}+\left(1-\beta_{1}\right) g_{t} \\
  $$
  $$
  v_{t}=\beta_{2} v_{t-1}+\left(1-\beta_{2}\right) g_{t}^{2}
  $$
  $$
  \beta_{1}^{t}=\beta_{1}^{t-1}\times\beta_{1}
  $$
  $$
  \beta_{2}^{t}=\beta_{2}^{t-1}\times\beta_{2}
  $$
  $$
  v_{\mathrm{eff}}=\begin{cases}\max(maxGradNorm, v_t)
  & \text{ if } amsgrad = true\\
  v_t  & \text{ if } amsgrad = false
  \end{cases}
  $$

  其中v_eff为算子内部中间量（不写回任何输出；v写回常规的v_t更新值），仅参与var更新公式的分母计算。

  $$
  \hat{m}_{t}=\frac{m_{t}}{1-\beta_{1}^{t}} \\
  $$
  $$
  \hat{v}_{\mathrm{eff}}=\frac{v_{\mathrm{eff}}}{1-\beta_{2}^{t}} \\
  $$
  $$
  \theta_{t+1}=\theta_{t}-\frac{\eta}{\sqrt{\hat{v}_{\mathrm{eff}}}+\epsilon} \hat{m}_{t}-\eta \cdot \lambda \cdot \theta_{t}
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1305px"><colgroup>
  <col style="width: 171px">
  <col style="width: 115px">
  <col style="width: 247px">
  <col style="width: 108px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>var</td>
      <td>输入</td>
      <td>待计算的权重，公式中的theta。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的权重，与输入var同名，实际执行时与输入分配到同一地址（原地更新）。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>m</td>
      <td>输入</td>
      <td>adamw优化器中m参数，公式中的m。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>m</td>
      <td>输出</td>
      <td>更新后的一阶动量，与输入m同名，实际执行时与输入分配到同一地址（原地更新）。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>v</td>
      <td>输入</td>
      <td>adamw优化器中v参数，公式中的v。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输出</td>
      <td>更新后的二阶动量（保存常规的v_t更新值），与输入v同名，实际执行时与输入分配到同一地址（原地更新）。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>

      <tr>
      <td>beta1_power</td>
      <td>输入</td>
      <td>beta1^(t-1)参数</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>

      <tr>
      <td>beta2_power</td>
      <td>输入</td>
      <td>beta2^(t-1)参数</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>

      <tr>
      <td>lr</td>
      <td>输入</td>
      <td>学习率，公式中的eta</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>weight_decay</td>
      <td>输入</td>
      <td>权重衰减系数</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>beta1</td>
      <td>输入</td>
      <td>beta1参数。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>beta2</td>
      <td>输入</td>
      <td>beta2参数。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>

    <tr>
      <td>epsilon</td>
      <td>输入</td>
      <td>防止除数为0。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>

    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度数据，公式中的g_t。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_grad_norm</td>
      <td>可选输入</td>
      <td>保存v参数的历史最大值，公式中的maxGradNorm。amsgrad为true时必选，amsgrad为false时可选。maxGradNorm与v_t的最大值仅作为var更新公式的分母参与计算（算子内部中间量，不写回任何输出；v保存常规的v_t更新值）。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>amsgrad</td>
      <td>可选属性</td>
      <td>是否使用max_grad_norm变量，默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maximize</td>
      <td>可选属性</td>
      <td>是否对梯度grad取反，应用梯度上升方向优化权重使损失函数最大化，默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>

  </tbody></table>

## 约束说明

- 输入张量的数据类型应保持一致，数据类型支持FLOAT16、BFLOAT16、FLOAT32。
- 输入张量beta1_power、beta2_power、lr、weight_decay、beta1、beta2、epsilon的元素个数应为1（支持rank-0标量Tensor及元素个数为1的任意shape）。
- 输入布尔值amsgrad为true时，max_grad_norm参数必选且数据类型和shape应与var一致。
- 当max_grad_norm非空时，无论amsgrad取值，其数据类型和shape都应与var一致。
- 输入张量v的取值应大于等于0（开方参数非负前提）；beta1_power、beta2_power的取值范围为(0,1)。
- 支持动态Shape（-1）与动态Rank（-2）。
- 空Tensor：Kernel/图侧在输入维度为0时tiling阶段返回失败；aclnn接口对空Tensor的处理参见《aclnnApplyAdamW》接口文档。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_apply_adam_w](./examples/arch35/test_aclnn_apply_adam_w.cpp) | 通过[aclnnApplyAdamW](./docs/aclnnApplyAdamW.md)接口方式调用ApplyAdamW算子。 |
