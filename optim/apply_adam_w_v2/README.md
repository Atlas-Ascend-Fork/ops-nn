# ApplyAdamWV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3训练系列产品/Atlas A3推理系列产品</term>   |     √    |
|  <term>Atlas A2训练系列产品/Atlas A2推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：

  实现adamW优化器功能。

- 计算公式：

  $$
  if(maximize) : g_{t} = - g_{t}
  $$

  $$
  m_{t}=\beta_{1} m_{t-1}+\left(1-\beta_{1}\right) g_{t}
  $$

  $$
  v_{t}=\beta_{2} v_{t-1}+\left(1-\beta_{2}\right) g_{t}^{2}
  $$

  $$
  \hat{m}_{t}=\frac{m_{t}}{1-\beta_{1}^{t}}
  $$

  $$
  \hat{v}_{t}=\frac{v_{t}}{1-\beta_{2}^{t}}
  $$

  $$
  if(amsgrad) : maxGradNorm = max(maxGradNorm,v_{t})
  $$

  $$
  \hat{maxGradNorm}_{t}=\frac{maxGradNorm}{1-\beta_{2}^{t}}
  $$

  $$
  if(amsgrad) : \theta_{t+1}=\theta_{t}-\frac{\eta}{\sqrt{\hat{maxGradNorm}_{t}}+\epsilon} \hat{m}_{t}-\eta \cdot \lambda \cdot \theta_{t}
  $$

  $$
  otherwise : \theta_{t+1}=\theta_{t}-\frac{\eta}{\sqrt{\hat{v}_{t}}+\epsilon} \hat{m}_{t}-\eta \cdot \lambda \cdot \theta_{t}
  $$

  公式中的t是算子内部的迭代序号，等于step加1。

## 参数说明

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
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
      <td>var</td>
      <td>输入</td>
      <td>待更新的参数张量，公式中的输入θ，同时作为原地更新的输出。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>m</td>
      <td>输入</td>
      <td>待更新参数对应的一阶动量，公式中的输入m，同时作为原地更新的输出。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输入</td>
      <td>待更新参数对应的二阶动量，公式中的输入v，同时作为原地更新的输出。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度数据，公式中的输入g。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>step</td>
      <td>输入</td>
      <td>已完成的更新步数，首次更新时为0。算子内部以step+1作为公式中的t。</td>
      <td>INT64、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_grad_norm</td>
      <td>可选输入</td>
      <td>保存v参数的最大值，公式中的输入maxGradNorm。amsgrad为true时必选，同时作为原地更新的输出；amsgrad为false时可选，且不被更新。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>属性</td>
      <td><ul><li>学习率。</li><li>取值范围是(0,1)，默认为0.1。计算公式中的η。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta1</td>
      <td>属性</td>
      <td><ul><li>beta1参数。</li><li>取值范围是(0,1)，默认为0.1。计算公式中的β1。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta2</td>
      <td>属性</td>
      <td><ul><li>beta2参数。</li><li>取值范围是(0,1)，默认为0.1。计算公式中的β2。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weight_decay</td>
      <td>属性</td>
      <td><ul><li>权重衰减系数。</li><li>取值范围是(0,1)，默认为0.1。计算公式中的λ。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>属性</td>
      <td><ul><li>防除0参数。</li><li>取值范围是(0, +∞)，默认为1e-8。计算公式中的ϵ。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>amsgrad</td>
      <td>属性</td>
      <td><ul><li>是否使用算法的AMSGrad变量，默认为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maximize</td>
      <td>属性</td>
      <td><ul><li>是否最大化参数，默认为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入张量var、m、v、grad以及max_grad_norm（若提供）的shape必须一致；step的元素个数必须为1。
- 输入张量var、m、v的数据类型必须一致；grad与max_grad_norm（若提供）的数据类型必须一致。当var、m、v与grad、max_grad_norm的数据类型不一致时，仅支持var、m、v为FLOAT32且grad、max_grad_norm为FLOAT16或BFLOAT16的混合精度组合。
- 当amsgrad为true时，max_grad_norm必选，且其shape必须与var一致；当amsgrad为false时，max_grad_norm可选。
- max_grad_norm在图侧原型中声明为可选输入（OPTIONAL_INPUT），aclnn接口在amsgrad为true时将其作为条件必选参数处理。
- 空Tensor：aclnn接口对空的var直接返回ACLNN_SUCCESS且不写回结果（workspaceSize置0）；其余张量参数的空Tensor未声明支持；Kernel/图侧（arch35通路）在输入维度为0时tiling阶段返回失败。
- 支持动态Shape（-1）与动态Rank（-2）。
- 未声明支持跨参数内存重叠或别名（如var与grad同址），调用方应保证各输入张量的存储地址互不重叠。
- lr、beta1、beta2、weight_decay的取值范围(0,1)以及eps的取值范围(0, +∞)为说明性范围，未作为拒绝条件。
- Kernel/图侧对输入张量的rank未做显式声明；对inf、NaN、次正规数等特殊值未声明特殊处理。
- 数值范围：算子内部以FLOAT32计算。输入使中间量超出FLOAT32表示范围时（例如grad的绝对值超过约1.8e19），结果未做保证，可能与更高精度（如FLOAT64）的参考实现不一致。
- Kernel/图侧（GE通路）的入参校验在tiling阶段进行，校验失败返回GRAPH_FAILED，具体错误码未定义；aclnn接口的返回码参见《aclnnApplyAdamWV2》文档。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_apply_adam_w_v2](./examples/test_aclnn_apply_adam_w_v2.cpp) | 通过[aclnnApplyAdamWV2](./docs/aclnnApplyAdamWV2.md)接口方式调用ApplyAdamWV2算子。    |
