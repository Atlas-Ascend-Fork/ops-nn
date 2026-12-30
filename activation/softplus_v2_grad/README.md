# SoftplusV2Grad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>         |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：[aclnnSoftplus](../softplus_v2/docs/aclnnSoftplus.md)的反向传播，根据前向输入self和上游梯度gradOutput，计算对前向输入的梯度gradInput。

- 计算公式：

  $$
  gradInput = gradOutput \cdot \begin{cases}
  \dfrac{1}{1+e^{(-\beta \cdot self)}}, & \beta \cdot self \le threshold \\
  1, & \beta \cdot self > threshold
  \end{cases}
  $$

  当 $\beta \cdot self > threshold$ 时梯度退化为1.0（即 $gradInput = gradOutput$）。

- 在 <term>Ascend 950PR&950DT系列产品</term>上，反向计算公式对齐 PyTorch CUDA 的 `torch.ops.aten.softplus_backward`，**已知限制**是指数溢出时可能返回 `NaN`。

## 参数说明

<table style="undefined;table-layout: fixed; width: 900px"><colgroup>
  <col style="width: 140px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 200px">
  <col style="width: 100px">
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
      <td>input_gradients</td>
      <td>输入</td>
      <td>上游梯度张量，公式中的gradOutput，支持0D~25D（kernel/GEIR；ACLNN原始rank≤8），与input_features同dtype、满足broadcast关系。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_features</td>
      <td>输入</td>
      <td>前向传播的原始输入张量，公式中的self，支持0D~25D（kernel/GEIR；ACLNN原始rank≤8），与input_gradients同dtype、满足broadcast关系。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选属性</td>
      <td>支持FLOAT值，包括±Inf和NaN。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>可选属性</td>
      <td>支持FLOAT值，包括±Inf和NaN。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_backprops</td>
      <td>输出</td>
      <td>对前向输入的梯度，公式中的gradInput，shape为input_gradients与input_features的broadcast结果，dtype与两输入相同。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 图模式下，input_gradients和input_features的dtype必须一致。aclnn接口按平台校验dtype，支持范围见接口文档；输入按需转换后计算，输出转换为gradInput的数据类型。
- input_gradients和input_features满足broadcast关系，output_backprops的shape为两者的broadcast结果（aclnn接口要求gradOutput、self、gradInput三者shape相同，不支持广播）。
- beta和threshold为Host侧标量属性，允许±Inf和NaN；结果可能包含Inf或NaN。
- 图模式支持0D~25D输入，aclnn接口支持0D~8D输入。
- 默认确定性实现。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_softplus_v2_grad](./examples/test_aclnn_softplus_v2_grad.cpp) | 通过[aclnnSoftplusBackward](./docs/aclnnSoftplusBackward.md)接口方式调用SoftplusV2Grad算子。    |
| 图模式调用 | [test_geir_softplus_v2_grad](./examples/test_geir_softplus_v2_grad.cpp)   | 通过<a href="op_graph/softplus_v2_grad_proto.h">算子IR</a>构图方式调用SoftplusV2Grad算子。 |
