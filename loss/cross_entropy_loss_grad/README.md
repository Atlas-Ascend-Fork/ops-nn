# CrossEntropyLossGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：aclnnCrossEntropyLoss的反向传播。
- **计算公式**：
  $$
  ignoreMask_{target(t)}=\begin{cases}
  1, &target(t) ≠ ignoreIndex \\
  0, &target(t) = ignoreIndex
  \end{cases}
  $$

  $$
  smoothLossGrad=\begin{cases}
  grad / sum(weight_{target}* ignoreMask) * labelSmoothing / C, &reduction = mean \\
  grad * labelSmoothing / C, &reduction = sum \\
  grad * labelSmoothing / C, &reduction = none
  \end{cases}
  $$

  $$
  lossOutGrad=\begin{cases}
  grad * (1-labelSmoothing) / sum(weight_{target}* ignoreMask) * ignoreMask, &reduction = mean \\
  grad * (1-labelSmoothing) * ignoreMask, &reduction = sum \\
  grad * (1-labelSmoothing) * ignoreMask, &reduction = none
  \end{cases}
  $$

  $$
  nllLossGrad = lossOutGrad * weight_{target}
  $$

  $$
  logSoftmaxGradLossOutSubPart = exp(logProb) * nllLossGrad
  $$

  $$
  predictionsGradLossOut_{ij}=\begin{cases}
  nllLossGrad_i, & j=target(i)  \\
  0, & j ≠ target(i)
  \end{cases}
  $$

  $$
  predictionsGradLossOut = logSoftmaxGradLossOutSubPart - predictionsGradLossOut
  $$

  $$
  smoothLossGrad = smoothLossGrad * ignoreMask
  $$

  $$
  logSoftmaxGradSmoothLoss = smoothLossGrad * weight
  $$

  $$
  predictionsGradSmoothLoss = exp(logProb) * sum(logSoftmaxGradSmoothLoss) - logSoftmaxGradSmoothLoss
  $$

  不涉及zloss场景输出：

  $$
  xGrad_{out} = predictionsGradLossOut + predictionsGradSmoothLoss
  $$

  zloss场景：

  $$
  gradZ=\begin{cases}
  grad + gradZloss, & 传入gradZloss  \\
  grad, & 不传gradZloss
  \end{cases}
  $$

  $$
  zlossGrad=\begin{cases}
  gradZ / sum(ignoreMask), & &reduction = mean  \\
  gradZ, & &reduction = sum \\
  gradZ, & &reduction = none
  \end{cases}
  $$

  $$
  lseGrad = 2 * lseSquareScaleForZloss * lseForZloss * ignoreMask * zlossGrad
  $$

  $$
  zlossOutputGrad = exp(logProb) * lseGrad
  $$

  zloss场景输出：

  $$
  xGrad_{out} = xGrad_{out} + zlossOutputGrad
  $$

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
      <td><ul>正向输出loss的梯度，公式中的grad。</ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>logProb</td>
      <td>输入</td>
      <td><ul>正向输入的logSoftmax计算结果，公式中的logProb。</ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td><ul><li>类索引，公式中的target。</li><li>取值范围为[0, C)。当ignoreIndex大于或等于0时，取值也可以等于ignoreIndex。</li></ul></td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td><ul><li>表示为每个类别指定的缩放权重，公式中的weight。</li><li>默认为全1。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradZloss</td>
      <td>可选输入</td>
      <td><ul><li>正向输出zloss的梯度，公式中的gradZloss。</li><li>预留参数，当前不生效，建议不传入。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lseForZloss</td>
      <td>可选输入</td>
      <td><ul><li>zloss相关输入，如果lseSquareScaleForZloss非0，正向额外输出的lseForZloss中间结果给反向用于计算lse，公式中的lseForZloss。</li><li>预留参数，当前不生效，建议不传入。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>可选属性</td>
      <td><ul><li>指定要应用于输出的归约方式。</li><li>默认值为“mean”。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ignoreIndex</td>
      <td>可选属性</td>
      <td><ul><li>指定被忽略的标签值。</li><li>默认值为-100。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>labelSmoothing</td>
      <td>可选属性</td>
      <td><ul><li>表示计算loss时的平滑量。</li><li>取值范围为[0.0, 1.0]，0.0表示不做平滑。</li><li>默认值为0.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>lseSquareScaleForZloss</td>
      <td>可选属性</td>
      <td><ul><li>表示zloss计算所需的scale。</li><li>预留参数，当前不生效，传入0.0即可。</li><li>默认值为0.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td><ul>梯度计算结果，对应公式中的out。</ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：target仅支持INT64。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：labelSmoothing仅支持0.0。

## 约束说明

  - target仅支持类标签索引，不支持概率输入。
  - <term>Ascend 950PR&950DT系列产品</term>：当target为int32类型时，ignoreIndex取值不能大于2147483647，超出时返回校验失败。
  - grad、logProb、gradZloss、lseForZloss、out数据类型需保持一致。
  - weight的shape需与logProb的第二维（即C）相等，不传入时按全1处理。
  - ignoreIndex仅在取值大于或等于0时生效。取值小于0时不屏蔽任何行，此时target的取值仍须落在[0, C)范围内。
  - 预留参数当前不生效：传入gradZloss、lseForZloss，或将lseSquareScaleForZloss设置为非0.0，均不会改变计算结果。
  - 空Tensor：当logProb的元素数为0（N为0或C为0）时，算子走空Tensor早退路径直接返回，out为与logProb同形的空Tensor，不做计算；此时grad/target须满足各自shape约束（N为0时二者相应为空Tensor），不参与计算。
  - 非连续Tensor：全部输入支持非连续Tensor，算子内部自动转换为连续内存后计算；输出要求为连续Tensor。
  - 动态shape：<term>Ascend 950PR&950DT系列产品</term>支持未知维（-1）与未知rank（-2）的输入描述，具体化后仍须满足参数说明中各参数的shape约束。
  - 取值域：输入要求为有限值。当grad、logProb、weight中包含inf、nan或浮点类型边界值（如类型最大值、最小正规数）时，输出不保证与参考实现一致。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_cross_entropy_loss_grad](examples/test_aclnn_cross_entropy_loss_grad.cpp) | 通过[aclnnCrossEntropyLossGrad](docs/aclnnCrossEntropyLossGrad.md)接口方式调用CrossEntropyLossGrad算子。 |
| GE图模式  | -                                                                                     | 通过[算子IR](op_graph/cross_entropy_loss_grad_proto.h)构图方式调用CrossEntropyLossGrad算子。 |
