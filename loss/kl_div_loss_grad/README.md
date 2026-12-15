# KlDivLossGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                            |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>                                | ×     |
| <term>Atlas A2系列产品</term>                                | ×     |
| <term>Atlas 200I/500 A2推理产品</term>                       |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：计算[aclnnKlDiv](https://gitcode.com/cann/ops-math/blob/master/math/kl_div_v2/docs/aclnnKlDiv.md)的反向传播，即 KL散度损失对输入`input`的梯度。
- 计算公式：

  前向损失的逐元素形式为 $l = target \times (\log target - input)$（`log_target=false`，此时`target`为概率值）或 $l = \exp(target) \times (target - input)$（`log_target=true`，此时`target`为对数概率值）。对`input`求偏导后，逐元素梯度为：

  $$
  y = \begin{cases}
  -grad \times target, & log\_target = false \\
  -grad \times \exp(target), & log\_target = true
  \end{cases}
  $$

  再按`reduction`对梯度做缩放：

  $$
  y = \begin{cases}
  y, & reduction = none \\
  y, & reduction = sum \\
  y / N_{total}, & reduction = mean \\
  y / N_{batch}, & reduction = batchmean
  \end{cases}
  $$

  其中 $N_{total}$ 为`input`的元素总数， $N_{batch}$ 为`input`的第0维大小（batch数）。

## 参数说明

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 130px">
  <col style="width: 130px">
  <col style="width: 360px">
  <col style="width: 250px">
  <col style="width: 130px">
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
      <td>梯度反向输入，公式中的输入grad。shape需要能够广播到input与target的<a href="../../docs/zh/context/broadcast_relationship.md">broadcast</a>结果形状。维度不超过8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>前向的输入张量，公式中的输入input。shape需要与target满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。维度不超过8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>真实的标签，公式中的输入target。log_target为true时按对数概率解释。shape需要与input满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。维度不超过8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>可选属性</td>
      <td><ul><li>指定要应用到输出的缩减方式，对应公式中的缩放分支。</li><li>取值支持"none" | "mean" | "sum" | "batchmean"。</li><li>默认值为"mean"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>log_target</td>
      <td>可选属性</td>
      <td><ul><li>是否对target进行log空间转换，对应公式中的分支选择。</li><li>默认值为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反向计算得到的梯度，公式中的输出y。shape与input相同。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

  上表为算子IR（`op_graph/kl_div_loss_grad_proto.h`）定义的参数。通过aclnn API调用时参数命名不同，对应关系如下：

  | 算子IR参数 | aclnn API参数 | 说明 |
  |:---|:---|:---|
  | grad | gradOutput | 同一参数的不同命名 |
  | input | self | 同一参数的不同命名 |
  | target | target | 命名一致 |
  | y | out | 同一参数的不同命名 |
  | reduction（STRING） | reduction（int64_t） | aclnn API使用整型枚举0（'none'）\| 1（'mean'）\| 2（'sum'）\| 3（'batchmean'） |
  | log_target（BOOL） | logTarget（bool） | 同一属性的不同命名 |

  - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持BFLOAT16、FLOAT16、FLOAT。

## 约束说明

- 数据格式仅支持ND。
- 通过GE图模式或Kernel直调调用时，grad、input、target与y的数据类型必须一致，取值仅支持BFLOAT16、FLOAT16、FLOAT；不一致时算子tiling阶段报错。通过aclnn API调用时，out的数据类型只需在支持列表内，且可由self的数据类型转换得到。
- input的shape与y的shape必须相同。
- input与target的shape需满足broadcast关系；grad的shape需能广播到broadcast(input, target)的结果形状，否则通过aclnn API调用时返回ACLNN_ERR_PARAM_INVALID（161002）。
- grad、input、target与y的维度个数（rank）均不超过8。
- reduction取值域：算子IR支持"none"、"mean"、"sum"、"batchmean"，tiling阶段对其余字符串报错；aclnn API支持整型0、1、2、3，其余取值返回ACLNN_ERR_PARAM_INVALID（161002）。
- reduction为"mean"或"batchmean"时，input不可为空Tensor（存在元素数为0的维度），否则tiling阶段报错。
- 空Tensor（存在零长度维、元素总数为0）：通过GE图模式或Kernel直调调用时，input为空Tensor的请求在tiling阶段报错（reduction为"none"或"sum"时同样报错），不下发设备计算；通过aclnn API调用时，第一段接口直接返回ACLNN_SUCCESS且workspaceSize为0，不下发设备计算，y内容保持调用前的内存内容。
- 动态shape：算子定义声明支持动态shape与动态rank（`op_host/kl_div_loss_grad_def.cpp`中DynamicShapeSupportFlag、DynamicRankSupportFlag、DynamicCompileStaticFlag均为true）。非直调通路下shape中的-1表示未知维、-2表示未知rank，未知维在编译期不参与元素数推导，reduction为"mean"或"batchmean"时需在执行期确定实际shape。通过aclnn API调用时所有输入shape必须已确定，不接受未知维。
- log_target为true时计算包含exp(target)：Ascend 950PR&950DT系列产品上exp在FP32精度下计算（输入先转FP32、结果再转回输入类型），exp溢出阈值约为88.72（target > 约88.72时exp(target)为inf）；最终输出是否为inf取决于exp(target)×gradOutput×缩放系数是否超出输出数据类型的表示范围，而非仅由target的输入域决定。
- 次正规数（subnormal）输入按IEEE 754语义参与计算，中间计算在FLOAT精度下进行。
- 确定性计算：KlDivLossGrad默认确定性实现。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_kl_div_loss_grad.cpp](examples/test_aclnn_kl_div_loss_grad.cpp) | 通过[aclnnKlDivBackward](docs/aclnnKlDivBackward.md)接口方式调用KlDivLossGrad算子。 |
| GE图模式  | - | 通过[算子IR](op_graph/kl_div_loss_grad_proto.h)构图方式调用KlDivLossGrad算子。 |
