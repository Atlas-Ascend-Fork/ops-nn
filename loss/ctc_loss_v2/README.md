# CtcLossV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>         |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算连接时序分类损失值。

- 计算公式：
  定义$y_{k}^{t}$表示在时刻$t$时真实字符为$k$的概率。（一般地，$y_{k}^{t}$是经过softmax之后的输出矩阵中的一个元素）。将字符集$L^{'}$可以构成的所有序列的集合称为$L^{'T}$，将$L^{'T}$中的任意一个序列称为路径，并标记为$π$。$π$的分布为公式(1)：

  $$
  p(π|x)=\prod_{t=1}^{T}y^{t}_{π_{t}} , \forall π \in L'^{T}. \tag{1}
  $$

  定义多对一(many to one)映射B: $L^{'T} \to L^{\leq T}$，通过映射B计算得到$l \in L^{\leq T}$的条件概率，等于对应于$l$的所有可能路径的概率之和，公式(2):

  $$
  p(l|x)=\sum_{π \in B^{-1}(l)}p(π|x).\tag{2}
  $$

  将找到使$p(l|x)$值最大的$l$的路径的任务称为解码，公式(3)：

  $$
  h(x)=^{arg \  max}_{l \in L^{ \leq T}} \ p(l|x).\tag{3}
  $$

  当zeroInfinity为True时

  $$
  h(x)=\begin{cases}0,&h(x) == Inf \text{ or } h(x) == -Inf \\h(x),&\text { else }\end{cases}
  $$

  <term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：当前实现不读取zeroInfinity，上述公式不生效，无穷损失不会被置零。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
    <col style="width: 170px">
    <col style="width: 170px">
    <col style="width: 352px">
    <col style="width: 213px">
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
      <td>log_probs</td>
      <td>输入</td>
      <td>表示输出的对数概率，公式中的y。shape为(T, N, C)或(T, C)，其中T为输入长度、N为批处理大小、C为类别数（含空白标识）。通过aclnn调用时支持(T, N, C)和(T, C)两种shape，(T, C)按N=1处理；直接构造CTCLossV2图节点时，log_probs必须为三维(T, N, C)。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>targets</td>
      <td>输入</td>
      <td>表示包含目标序列的标签，公式中的π。shape为(N, S)或(SUM(target_lengths))，其中S为不小于target_lengths中最大值的值。</td>
      <td>INT64、INT32、BOOL、FLOAT、FLOAT16。其中BOOL、FLOAT、FLOAT16仅在通过aclnn调用时支持，接口内部将其转成INT64后计算；算子原型和kernel只接受INT64、INT32。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_lengths</td>
      <td>输入</td>
      <td>表示输入序列的实际长度，公式中的T为input_lengths中的元素。元素个数为N。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target_lengths</td>
      <td>输入</td>
      <td>表示目标序列的实际长度，公式中的l的长度为target_lengths中的元素。元素个数为N。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>blank</td>
      <td>属性</td>
      <td>表示空白标签的类别编号，默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>归约模式，默认值为<code>mean</code>。输出为逐样本损失（shape为(N,)，数值语义等效<code>none</code>）；reduction属性当前不被实现消费，仅为接口兼容保留。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>zero_infinity</td>
      <td>属性</td>
      <td>表示是否将无穷损失置零，默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>neg_log_likelihood</td>
      <td>输出</td>
      <td>表示输出的损失值，公式中的h。</td>
      <td>与log_probs一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>log_alpha</td>
      <td>输出</td>
      <td>表示输入到目标的可能跟踪的概率，公式中的p(l|x)</td>
      <td>与log_probs一致</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- targets的取值范围为[0, C-1]，且不包含blank对应的数值。
- input_lengths的取值范围为[1, T]，target_lengths的取值不小于1，且不超过input_lengths中对应的元素；长度元素为0时host侧不报错，是否受device支持以算子实现为准。
- blank的取值范围为[0, C)。
- input_lengths与target_lengths的元素个数均为N。
- <term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：当前实现不读取zero_infinity属性，取值为true时无穷损失不会被置零。
- 在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上，log_probs的数据类型为FLOAT16或BFLOAT16时，N不超过8180，C不超过200000，target_lengths的最大值不超过999；log_probs的数据类型为FLOAT时不受上述限制。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_ctc_loss_v2](./examples/arch35/test_aclnn_ctc_loss_v2.cpp) | 通过[aclnnCtcLoss](./docs/aclnnCtcLoss.md)接口方式调用CtcLossV2算子。    |
