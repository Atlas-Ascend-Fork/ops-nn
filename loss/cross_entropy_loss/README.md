# CrossEntropyLoss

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

- 算子功能：计算输入的交叉熵损失。
- 计算表达式：

  label\_smoothing为0时，交叉熵损失loss的计算公式为（公式中x对应输入input，y对应输入target）：
  $$
  l_n = -weight_{y_n}*log\frac{exp(x_{n,y_n})}{\sum_{c=1}^Cexp(x_{n,c})}*1\{y_n\ !=\ ignore\_index \}
  $$
  $$
  loss=\begin{cases}\sum_{n=1}^N\frac{1}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignore\_index \}}l_n,&\text{if reduction = ‘mean’} \\\sum_{n=1}^Nl_n,&\text {if reduction = ‘sum’}\\\{l_0,l_1,...,l_{N-1}\},&\text{if reduction = ‘none’}\end{cases}
  $$
  log\_prob计算公式为：
  $$
  lse_n = log\sum_{c=1}^{C}exp(x_{n,c})
  $$
  $$
  logProb_{n,c} = x_{n,c} - lse_n
  $$

  label\_smoothing不为0时，损失在上述结果与均匀分布平滑项之间插值。记平滑项为：
  $$
  smooth_n = -\sum_{c=1}^{C}weight_c*logProb_{n,c}*1\{y_n\ !=\ ignore\_index \}
  $$
  则各归约方式下的损失为：
  $$
  loss=\begin{cases}(1-label\_smoothing)*mean_n+\frac{label\_smoothing}{C}*\frac{\sum_{n=1}^Nsmooth_n}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignore\_index \}},&\text{if reduction = ‘mean’} \\(1-label\_smoothing)*\sum_{n=1}^Nl_n+\frac{label\_smoothing}{C}*\sum_{n=1}^Nsmooth_n,&\text{if reduction = ‘sum’}\\(1-label\_smoothing)*l_n+\frac{label\_smoothing}{C}*smooth_n,&\text{if reduction = ‘none’}\end{cases}
  $$
  其中$mean_n$为reduction = ‘mean’时上式的归约结果。

  zloss计算公式为（当前版本未实现，仅作接口语义说明）：
  $$
  zloss_n = lse\_square\_scale\_for\_zloss *（lse_n）^2
  $$
  其中，N为batch数，C为标签数。

## 参数说明

参数名与排列顺序与算子定义（op_host/cross_entropy_loss_def.cpp）保持一致，顺序为输入、输出、属性。

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
</thead>
<tbody>
<tr><td>input</td><td>输入</td><td>形状为[N,C]的logits，对应公式中的x。N为batch数，C为标签数。</td><td>FLOAT16、BFLOAT16、FLOAT32</td><td>ND</td></tr>
<tr><td>target</td><td>输入</td><td>形状为[N]的类标签索引，对应公式中的y。取值范围为[0,C)，指定ignore_index时也可等于ignore_index。</td><td>INT32、INT64（INT32仅Ascend 950PR&950DT系列产品支持，Atlas A2/A3系列产品仅支持INT64）</td><td>ND</td></tr>
<tr><td>weight</td><td>可选输入</td><td>形状为[C]的逐类别缩放权重，对应公式中的weight。未提供时等效为全1。</td><td>FLOAT32</td><td>ND</td></tr>
<tr><td>loss</td><td>输出</td><td>损失结果，对应公式中的loss。reduction为none时形状为[N]，为mean或sum时形状为[1]。</td><td>与input相同</td><td>ND</td></tr>
<tr><td>log_prob</td><td>输出</td><td>输出给反向计算的logsoftmax结果，对应公式中的logProb，形状与input相同为[N,C]。</td><td>与input相同</td><td>ND</td></tr>
<tr><td>zloss</td><td>输出</td><td>辅助损失，对应公式中的zloss，形状恒为[1]。zloss功能当前版本未实现，该输出为形状占位的保留输出，算子不写入其内容，其值未定义。</td><td>与input相同</td><td>ND</td></tr>
<tr><td>lse_for_zloss</td><td>输出</td><td>zloss场景输出给反向的Tensor，对应公式中的lse，形状恒为[1]。zloss功能当前版本未实现，该输出为形状占位的保留输出，算子不写入其内容，其值未定义。</td><td>与input相同</td><td>ND</td></tr>
<tr><td>reduction</td><td>可选属性</td><td>loss的归约方式，支持none、mean、sum，默认mean。</td><td>STRING</td><td>-</td></tr>
<tr><td>ignore_index</td><td>可选属性</td><td>指定被忽略的标签值，默认-100。target取值为[0,C)的非负类标签，因此ignore_index为负数（含默认值-100）时不会与任何target相等，即不忽略任何样本；为非负数时，忽略target中等于该值的样本。</td><td>INT</td><td>-</td></tr>
<tr><td>label_smoothing</td><td>可选属性</td><td>计算loss时的平滑量，取值范围为[0.0,1.0]，默认0.0。</td><td>FLOAT</td><td>-</td></tr>
<tr><td>lse_square_scale_for_zloss</td><td>可选属性</td><td>zloss计算所需的scale，默认0.0。zloss功能当前版本未实现，该属性不生效且不做取值校验。</td><td>FLOAT</td><td>-</td></tr>
<tr><td>return_zloss</td><td>可选属性</td><td>控制是否返回zloss输出，默认false。zloss功能当前版本未实现，该属性不生效。</td><td>BOOL</td><td>-</td></tr>
</tbody>
</table>

## 约束说明

- target仅支持类标签索引，不支持概率输入。
- input必须为rank-2的[N,C]，target必须为rank-1的[N]且与input的第0维相等；提供weight时必须为rank-1的[C]。不支持广播。
- weight的数据类型固定为FLOAT32，不随input的数据类型变化。
- 四个输出的数据类型与input相同；输出要求为连续Tensor。
- 在<term>Ascend 950PR&950DT系列产品</term>上，当target为int32类型时，ignore_index取值不能大于2147483647，超出时返回校验失败。
- zloss相关功能当前版本未实现：属性lse_square_scale_for_zloss与return_zloss不生效（lse_square_scale_for_zloss不做取值校验，取值不影响计算结果）；输出zloss与lse_for_zloss为形状占位的保留输出，必须按契约形状传入，但算子不写入其内容，其值未定义，不得作为计算结果使用。

### 空Tensor与零长维

- 动态Shape声明（DynamicShapeSupportFlag与DynamicRankSupportFlag均为true）下，Shape推导不拒绝N为0或C为0的输入；N为0时，loss在reduction为none时为空Tensor（shape为[0]），log_prob为空Tensor（shape为[0,C]）。
- 在<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>上，N为0（C大于0或C为0）时算子不进行实际计算，reduction为mean时loss[0]为NaN，为sum时loss[0]为0；N不为0且C为0时返回错误码561002。
- 在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上，N为0或C为0时，除上述输出shape外的行为未在仓内用例覆盖，调用方不应依赖其具体取值。
- 上述边界输入均未在仓内用例覆盖。

### 动态Shape与动态Rank

- 算子声明支持动态Shape与动态Rank（DynamicShapeSupportFlag与DynamicRankSupportFlag均为true）。
- 输入为未知Rank（-2）时，loss与log_prob同样推导为未知Rank；具体化后仍必须满足上述rank-2/rank-1约束，否则在Shape推导阶段返回校验失败。
- 动态Shape下reduction决定loss的形状：none为[N]，mean/sum为[1]。

### 数值行为

- 计算在FLOAT32精度下进行，logsoftmax采用减最大值的稳定形式；FLOAT16与BFLOAT16输入先转FLOAT32计算，输出再转回输入类型。
- 归约方式为mean且有效权重之和为0（例如所有样本均被ignore_index忽略）时，结果为NaN（与除0语义一致）。
- 其余数值边界（input含NaN/±Inf的传播、N=0或C=0的行为）未在仓内用例覆盖，此处不作声明。

### 错误与拒绝条件

以下条件由Shape推导与Tiling校验，GE图模式下返回失败状态，aclnn调用下返回对应错误码（见[aclnnCrossEntropyLoss](docs/aclnnCrossEntropyLoss.md)的返回值章节）。

| 拒绝条件 | 说明 |
| --- | --- |
| input的数据类型不在{FLOAT16, FLOAT32, BFLOAT16}内 | 数据类型校验失败 |
| target的数据类型不在支持范围内（Ascend 950PR&950DT系列产品为{INT32, INT64}，Atlas A2/A3系列产品为{INT64}） | 数据类型校验失败 |
| weight的数据类型不是FLOAT32 | 数据类型校验失败 |
| input的Rank不等于2，或target的Rank不等于1 | 形状校验失败 |
| target的第0维与input的第0维不相等 | 形状校验失败 |
| weight的第0维与input的第1维不相等 | 形状校验失败 |
| input的N不为0且C为0 | 形状校验失败 |
| lossOut的shape与reduction不自洽（reduction为"none"时应与input第0维一致，否则应为[1]） | 形状校验失败 |
| reduction不为"none"时，zlossOut的元素个数不为1（元素个数为0表示不需要该输出，跳过校验） | 形状校验失败 |
| target为int32类型时，ignore_index大于2147483647（仅Ascend 950PR&950DT系列产品） | 属性取值校验失败 |
| reduction不在{none, mean, sum}内 | 属性取值校验失败 |
| label_smoothing不在[0.0, 1.0]内 | 属性取值校验失败 |

## 调用说明

<table style="table-layout: fixed; width: 1000px">
<colgroup><col style="width: 180px"><col style="width: 220px"><col style="width: 600px"></colgroup>
<thead><tr><th>调用方式</th><th>调用样例</th><th>说明</th></tr></thead>
<tbody>
<tr><td>aclnn API</td><td><a href="examples/test_aclnn_cross_entropy_loss.cpp">test_aclnn_cross_entropy_loss</a></td><td>通过<a href="docs/aclnnCrossEntropyLoss.md">aclnnCrossEntropyLoss</a>接口方式调用CrossEntropyLoss算子。</td></tr>
<tr><td>GE图模式</td><td>-</td><td>通过<a href="op_graph/cross_entropy_loss_proto.h">算子IR</a>构图调用CrossEntropyLoss算子。</td></tr>
</tbody>
</table>
