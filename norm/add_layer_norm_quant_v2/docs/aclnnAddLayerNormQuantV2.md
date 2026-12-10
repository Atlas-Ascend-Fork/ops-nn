# aclnnAddLayerNormQuantV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：LayerNorm算子是大模型常用的归一化操作。AddLayerNormQuantV2算子将LayerNorm前的Add算子和LayerNorm归一化输出与1个或2个下游的量化算子融合起来，减少搬入搬出操作。LayerNorm下游的量化算子可以是Quantize、AscendQuantV2或DynamicQuant算子，具体的量化算子类型由attr入参divMode和quantMode决定。当下游有2个量化算子时，2个量化算子的算子类型、输入输出dtype组合和可选输入的组合需要完全一致。本接口相较于[aclnnAddLayerNormQuant](../../add_layer_norm_quant/docs/aclnnAddLayerNormQuant.md)，增加了LayerNorm的输出，请根据实际情况选择合适的接口。

- 计算公式：

  $$
  x = x1 + x2 + biasOptional
  $$

  $$
  y = {{x-E(x)}\over\sqrt {Var(x)+epsilon}} * gamma + beta
  $$

  - 当quantMode输入为"static"时，输出outScales1Out和outScales2Out无实际意义，取决于divMode的输入，融合的量化算子可能是Quantize或AscendQuantV2：

    - 当divMode输入为true时，融合的量化算子为Quantize，计算公式如下所示：

      $$
      y1Out = round(y / scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y / scales2Optional + zeroPoints2Optional), \quad \text{当且仅当scales2Optional存在}
      $$

    - 当divMode输入为false时，融合的量化算子为AscendQuantV2，计算公式如下所示：

      $$
      y1Out = round(y * scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y * scales2Optional + zeroPoints2Optional), \quad \text{当且仅当scales2Optional存在}
      $$

  - 当quantMode输入为"dynamic"时，输入zeroPoints1Optional和zeroPoints2Optional无实际意义。融合的量化算子是DynamicQuant，此时divMode无效：

    - 若scales1Optional和scales2Optional均无输入，则y2Out和outScales2Out输出无实际意义，可忽略。计算公式如下所示：

      $$
      outScales1Out = row\_max(abs(y))/127
      $$

      $$
      y1Out = round(y / outScales1Out)
      $$

    - 若仅输入scales1Optional，则y2Out和outScales2Out输出无实际意义，可忽略。计算公式如下所示：

      $$
      tmp1 = y * scales1Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out)
      $$

    - 若scales1Optional和scales2Optional均存在，则y2Out和outScales2Out输出有效。计算公式如下所示：

      $$
      tmp1 = y * scales1Optional, \quad tmp2 = y * scales2Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127, \quad outScales2Out = row\_max(abs(tmp2))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out),\quad y2Out = round(tmp2 / outScales2Out)
      $$

      其中row\_max代表对每行求最大值。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnAddLayerNormQuantV2GetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnAddLayerNormQuantV2`接口执行计算。

```cpp
aclnnStatus aclnnAddLayerNormQuantV2GetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  const aclTensor *biasOptional,
  const aclTensor *scales1Optional,
  const aclTensor *scales2Optional,
  const aclTensor *zeroPoints1Optional,
  const aclTensor *zeroPoints2Optional,
  const char      *quantMode,
  double           epsilon,
  bool             additionalOutput,
  bool             divMode,
  aclTensor       *y1Out,
  aclTensor       *y2Out,
  aclTensor       *xOut,
  aclTensor       *layernormRes,
  aclTensor       *outScales1Out,
  aclTensor       *outScales2Out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnAddLayerNormQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddLayerNormQuantV2GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1（aclTensor*）</td>
      <td>输入</td>
      <td>表示AddLayerNorm中加法计算的输入，将会在算子内做x1 + x2 + biasOptional的计算并对计算结果做层归一化。对应公式中的x1。</td>
      <td><ul><li>支持空Tensor。</li><li>当quantMode = "static"时，shape支持1-8维度，数据类型支持FLOAT32、FLOAT16、BFLOAT16。</li><li>当quantMode = "dynamic"时，shape支持2-8维度，数据类型支持FLOAT16、BFLOAT16。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2（aclTensor*）</td>
      <td>输入</td>
      <td>表示AddLayerNorm中加法计算的输入，将会在算子内做x1 + x2 + biasOptional的计算并对计算结果做层归一化。对应公式中的x2。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与x1保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma（aclTensor*）</td>
      <td>输入</td>
      <td>表示层归一化中的gamma参数。对应公式中的gamma。</td>
      <td><ul><li>支持空Tensor。</li><li>当quantMode = "static"时，shape支持1-8维度。</li><li>当quantMode = "dynamic"时，shape支持2-8维度。</li><li>数据类型需要与x1保持一致。</li><li>perChannel模式下shape需与x1的最后几维组成的shape相同；perTensor模式下shape为[1, x1的最后一维]；gamma的维度数不能超过x1的维度数。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta（aclTensor*）</td>
      <td>输入</td>
      <td>对应LayerNorm计算公式中的beta，表示层归一化中的beta参数。对应公式中的beta。</td>
      <td><ul><li>支持空Tensor。</li><li>当quantMode = "static"时，shape支持1-8维度。</li><li>当quantMode = "dynamic"时，shape支持2-8维度。</li><li>数据类型需要与x1保持一致。</li><li>shape需要与gamma保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>可选输入参数，可以传入满足下述约束的aclTensor，或使用nullptr占位表示该可选输入不存在。表示AddLayerNorm中加法计算的输入，将会在算子内做x1 + x2 + biasOptional的计算并对计算结果做层归一化。对应公式中的biasOptional。</td>
      <td><ul><li>支持空Tensor。</li><li>当quantMode = "static"时，shape支持1-8维度。</li><li>当quantMode = "dynamic"时，shape支持2-8维度。</li><li>数据类型需要与x1保持一致。</li><li>shape需与x1或gamma一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales1Optional（aclTensor*）</td>
      <td>可选输入</td>
      <td>可选输入参数，表示第一个被融合的量化算子中的scale/smooth输入。对应公式中的scales1Optional。</td>
      <td><ul><li>支持空Tensor。</li><li>perChannel模式下shape需与gamma一致；perTensor模式下shape为[1]。</li><li>可选输入参数传入时，数据类型以及取值约束参见<a href="#约束说明">约束说明</a>。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales2Optional（aclTensor*）</td>
      <td>可选输入</td>
      <td>可选输入参数，表示第二个被融合的量化算子中的scale/smooth输入。对应公式中的scales2Optional。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与scales1Optional保持一致。</li><li>可选输入参数传入时，取值约束参见<a href="#约束说明">约束说明</a>。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints1Optional（aclTensor*）</td>
      <td>可选输入</td>
      <td>可选输入参数，表示第一个被融合的量化算子中的zeroPoints输入，仅在quantMode = "static"时有效。对应公式中的zeroPoints1Optional。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与scales1Optional保持一致。</li><li>可选输入参数传入时，取值约束参见<a href="#约束说明">约束说明</a>。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints2Optional（aclTensor*）</td>
      <td>可选输入</td>
      <td>可选输入参数，表示第二个被融合的量化算子中的zeroPoints输入，仅在quantMode = "static"时有效。对应公式中的zeroPoints2Optional。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与scales1Optional保持一致。</li><li>可选输入参数传入时，取值约束参见<a href="#约束说明">约束说明</a>。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>quantMode（char*）</td>
      <td>输入</td>
      <td>量化模式，用于确定融合算子是静态还是动态量化算子。对应公式描述中的quantMode。取值可以是"static"或"dynamic"。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>表示对应LayerNorm中的epsilon，添加到分母中的值，以确保数值稳定。对应公式中的epsilon。不做大于0的校验，传入小于等于0时算子照常执行（方差为0时可能产生inf/NaN），仅打印告警。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>additionalOutput（bool）</td>
      <td>输入</td>
      <td>表示是否开启x=x1+x2+biasOptional的输出。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>divMode（bool）</td>
      <td>输入</td>
      <td>仅在quantMode = "static"时有效。表示静态量化处理scale的方法是乘法或除法，当传入true时，算子量化计算中会对scale作除法计算。对应公式描述中的divMode。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示LayerNorm的结果输出y被第一路量化算子量化后的结果。对应公式中的y1Out。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需要与输入x1/x2一致。</li></ul></td>
      <td>INT8</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示LayerNorm的结果输出y被第二路量化算子量化后的结果。对应公式中的y2Out。</td>
      <td><ul><li>支持空Tensor。</li><li>当scales2Optional为空指针时，y2Out为占位输出，不会被写入，不校验shape。</li><li>其他场景，shape需要与输入x1/x2一致。</li></ul></td>
      <td>INT8</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示Add的结果输出x。对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与输入x1/x2保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>layernormRes（aclTensor*）</td>
      <td>输出</td>
      <td>表示LayerNorm的结果输出layernormRes。对应公式中的y。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型和shape需要与输入x1/x2保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outScales1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示第一路动态量化计算的outScale结果输出，仅在quantMode="dynamic"时有效。对应公式中的outScales1Out。</td>
      <td><ul><li>支持空Tensor。</li><li>shape为输入x1的shape剔除gamma所占尾维后的前缀（维度数 = x1维度数 − gamma维度数）。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>0-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outScales2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示第二路动态量化计算的outScale结果输出，仅在quantMode="dynamic"时有效。对应公式中的outScales2Out。</td>
      <td><ul><li>支持空Tensor。</li><li>shape为输入x1的shape剔除gamma所占尾维后的前缀（维度数 = x1维度数 − gamma维度数）。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>0-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>如果传入参数是必选输入、输出或者必选属性，且是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>quantMode的值不是"static"或"dynamic"。</td>
    </tr>
    <tr>
      <td>输入数据类型组合不合法，合法的数据类型组合参见下文约束说明。</td>
    </tr>
    <tr>
      <td>x1、gamma、outScales1Out的shape满足如下任一条件：
      <ol>
      <li>gamma的维度和x1的维度的后几维不一致（含gamma的维度数大于x1的维度数、以及gamma逐尾维与x1不相等两种情况；static的perTensor场景gamma为[1, N]时首维1按广播处理，除外）。</li>
      <li>当量化模式为动态，即输入quantMode的值为"dynamic"时，x1的维度小于2。</li>
      <li>当量化模式为动态，即输入quantMode的值为"dynamic"时，outScales1Out的shape不为输入x1的shape剔除gamma所占尾维后的前缀（即维度数不等于x1维度数减gamma维度数，或前若干维与x1不一致）。</li></ol></td>
    </tr>
    <tr>
      <td>全部输入Tensor的shape满足以下任一等量关系：
      <ol>
      <li>x1、x2、xOut、layernormRes、y1的shape不相同；当scales2Optional可选输入存在时，该条件严格化为x1、x2、xOut、layernormRes、y1、y2的shape不相同。</li>
      <li>gamma、beta的shape不相同。</li>
      <li>当biasOptional存在时，它的shape既和gamma相异，也和x1相异。</li>
      <li>当量化模式为动态，即输入quantMode的值为"dynamic"，且在此同时scales2Optional可选输入存在时，outScales1Out的shape和outScales2Out的shape相异。</li>
      </ol>
      </td>
    </tr>
    <tr>
      <td>可选输入（scales1Optional、scales2Optional、zeroPoints1Optional、zeroPoints2Optional）的存在情况不满足特定的组合关系。</td>
    </tr>
  </tbody></table>

## aclnnAddLayerNormQuantV2

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnAddLayerNormQuantV2GetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 支持产品约束：
  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - 支持`quantMode`取值"static"或"dynamic"；`quantMode="dynamic"`时`gamma`支持2-8维。
    - `quantMode="static"`支持perChannel与perTensor两种量化模式，`quantMode="dynamic"`仅支持perChannel模式。perChannel时`scales1Optional`、`scales2Optional`、`zeroPoints1Optional`、`zeroPoints2Optional`的shape与`gamma`一致；perTensor时上述输入的shape为`[1]`，`gamma`为[1, x1的最后一维]。
    - `quantMode="static"`时，`scales1Optional`、`scales2Optional`、`zeroPoints1Optional`、`zeroPoints2Optional`的数据类型可与`x1`一致，或为FLOAT32；`quantMode="dynamic"`时须与`x1`一致（FLOAT16或BFLOAT16）。
  <!-- end id7 -->

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - 当前场景仅支持`quantMode`、`additionalOutput`、`divMode`分别取值为`static`、`false`、`false`。
    - 当前场景仅支持`scales2Optional`、`zeroPoints2Optional`为空。
    - 当前场景仅支持perTensor量化模式，即`scales1Optional`、`zeroPoints1Optional`的shape为[1]，`gamma`、`beta`的shape为[1, x1的最后一维]。
    - 当前场景仅支持`scales1Optional`、`zeroPoints1Optional`数据类型与`x1`保持一致。
  <!-- end id8 -->

  <!-- npu="310p" id9 -->
  - <term>Atlas推理系列产品</term>：
    - 当前场景仅支持`quantMode`、`additionalOutput`、`divMode`分别取值为`static`、`false`、`false`。
    - 当前场景仅支持`scales2Optional`、`zeroPoints2Optional`为空。
    - 当前场景仅支持perTensor量化模式，即`scales1Optional`、`zeroPoints1Optional`的shape为[1]，`gamma`、`beta`的shape为[1, x1的最后一维]。
    - 当前场景仅支持`scales1Optional`、`zeroPoints1Optional`数据类型与`x1`保持一致。
    - 当前场景不支持BFLOAT16类型。
    - 入参`x1`、`x2`的norm轴长度必须大于等于32字节。
  <!-- end id9 -->

- 功能维度：

  * 可选输入（scales1Optional、scales2Optional、zeroPoints1Optional、zeroPoints2Optional）支持的可选输入组合如下所示：

    | scales1Optional | scales2Optional | zeroPoints1Optional | zeroPoints2Optional | quantMode | 是否合法 |
    | --------------- | --------------- | ------------------- | ------------------- | ----------------- | :------ |
    | T               | T               | T                   | T                   | "static"          | T       |
    | T               | T               | T                   | F                   | "static"          | F       |
    | T               | T               | F                   | T                   | "static"          | F       |
    | T               | T               | F                   | F                   | "static"          | T       |
    | T               | F               | T                   | T                   | "static"          | F       |
    | T               | F               | T                   | F                   | "static"          | T       |
    | T               | F               | F                   | T                   | "static"          | F       |
    | T               | F               | F                   | F                   | "static"          | T       |
    | F               | X               | X                   | X                   | "static"          | F       |
    | T               | T               | F                   | F                   | "dynamic"         | T       |
    | T               | F               | F                   | F                   | "dynamic"         | T       |
    | F               | T               | F                   | F                   | "dynamic"         | F       |
    | F               | F               | F                   | F                   | "dynamic"         | T       |
    | X               | X               | T                   | X                   | "dynamic"         | F       |
    | X               | X               | X                   | T                   | "dynamic"         | F       |

    其中：

    - `T`代表可选输入存在或组合方式合法。
    - `F`代表可选输入不存在或组合方式不合法。
    - `X`代表任意情况均可。
- 数据类型支持说明：

  - 当`quantMode`为"static"时：

    | x1数据类型 | x2数据类型 | gamma数据类型 | beta数据类型 | bias数据类型 | scale1数据类型 | scale2数据类型 | zeroPoints1数据类型 | zeroPoints2数据类型  | y1数据类型 | y2数据类型 | x数据类型 | layernormRes数据类型 | outScale1数据类型 | outScale2数据类型 |
    | ---------- | --------- | ------------- | ----------- | ------------ | -------------- | -------------- | ------------------ | -------------------| ------------------- | --------- | ---------- | --------- | ----------------- | :--------------- |
    | FLOAT16    | FLOAT16   | FLOAT16    | FLOAT16    | FLOAT16    | FLOAT16        | FLOAT16        | FLOAT16            | FLOAT16         |     INT8      | INT8       | FLOAT16     | FLOAT16       | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16   | BFLOAT16   | BFLOAT16   | BFLOAT16       | BFLOAT16       | BFLOAT16           | BFLOAT16         |     INT8      | INT8       | BFLOAT16    | BFLOAT16      | FLOAT32           | FLOAT32          |
    | FLOAT32    | FLOAT32   | FLOAT32    | FLOAT32    | FLOAT32    | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | FLOAT32     | FLOAT32       | FLOAT32           | FLOAT32          |
    | FLOAT16    | FLOAT16   | FLOAT16    | FLOAT16    | FLOAT16    | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | FLOAT16     | FLOAT16       | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16   | BFLOAT16   | BFLOAT16   | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | BFLOAT16    | BFLOAT16       | FLOAT32           | FLOAT32          |

  - 当`quantMode`为"dynamic"时：

    | x1数据类型 | x2数据类型 | gamma数据类型 | beta数据类型 | bias数据类型 | scale1数据类型 | scale2数据类型 | zeroPoints1数据类型 | zeroPoints2数据类型 | y1数据类型 | y2数据类型 | x数据类型 | layernormRes数据类型 | outScale1数据类型 | outScale2数据类型 |
    | ---------- | --------- | ------------- | ----------- | ------------ | -------------- | -------------- | ------------------ |     ------------------- | ------------------- | --------- | ---------- | --------- | ----------------- | :--------------- |
    | FLOAT16    | FLOAT16   | FLOAT16       | FLOAT16     | FLOAT16      | FLOAT16        | FLOAT16      | FLOAT16         | FLOAT16           |     INT8      | INT8       | FLOAT16     | FLOAT16           | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16      | BFLOAT16    | BFLOAT16     | BFLOAT16       | BFLOAT16     | BFLOAT16        | BFLOAT16          |     INT8      | INT8       | BFLOAT16    | BFLOAT16          | FLOAT32           | FLOAT32          |

- 确定性计算：

  - aclnnAddLayerNormQuantV2默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_layer_norm_quant_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)              \
    do {                                     \
        std::printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

uint16_t FloatToFp16(float value)
{
    uint32_t x;
    memcpy(&x, &value, sizeof(x));
    uint16_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFF;
    if (exp <= 0)
        return sign;
    if (exp >= 31)
        return sign | 0x7C00;
    return sign | (exp << 10) | (mantissa >> 13);
}

float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        f = sign;
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mantissa << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &f, sizeof(result));
    return result;
}

std::vector<uint16_t> MakeFp16Data(size_t size, float value)
{
    uint16_t fp16Val = FloatToFp16(value);
    return std::vector<uint16_t>(size, fp16Val);
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化；失败时回收本函数内已申请的资源，避免上下文泄漏
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        *deviceAddr = nullptr;
        return ret;
    }
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        // 拷贝失败时回收本次已申请的device内存，避免调用方持有已失效地址
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    // Init 内部已在失败时回收资源，这里直接返回即可
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造，本示例调用不带bias可选输入的用例
    float eps = 1e-6;
    bool additionalOut = false;
    bool divMode = false;
    const char* quantMode = "static";

    std::vector<int64_t> xShape = {1, 32};
    std::vector<int64_t> gammaShape = {1, 32};
    std::vector<int64_t> scaleShape = {1, 32};

    std::vector<int64_t> reduceShape = {1};

    // 资源句柄统一先声明并初始化为空，配合末尾 cleanup 标签保证失败路径也能回收
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* biasDeviceAddr = nullptr;
    void* s1DeviceAddr = nullptr;
    void* z1DeviceAddr = nullptr;

    // 用于不带bias的输出 Device地址
    void* y1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* layernormResDeviceAddr = nullptr;
    void* outScales1DeviceAddr = nullptr;
    void* outScales2DeviceAddr = nullptr;

    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* s1 = nullptr;
    aclTensor* z1 = nullptr;

    // 用于不带bias的aclTensor
    aclTensor* y1 = nullptr;
    aclTensor* y2 = nullptr;
    aclTensor* x = nullptr;
    aclTensor* layernormRes = nullptr;
    aclTensor* outScales1 = nullptr;
    aclTensor* outScales2 = nullptr;

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);
    int64_t scaleShapeSize = GetShapeSize(scaleShape);
    int64_t reduceShapeSize = GetShapeSize(reduceShape);
    int64_t y1Size = GetShapeSize(xShape);
    int64_t xSize = GetShapeSize(xShape);
    int64_t layernormResSize = GetShapeSize(xShape);

    std::vector<uint16_t> x1HostData = MakeFp16Data(xShapeSize, 1.0f);
    std::vector<uint16_t> x2HostData = MakeFp16Data(xShapeSize, 1.0f);
    std::vector<uint16_t> gammaHostData = MakeFp16Data(gammaShapeSize, 1.0f);
    std::vector<uint16_t> betaHostData = MakeFp16Data(gammaShapeSize, 1.0f);
    std::vector<uint16_t> biasHostData = MakeFp16Data(gammaShapeSize, 1.0f);

    std::vector<uint16_t> s1HostData = MakeFp16Data(scaleShapeSize, 1.0f);
    std::vector<uint16_t> z1HostData = MakeFp16Data(scaleShapeSize, 1.0f);

    // 用于不带bias的HostData
    std::vector<int8_t> y1HostData(xShapeSize, 0);
    std::vector<int8_t> y2HostData(xShapeSize, 0);
    std::vector<uint16_t> xHostData(xShapeSize, 0);
    std::vector<uint16_t> layernormResHostData(xShapeSize, 0);
    std::vector<float> outScales1HostData(reduceShapeSize, 0);
    std::vector<float> outScales2HostData(reduceShapeSize, 0);

    // 结果回读缓冲区同样先声明，避免 goto cleanup 跨越带初始化的局部变量
    std::vector<int8_t> resultDataY1(xShapeSize, 0);
    std::vector<int8_t> resultDataY2(xShapeSize, 0);
    std::vector<uint16_t> resultDataX(xShapeSize, 0);
    std::vector<uint16_t> resultDataLayernormRes(xShapeSize, 0);

    // 创建self aclTensor
    ret = CreateAclTensor(x1HostData, xShape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(x2HostData, xShape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(betaHostData, gammaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT16, &beta);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(biasHostData, gammaShape, &biasDeviceAddr, aclDataType::ACL_FLOAT16, &bias);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(s1HostData, scaleShape, &s1DeviceAddr, aclDataType::ACL_FLOAT16, &s1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(z1HostData, scaleShape, &z1DeviceAddr, aclDataType::ACL_FLOAT16, &z1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    // 创建不带 bias 的 aclTensor
    ret = CreateAclTensor(y1HostData, xShape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(y2HostData, xShape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(layernormResHostData, xShape, &layernormResDeviceAddr, aclDataType::ACL_FLOAT16,
                          &layernormRes);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outScales1HostData, reduceShape, &outScales1DeviceAddr, aclDataType::ACL_FLOAT, &outScales1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outScales2HostData, reduceShape, &outScales2DeviceAddr, aclDataType::ACL_FLOAT, &outScales2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    // aclnnAddLayerNormQuantV2接口调用示例

    // 1. 不带bias可选输入的示例
    // 调用aclnnAddLayerNormQuantV2第一段接口
    ret = aclnnAddLayerNormQuantV2GetWorkspaceSize(x1, x2, gamma, beta, nullptr, s1, nullptr, z1, nullptr, quantMode,
                                                   eps, additionalOut, divMode, y1, y2, x, layernormRes, outScales1,
                                                   outScales2, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              goto cleanup);

    // 2. 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }
    // 3. 调用aclnnAddLayerNormQuantV2第二段接口
    ret = aclnnAddLayerNormQuantV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormQuantV2 failed. ERROR: %d\n", ret); goto cleanup);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改

    ret = aclrtMemcpy(resultDataY1.data(), resultDataY1.size() * sizeof(resultDataY1[0]), y1DeviceAddr,
                      y1Size * sizeof(resultDataY1[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret); goto cleanup);
    LOG_PRINT("==== AddLayerNormQuantV2 y1 output\n");
    for (int64_t i = 0; i < y1Size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultDataY1[i]);
    }

    // y2 在本示例配置下无实际意义：调用 GetWorkspaceSize 时 scales2、zeroPoints2 均传 nullptr。
    // 依据 README.md 中「scales2 不存在时 y2Out 输出无实际意义，可忽略」的说明，不读取、不打印 y2，
    // 避免打印未定义输出。
    LOG_PRINT("==== AddLayerNormQuantV2 y2 output: skipped (scales2 is nullptr, y2Out is undefined)\n");

    // x 仅在 additionalOut=true 时有效：依据 aclnn_add_layer_norm_quant_v2.h 中 additionalOutput 的说明，
    // 为 false 时算子不写 xOut，xOut 为脏数据，不应读取或打印。
    if (additionalOut) {
        ret = aclrtMemcpy(resultDataX.data(), resultDataX.size() * sizeof(resultDataX[0]), xDeviceAddr,
                          xSize * sizeof(resultDataX[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret);
                  goto cleanup);
        LOG_PRINT("==== AddLayerNormQuantV2 x output\n");
        for (int64_t i = 0; i < xSize; i++) {
            LOG_PRINT("result[%ld] is: %f\n", i, Fp16ToFloat(resultDataX[i]));
        }
    } else {
        LOG_PRINT("==== AddLayerNormQuantV2 x output: skipped (additionalOut=false, xOut is undefined)\n");
    }

    ret = aclrtMemcpy(resultDataLayernormRes.data(), resultDataLayernormRes.size() * sizeof(resultDataLayernormRes[0]),
                      layernormResDeviceAddr, layernormResSize * sizeof(resultDataLayernormRes[0]),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret); goto cleanup);
    LOG_PRINT("==== AddLayerNormQuantV2 layernormRes output\n");
    for (int64_t i = 0; i < layernormResSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, Fp16ToFloat(resultDataLayernormRes[i]));
    }

cleanup:
    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改；成功与失败路径统一在此回收
    if (x1 != nullptr) {
        aclDestroyTensor(x1);
    }
    if (x2 != nullptr) {
        aclDestroyTensor(x2);
    }
    if (beta != nullptr) {
        aclDestroyTensor(beta);
    }
    if (gamma != nullptr) {
        aclDestroyTensor(gamma);
    }
    if (bias != nullptr) {
        aclDestroyTensor(bias);
    }
    if (s1 != nullptr) {
        aclDestroyTensor(s1);
    }
    if (z1 != nullptr) {
        aclDestroyTensor(z1);
    }

    if (y1 != nullptr) {
        aclDestroyTensor(y1);
    }
    if (y2 != nullptr) {
        aclDestroyTensor(y2);
    }
    if (x != nullptr) {
        aclDestroyTensor(x);
    }
    if (layernormRes != nullptr) {
        aclDestroyTensor(layernormRes);
    }
    if (outScales1 != nullptr) {
        aclDestroyTensor(outScales1);
    }
    if (outScales2 != nullptr) {
        aclDestroyTensor(outScales2);
    }

    // 7. 释放device资源，需要根据具体API的接口定义修改
    if (x1DeviceAddr != nullptr) {
        aclrtFree(x1DeviceAddr);
    }
    if (x2DeviceAddr != nullptr) {
        aclrtFree(x2DeviceAddr);
    }
    if (gammaDeviceAddr != nullptr) {
        aclrtFree(gammaDeviceAddr);
    }
    if (betaDeviceAddr != nullptr) {
        aclrtFree(betaDeviceAddr);
    }
    if (biasDeviceAddr != nullptr) {
        aclrtFree(biasDeviceAddr);
    }
    if (s1DeviceAddr != nullptr) {
        aclrtFree(s1DeviceAddr);
    }
    if (z1DeviceAddr != nullptr) {
        aclrtFree(z1DeviceAddr);
    }

    if (y1DeviceAddr != nullptr) {
        aclrtFree(y1DeviceAddr);
    }
    if (y2DeviceAddr != nullptr) {
        aclrtFree(y2DeviceAddr);
    }
    if (xDeviceAddr != nullptr) {
        aclrtFree(xDeviceAddr);
    }
    if (layernormResDeviceAddr != nullptr) {
        aclrtFree(layernormResDeviceAddr);
    }
    if (outScales1DeviceAddr != nullptr) {
        aclrtFree(outScales1DeviceAddr);
    }
    if (outScales2DeviceAddr != nullptr) {
        aclrtFree(outScales2DeviceAddr);
    }

    if (workspaceSize > 0 && workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
