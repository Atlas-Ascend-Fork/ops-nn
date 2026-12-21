# DequantSwigluQuant

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>KirinX90处理器系列产品</term> | √ |
|  <term>Kirin9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：在SiLU（Sigmoid Linear Unit，也称Swish）门控线性单元激活函数前后添加dequant和quant操作，实现x的DequantSwigluQuant计算。
- 版本演进：[aclnnDequantSwigluQuantV2](./docs/aclnnDequantSwigluQuantV2.md)相比[aclnnDequantSwigluQuant](./docs/aclnnDequantSwigluQuant.md)新增`dst_type`、`round_mode`、`activate_dim`、`swiglu_mode`、`clamp_limit`、`glu_alpha`和`glu_bias`属性，支持指定输出数据类型、舍入模式、切分轴及SwiGLU变体。需要这些能力时，请使用V2接口。
- swiglu_mode为0时的计算公式：

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  swigluOut_i = SwiGLU(dequantOut_i)=SiLU(A_i)*B_i
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  其中，A<sub>i</sub>表示dequantOut<sub>i</sub>的前半部分，B<sub>i</sub>表示dequantOut<sub>i</sub>的后半部分。

- swiglu_mode为1时的计算公式：

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clamp\_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(glu\_alpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + glu\_bias)
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  其中，x\_glu表示dequantOut<sub>i</sub>的偶数索引部分，x\_linear表示dequantOut<sub>i</sub>的奇数索引部分。

- swiglu_mode为2时的计算公式：

  计算逻辑与swiglu_mode为1时相同（同为GPT-OSS变体SwiGLU，使用clamp_limit、glu_alpha和glu_bias）：

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clamp\_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(glu\_alpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + glu\_bias)
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  与swiglu_mode为1的区别在于x\_glu与x\_linear的切分方式：swiglu_mode为2时，x\_glu表示dequantOut<sub>i</sub>的前半部分，x\_linear表示dequantOut<sub>i</sub>的后半部分（与swiglu_mode为0的切分方式一致）；swiglu_mode为1时为奇偶索引交错切分。

- swiglu_mode为3时的计算公式：

  $$
  dequantOut_i = Dequant(x_i, weight_scale, activation_scale, bias)
  $$

  $$
  gate = dequantOut_i[:, :H/2]
  $$

  $$
  up = dequantOut_i[:, H/2:]
  $$

  $$
  gate = SiLU(gate) = gate * sigmoid(gate)
  $$

  $$
  gate = gate.clamp(max=clamp\_limit)
  $$

  $$
  up = up.clamp(min=-clamp\_limit, max=clamp\_limit)
  $$

  $$
  swigluOut_i = gate * up
  $$

  $$
  out_i = Quant(swigluOut_i, quant_scale, quant_offset)
  $$

  其中，gate表示dequantOut<sub>i</sub>的前半部分，up表示dequantOut<sub>i</sub>的后半部分（与swiglu_mode为0的切分方式一致）。swiglu_mode为3使用SiLU激活函数（与swiglu_mode为0一致）和clamp限幅机制（使用clamp_limit），但不使用glu_alpha和glu_bias参数。

## 参数说明

<table style="undefined;table-layout: fixed; width: 951px"><colgroup>
  <col style="width: 221px">
  <col style="width: 144px">
  <col style="width: 213px">
  <col style="width: 257px">
  <col style="width: 116px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入待处理的数据，公式中的x。输入不支持包含±inf或nan。</td>
      <td>FLOAT16、BFLOAT16、INT32</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>weight_scale</td>
      <td>可选输入</td>
      <td>权重的反量化scale，公式中的weight_scale。默认不输入。输入不支持包含±inf或nan。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>activation_scale</td>
      <td>可选输入</td>
      <td>激活函数的反量化scale。默认不输入。输入不支持包含±inf或nan。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>bias</td>
      <td>可选输入</td>
      <td>Matmul的bias，公式中的bias。默认不输入。输入不支持包含±inf或nan。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>quant_scale</td>
      <td>可选输入</td>
      <td>量化的scale，公式中的quant_scale。默认不输入。输入不支持包含±inf或nan。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>quant_offset</td>
      <td>可选输入</td>
      <td>量化的offset。默认不输入。输入不支持包含±inf或nan。</td>
      <td>FLOAT</td>
      <td>ND</td>
     </tr>
     <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>MoE分组需要的group_index。默认不输入。输入不支持包含±inf或nan。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>activate_left</td>
      <td>可选属性</td>
      <td>表示是否对输入的左半部分做SwiGLU激活，取值为true或false。默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quant_mode</td>
      <td>可选属性</td>
      <td>表示使用动态量化或静态量化，取值为"dynamic"或"static"。默认为"static"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
     <tr>
      <td>dst_type</td>
      <td>可选属性</td>
      <td>表示指定输出y的数据类型，取值为2（INT8）、34（HIFLOAT8）、35（FLOAT8_E5M2）、36（FLOAT8_E4M3FN）、40（FLOAT4_E2M1）、41（FLOAT4_E1M2）。默认为2。</td>
      <td>INT64</td>
      <td>-</td>
     </tr>
     <tr>
      <td>round_mode</td>
      <td>可选属性</td>
      <td>表示对输出y结果的舍入模式，取值为"rint"、"round"、"floor"、"ceil"或"trunc"。默认为"rint"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
      <tr>
      <td>activate_dim</td>
      <td>可选属性</td>
      <td>表示进行SiLU计算时选择的切分轴，取值范围为[-xDim, xDim - 1]，其中xDim为输入x的维数。默认为-1。</td>
      <td>INT64</td>
      <td>-</td>
     </tr>
       <tr>
      <td>swiglu_mode</td>
      <td>可选属性</td>
      <td>表示SwiGLU的计算模式，取值0/1/2/3：0为传统SwiGLU；1为变体SwiGLU（奇偶分块）；2为变体SwiGLU（连续前后半分块）；3为变体SwiGLU（连续前后半分块，Clamp在SiLU后面）。默认为0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
      <tr>
      <td>clamp_limit</td>
      <td>可选属性</td>
      <td>表示变体SwiGLU使用的门限值。默认为7.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>glu_alpha</td>
      <td>可选属性</td>
      <td>表示变体SwiGLU使用的参数。默认为1.702。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>glu_bias</td>
      <td>可选属性</td>
      <td>表示变体SwiGLU使用的偏差参数。默认为1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
     </tr>
       <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示量化后的输出结果。</td>
      <td>INT8、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>表示动态量化时输出的量化scale；静态量化时不计算。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>：
  - 输入`group_index`：数据类型支持INT32、INT64。
  - 输出`y`：数据类型支持INT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2、HIFLOAT8。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - 输入`group_index`：数据类型仅支持INT64。
  - 输出`y`：数据类型仅支持INT8。
- <term>KirinX90处理器系列产品</term>、<term>Kirin9030处理器系列产品</term>：
  - 输入`x`：数据类型不支持BFLOAT16。
  - 输入`bias`：数据类型不支持BFLOAT16。
  - 输入`quant_scale`：数据类型不支持FLOAT16。
  - 输入`group_index`：数据类型不支持INT32。
  - 输出`y`：数据类型不支持HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2。

## 约束说明

- 输入`x`不支持空Tensor（包含零元素或零长度维度的张量）和`rank = 0`的标量输入，`x`的维数必须不小于2。
- 输出`y`的维数与输入`x`一致，且`activate_dim`对应维度的大小减半；输出`scale`的维数比输入`x`少1，其shape为输出`y`去除尾轴后的shape。
- 支持动态Shape：未知维度（-1）会传播到输出`y`和`scale`的对应维度；动态Rank（-2）时，输出`y`与输入`x`保持一致的动态Rank。
- `round_mode`的支持范围与`dst_type`相关：`dst_type`为2、35或36时仅支持"rint"；为40或41时支持"rint"、"round"、"floor"、"ceil"和"trunc"；为34时仅支持"round"。

- <term>Ascend 950PR&950DT系列产品</term>：
  - 输入`x`对应`activate_dim`的维度需要是2的倍数。
  - 当输入`x`的数据类型为INT32时，`weight_scale`不能为空；当输入`x`的数据类型不为INT32时，`weight_scale`不允许输入，传入空指针。
  - 当输入`x`的数据类型不为INT32时，`activation_scale`不允许输入，参数置为空指针。
  - 当输入`x`的数据类型不为INT32时，`bias`不允许输入，参数置为空指针。
  - 当输出`y`的数据类型为FLOAT4_E2M1、FLOAT4_E1M2时，`y`的最后一维需要是2的倍数。
  - 当`activate_dim`不是`x`的尾轴时，输出`y`的尾轴不超过5120。
  - `quant_mode`支持"static"和"dynamic"两种取值：`quant_mode`为"static"时，`quant_scale`为必选输入，支持输入`quant_offset`；`quant_mode`为"dynamic"时，`quant_offset`须传入空指针。
  - `swiglu_mode`支持取值0/1/2/3，变体SwiGLU使用`clamp_limit`参数；`swiglu_mode`为1/2时还使用`glu_alpha`和`glu_bias`参数。

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - `swiglu_mode`、`clamp_limit`、`glu_alpha`和`glu_bias`四个参数用于GPT-OSS变体SwiGLU。
  - `x`的最后一维需要是2的倍数。
  - `quant_scale`和`quant_offset`的shape约束与`group_index`及`quant_mode`相关（H为`x`最后一维的一半，即`y`的最后一维）：
    - `group_index`为空指针时，`quant_scale`可传空指针；非空时shape的元素总数必须为1或H，不限制维数。`quant_mode`为"static"且`quant_scale`非空时，`quant_offset`必须输入，元素总数规则与`quant_scale`一致；`quant_mode`为"dynamic"时，`quant_offset`必须传入空指针。
    - `group_index`非空且`quant_mode`为"static"时，`quant_scale`和`quant_offset`必须输入，shape均为[groupNum]或[groupNum, H]，其中groupNum为`group_index`的第0维。
    - `group_index`非空且`quant_mode`为"dynamic"时，`quant_scale`可传空指针；非空时，groupNum为1对应的shape为[H]或[1, H]，groupNum大于1对应的shape为[groupNum, H]；`quant_offset`必须传入空指针。
  - `activate_dim`仅支持-1。
  - 算子支持的输入张量的内存大小有上限，校验公式：weight_scale张量内存大小+bias张量内存大小+quant_scale张量内存大小+quant_offset张量内存大小 + （activation_scale张量内存大小 + scale张量内存大小）/40  + x张量最后一维H内存大小 * 10 < 192KB。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_dequant_swiglu_quant](./examples/test_aclnn_dequant_swiglu_quant.cpp) | 通过[aclnnDequantSwigluQuant](./docs/aclnnDequantSwigluQuant.md)接口方式调用DequantSwigluQuant算子。    |
| aclnn调用 | [test_aclnn_dequant_swiglu_quant_v2](./examples/test_aclnn_dequant_swiglu_quant_v2.cpp) | 通过[aclnnDequantSwigluQuantV2](./docs/aclnnDequantSwigluQuantV2.md)接口方式调用DequantSwigluQuant算子。    |
| 图模式调用 | -   | 通过[算子IR](./op_graph/dequant_swiglu_quant_proto.h)构图方式调用DequantSwigluQuant算子。 |
