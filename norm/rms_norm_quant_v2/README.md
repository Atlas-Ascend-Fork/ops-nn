# RmsNormQuantV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：RmsNorm算子是大模型常用的标准化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuantV2算子将RmsNorm算子以及RmsNorm归一化的输出给到1个或2个Quantize算子融合起来，减少搬入搬出操作。

- 计算公式：

  $$
  y_i=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i + beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  - divMode为True时：

    $$
    y1=round((y/scales1)+zero\_points1)
    $$

    $$
    y2=round((y/scales2)+zero\_points2)
    $$

  - divMode为False时：

    $$
    y1=round((y*scales1)+zero\_points1)
    $$

    $$
    y2=round((y*scales2)+zero\_points2)
    $$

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
      <td>x</td>
      <td>输入</td>
      <td>表示标准化过程中的源数据张量，对应公式中的`x`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>表示标准化过程中的权重张量，对应公式中的`g`。shape与x需要norm（层归一化）的维度保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scales1</td>
      <td>输入</td>
      <td>表示量化过程中得到y1的scales张量，对应公式中的`scales1`。shape需为标量、各维度均为1，或与`x`的尾部维度一致且元素总数与`gamma`相同（即与`gamma`同形，或仅相差若干前导维且这些维均为1，双向均可）。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scales2</td>
      <td>可选输入</td>
      <td>表示量化过程中得到y2的scales张量，对应公式中的`scales2`。shape需与`scales1`保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>zero_points1</td>
      <td>可选输入</td>
      <td>表示量化过程中得到y1的offset张量，对应公式中的`zero_points1`。shape需与`scales1`保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16、INT32、INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>zero_points2</td>
      <td>可选输入</td>
      <td>表示量化过程中得到y2的offset张量，对应公式中的`zero_points2`。shape需与`scales2`保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16、INT32、INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选输入</td>
      <td>表示标准化过程中的偏置项，公式中的`beta`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>用于防止除0错误，对应公式中的`epsilon`。</li><li>默认值为1e-6。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>div_mode</td>
      <td>可选属性</td>
      <td><ul><li>公式中决定量化公式是否使用除法的参数，对应公式中的`divMode`。</li><li>默认值为true。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>可选属性</td>
      <td><ul><li>表示指定数据转换后y的类型，对应公式中的`y1`或`y2`的数据类型。</li><li>输入范围为{2, 29, 34, 35, 36}，分别对应{INT8, INT4, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN}。</li><li>默认值为2。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>表示量化输出Tensor，对应公式中的`y1`。</td>
      <td>INT8、INT4、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>表示量化输出Tensor，对应公式中的`y2`。未传入`scales2`时，该输出为无效占位Tensor，不参与计算；`x`为空时占位shape为[0]，否则为[1]。</td>
      <td>INT8、INT4、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 图推导阶段允许输入存在未知维度（`-1`）和未知rank（`[-2]`）：`y1`的shape跟随`x`；传入`scales2`时`y2`的shape跟随`x`，未传入`scales2`时`y2`按参数说明中的占位规则推导。实际执行前，须具体化为满足参数说明及对应产品约束的shape。

- 满足输入shape、数据类型约束时，支持`x`为空Tensor且所有输出均为空Tensor，GE框架不执行Kernel。未启用的`y2`也推导为空Tensor。

- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
  - 所有输入张量的维度数均不超过8维（支持0-8维，其中`scales1`、`scales2`、`zero_points1`、`zero_points2`按张量量化时支持0维标量）；`gamma`的维度数不超过`x`且shape与`x`的尾部维度一致；若传入`beta`，其shape须与`gamma`一致。
  - 数据类型须满足以下约束：
    - `gamma`、`beta`（若传入）的数据类型须与`x`一致；`scales2`（若传入）的数据类型须与`scales1`一致；`zero_points1`与`zero_points2`（若同时传入）的数据类型须一致；`y1`与`y2`的数据类型一致（由`dst_type`指定）。
    - 当`x`的数据类型为FLOAT32时，`scales1`、`scales2`、`zero_points1`、`zero_points2`的数据类型均须为FLOAT32。
    - 当`x`的数据类型为FLOAT16或BFLOAT16时：若`scales1`（及`scales2`）的数据类型为FLOAT32，则`zero_points1`（及`zero_points2`）的数据类型须为FLOAT32或INT32；否则`scales1`（及`scales2`）的数据类型须与`x`保持一致同为FLOAT16或BFLOAT16，`zero_points1`（及`zero_points2`）的数据类型须与`x`保持一致或为INT8。
  - 当`y`的数据类型为INT4时，`x`、`gamma`以及`beta`的最后一维必须为偶数。
  - `zero_points2`必须在`scales2`存在的情况下，才能作为可选输入。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_rms_norm_quant](../rms_norm_quant/examples/test_aclnn_rms_norm_quant.cpp) | 通过[aclnnRmsNormQuant](../rms_norm_quant/docs/aclnnRmsNormQuant.md)接口方式调用RmsNormQuantV2算子。 |
| GE图模式 | [test_geir_rms_norm_quant_v2](examples/test_geir_rms_norm_quant_v2.cpp) | 通过[算子IR](op_graph/rms_norm_quant_v2_proto.h)构图方式调用RmsNormQuantV2算子。 |
