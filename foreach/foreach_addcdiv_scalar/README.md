# ForeachAddcdivScalar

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
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：对多个张量进行逐元素加、乘、除操作，$x2_{i}$和$x3_{i}$进行逐元素相除，并将结果乘以scalar，再与$x1_{i}$相加。
- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}], x3 = [{x3_0}, {x3_1}, ... {x3_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = {x1}_{i}+ \frac{{x2}_{i}}{{x3}_{i}}\times{scalar} (i=0,1,...n-1)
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
      <td>x1</td>
      <td>输入</td>
      <td>表示混合运算中加法的第一个输入张量列表，对应公式中的`x1`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示混合运算中除法的第一个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x3</td>
      <td>输入</td>
      <td>表示混合运算中除法的第二个输入张量列表，对应公式中的`x3`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>输入</td>
      <td>表示混合运算中乘法的第二个输入标量，对应公式中的`scalar`。V1为aclTensor；V2为aclScalar。数据类型与入参`x1`具有一定对应关系：V1当`x1`为FLOAT32、FLOAT16时数据类型与`x1`一致，当`x1`为BFLOAT16时支持FLOAT32；V2当`x1`为FLOAT32、BFLOAT16时支持FLOAT32、DOUBLE，当`x1`为FLOAT16时支持FLOAT16、DOUBLE。</td>
      <td>FLOAT32、FLOAT16、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示混合运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x1`的数据类型和数据格式一致；V1要求shape与入参`x1`一致，V2要求out的Tensor个数大于等于`x1`的Tensor个数，shape size大于等于入参`x1`的shape size。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

- 张量列表`x1`、`x2`、`x3`包含的Tensor个数必须相等；V1要求`y`的Tensor个数与`x1`一致，V2要求`y`的Tensor个数大于等于`x1`的Tensor个数，单个Tensor列表中Tensor的数量不超过256个。
- `x1`、`x2`、`x3`、`y`中每个Tensor的维度数不超过8且形状一致；V1中`scalar`的维度数不超过8且元素个数为1。
- V2的`scalar`为DOUBLE时，内部转为FLOAT32（`x1`为FLOAT32、BFLOAT16时）或FLOAT16（`x1`为FLOAT16时）后参与计算。
- 数据格式：支持ND、NCHW、NHWC、HWCN、NDHWC、NCDHW；公开格式放行，私有格式不支持，第一段接口返回161002。
- V2中当out的Tensor的shape size大于`x1`对应Tensor的shape size时，仅写入`x1`对应Tensor元素个数，多出的元素不会被写入计算结果。
- 图模式（GE/IR）通路支持动态 Shape/Rank 标记：`-1` 表示动态维度、`-2` 表示动态 Rank，Host 推导按标记透传；执行前须完成具体化，各 Tensor 的维度必须为具体非负值（Tiling 对含负维标记的输入返回失败）。
- 输出非连续Tensor支持情况：aclnnForeachAddcdivScalar（V1）与aclnnForeachAddcdivScalarV2均支持非连续输出Tensor（内部自动转连续并写回）；图模式（IR）不支持非连续输出Tensor。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_addcdiv_scalar](examples/test_aclnn_foreach_addcdiv_scalar.cpp) | 通过[aclnnForeachAddcdivScalar](docs/aclnnForeachAddcdivScalar.md)接口方式调用ForeachAddcdivScalar算子。 |
| aclnn API  | [test_aclnn_foreach_addcdiv_scalar_v2](examples/test_aclnn_foreach_addcdiv_scalar_v2.cpp) | 通过[aclnnForeachAddcdivScalarV2](docs/aclnnForeachAddcdivScalarV2.md)接口方式调用ForeachAddcdivScalar算子。 |
| GE图模式 | [test_geir_foreach_addcdiv_scalar](examples/test_geir_foreach_addcdiv_scalar.cpp) | 通过[算子IR](op_graph/foreach_addcdiv_scalar_proto.h)构图方式调用ForeachAddcdivScalar算子。         |

- 说明：本仓库仅交付上表中的 aclnn 与图模式通路；E2E Torch/TF 通路不在本仓库交付范围内（如需通过框架调用，可依赖 torch_npu 的 `torch._foreach_addcdiv` 等外部通路）。
