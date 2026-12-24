# ForeachAddcmulScalar

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 960DT系列产品</term> | √ |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：先对张量列表x2和张量列表x3执行逐元素乘法，再乘以张量scalar，最后将之前计算的结果与张量列表x1执行逐元素相加。
- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}], x3 = [{x3_0}, {x3_1}, ... {x3_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = x1_{i} + {\rm scalar} \times x2_{i} \times x3_{i} (i=0,1,...n-1)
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
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示混合运算中乘法的第二个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x3</td>
      <td>输入</td>
      <td>表示混合运算中乘法的第三个输入张量列表，对应公式中的`x3`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>输入</td>
      <td>表示混合运算中乘法的第一个输入标量，对应公式中的`scalar`。V1为aclTensor，数据类型支持FLOAT32、FLOAT16、INT32；V2为aclScalar，当`x1`为FLOAT32、BFLOAT16时支持FLOAT32、DOUBLE，当`x1`为FLOAT16时支持FLOAT16、DOUBLE，当`x1`为INT32时支持INT32、INT64。</td>
      <td>FLOAT32、FLOAT16、INT32、DOUBLE、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示混合运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x1`的数据类型和数据格式一致；V1 要求 shape 与入参`x1`一致，V2 要求 shape size 大于等于入参`x1`的 shape size。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - V1：当`x1`的数据类型为FLOAT32、FLOAT16、INT32时，`scalar`数据类型与`x1`的数据类型保持一致；当`x1`的数据类型为BFLOAT16时，`scalar`数据类型支持FLOAT32。
  - V2：当`x1`的数据类型为FLOAT32、BFLOAT16时，`scalar`数据类型支持FLOAT32、DOUBLE；当`x1`的数据类型为FLOAT16时，`scalar`数据类型支持FLOAT16、DOUBLE；当`x1`的数据类型为INT32时，`scalar`数据类型支持INT32、INT64。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
  - V1：当`x1`的数据类型为FLOAT32、INT32时，`scalar`数据类型与`x1`的数据类型保持一致；当`x1`的数据类型为BFLOAT16时，`scalar`数据类型支持FLOAT32；当`x1`的数据类型为FLOAT16时，`scalar`数据类型支持FLOAT16。
  - V2：当`x1`的数据类型为FLOAT32、BFLOAT16时，`scalar`数据类型支持FLOAT32、DOUBLE；当`x1`的数据类型为FLOAT16时，`scalar`数据类型支持FLOAT16、FLOAT32、DOUBLE；当`x1`的数据类型为INT32时，`scalar`数据类型支持INT32、INT64。

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

- 图模式（Kernel）输出不支持非连续Tensor；aclnn 接口支持非连续输出。
- aclnn 接口的 x1、x2、x3、out 为运行时张量，维度为 0-8，不支持负维（-1/-2）；图模式声明支持动态 shape/rank。
- 空TensorList（长度为0）按no-op处理：当x1、x2、x3、y均为空TensorList时，第一段接口返回成功、workspaceSize为0，不执行计算。
- 数据格式：支持ND、NCHW、NHWC、HWCN、NDHWC、NCDHW；公开格式放行，私有格式不支持，第一段接口返回161002。
- Kernel（图模式）单成员 Tensor 的维度上限为 8。
- 张量位的 NaN/±Inf/-0.0/subnormal 输入未做特殊处理，遵循 IEEE 754 浮点语义；有限极值输入下中间量溢出或 0×inf 可能产生 ±Inf/NaN；计算按 (x2×x3)×scalar + x1 求值，不保证与其他结合顺序逐位一致。
- 空Tensor成员：aclnnForeachAddcmulScalar（V1）与aclnnForeachAddcmulScalarV2的x1、x2、x3、out均支持成员空Tensor（元素个数为0）。
- 上述长度、dtype、shape等约束，在aclnn接口路径下返回ACLNN_ERR_PARAM_INVALID（161002）；图模式（Kernel）与算子直调由tiling统一校验，失败返回tiling错误（对应ACLNN_ERR_INNER_TILING_ERROR语义）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_addcmul_scalar](examples/test_aclnn_foreach_addcmul_scalar.cpp) | 通过[aclnnForeachAddcmulScalar](docs/aclnnForeachAddcmulScalar.md)接口方式调用ForeachAddcmulScalar算子。 |
| aclnn API  | [test_aclnn_foreach_addcmul_scalar_v2](examples/test_aclnn_foreach_addcmul_scalar_v2.cpp) | 通过[aclnnForeachAddcmulScalarV2](docs/aclnnForeachAddcmulScalarV2.md)接口方式调用ForeachAddcmulScalar算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_addcmul_scalar_proto.h)构图方式调用ForeachAddcmulScalar算子。         |
