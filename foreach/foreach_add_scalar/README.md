# ForeachAddScalar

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

- 算子功能：将指定的张量值加到张量列表中的每个张量中。

- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = {x}_{i}+{scalar} (i=0,1,...n-1)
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
      <td>表示加法运算的输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>输入</td>
      <td>表示加法运算的输入张量，对应公式中的`scalar`。元素个数为1。</td>
      <td>FLOAT32、FLOAT16、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示加法运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x`的数据类型和数据格式一致，shape与入参`x`一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - 当`x`的数据类型为FLOAT32、FLOAT16、INT32时，`scalar`数据类型与`x`的数据类型保持一致。
  - 当`x`的数据类型为BFLOAT16时，`scalar`数据类型支持FLOAT32。
  - 当`x`的数据类型为INT16、INT8、UINT8时，数据类型支持INT32。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
  - 不支持INT16、INT8、UINT8。
  - 当`x`的数据类型为FLOAT32、INT32时，`scalar`数据类型与`x`的数据类型保持一致。
  - 当`x`的数据类型为BFLOAT16时，`scalar`数据类型支持FLOAT32。
  - 当`x`的数据类型为FLOAT16时，`scalar`数据类型支持FLOAT16；若需使用FLOAT32标量，请使用aclnnForeachAddScalarV2。

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16、INT16、INT8、UINT8。

## 约束说明

- 图模式（Kernel）输出不支持非连续Tensor；aclnn 接口支持非连续输出。
- aclnn 接口的 x、out 为运行时张量，维度为 0-8，不支持负维（-1/-2）；图模式声明支持动态 shape/rank。
- 浮点 subnormal（次正规数）及 FP16 溢出输入未做特殊处理，遵循设备默认浮点语义；FP16 溢出可能产生 ±Inf 或饱和到 ±65504。
- scalar为单元素张量：元素个数为1，维度数不超过8。
- 上述长度、dtype、shape、维度等约束在aclnn接口路径下返回ACLNN_ERR_PARAM_INVALID（161002）；图模式（Kernel）与算子直调由tiling统一校验，失败返回tiling错误（对应ACLNN_ERR_INNER_TILING_ERROR语义）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_add_scalar](examples/test_aclnn_foreach_add_scalar.cpp) | 通过[aclnnForeachAddScalar](docs/aclnnForeachAddScalar.md)接口方式调用ForeachAddScalar算子。 |
| aclnn接口  | [test_aclnn_foreach_add_scalar_v2](examples/test_aclnn_foreach_add_scalar_v2.cpp) | 通过[aclnnForeachAddScalarV2](docs/aclnnForeachAddScalarV2.md)接口方式调用ForeachAddScalar算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/foreach_add_scalar_proto.h)构图方式调用ForeachAddScalar算子。         |
