# ForeachDivScalar

## 产品支持情况

| 产品　　　　　　　　　　　　　　　　　　　　　　　　　　 | 是否支持 |
| :---------------------------------------------------------| :--------:|
| <term>Ascend 960DT系列产品</term>　　　　　　　　　 | √　　　　|
| <term>Ascend 950PR&950DT系列产品</term>　　　　　　　　　 | √　　　　|
| <term>Atlas A3系列产品</term> | √　　　　|
| <term>Atlas A2系列产品</term> | √　　　　|
| <term>Atlas 200I/500 A2推理产品</term>　　　　　　　　　| ×　　　　|
| <term>Atlas推理系列产品</term>　　　　　　　　　　　　　| ×　　　　|
| <term>Atlas训练系列产品</term>　　　　　　　　　　　　　| ×　　　　|
| <term>KirinX90处理器系列产品</term>　　　　　　　　　　| √　　　　|
| <term>Kirin9030处理器系列产品</term>　　　　　　　　　 | √　　　　|

## 功能说明

- 算子功能：计算张量列表x除以标量scalar。

- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \frac{x_i}{{\rm scalar}} (i=0,1,...n-1)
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
      <td>表示除法运算的第一个输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>输入</td>
      <td>表示除法运算的第二个输入标量，对应公式中的`scalar`。V1为aclTensor；V2为aclScalar。数据类型与入参`x`具有一定对应关系：当`x`为FLOAT32、BFLOAT16时支持FLOAT32、DOUBLE，当`x`为FLOAT16时支持FLOAT16、DOUBLE。</td>
      <td>FLOAT32、FLOAT16、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示张量x除以标量scalar的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x`的数据类型和数据格式一致，shape与入参`x`的shape一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>KirinX90处理器系列产品</term>、<term>Kirin9030处理器系列产品</term>：x和y的数据类型不支持BFLOAT16。

## 约束说明

- aclnn接口输出支持非连续Tensor。
- `x`和`y`的TensorList长度必须相等；当二者均为空TensorList（长度为0）时按no-op处理：第一段接口返回成功，workspaceSize为0，不执行计算。
- 数据格式：支持ND、NCHW、NHWC、HWCN、NDHWC、NCDHW；公开格式放行，私有格式不支持，第一段接口返回161002。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_div_scalar](examples/test_aclnn_foreach_div_scalar.cpp) | 通过[aclnnForeachDivScalar](docs/aclnnForeachDivScalar.md)接口方式调用ForeachDivScalar算子。 |
| aclnn接口  | [test_aclnn_foreach_div_scalar_v2](examples/test_aclnn_foreach_div_scalar_v2.cpp) | 通过[aclnnForeachDivScalarV2](docs/aclnnForeachDivScalarV2.md)接口方式调用ForeachDivScalar算子。 |
| 图模式 | [test_geir_foreach_div_scalar](examples/test_geir_foreach_div_scalar.cpp) | 通过[算子IR](op_graph/foreach_div_scalar_proto.h)构图方式调用ForeachDivScalar算子。         |
