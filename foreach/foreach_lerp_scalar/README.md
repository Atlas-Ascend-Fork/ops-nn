# ForeachLerpScalar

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

- 算子功能：对两个张量列表对应位置元素执行插值计算，其中标量weight是插值系数。
- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = x1_i + {\rm weight} × (x2_i - x1_i) (i=0,1,...n-1)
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
      <td>表示进行线性插值计算的第一个输入张量列表，对应公式中的`x1`。数据类型、数据格式和shape与入参`x2`一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、HWCN、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示进行线性插值计算的第二个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、HWCN、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>表示进行线性插值计算的插值系数，对应公式中的`weight`。</td>
      <td>FLOAT32、DOUBLE</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示进行线性插值计算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x1`的数据类型和数据格式一致，shape与入参`x1`一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、HWCN、NDHWC、NCDHW</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：`x1`的shape与入参`x2`、出参`y`的一致。
- <term>Ascend 950PR&950DT系列产品</term>：`x1`的shape与入参`x2`、出参`y`的shape一致。支持包含的最大Tensor个数为256。

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：x1、x2和y的数据类型不支持BFLOAT16。

## 约束说明

- 非连续Tensor输出由框架自动转换为连续Tensor后执行。
- aclnn 接口的 x1、x2、out 为运行时张量，维度为 0-8，不支持负维（-1/-2）；图模式声明支持动态 shape/rank。
- 空TensorList（长度为0）：aclnn接口按no-op返回成功；图模式（Kernel）与算子直调按无效输入处理（totalTensorCount≤0由tiling校验拒绝，返回tiling错误，对应ACLNN_ERR_INNER_TILING_ERROR语义）。
- 数据格式支持ND、NCHW、NHWC、HWCN、NDHWC、NCDHW；私有格式不支持。
- weight 为插值系数，数据类型支持 FLOAT32、DOUBLE（DOUBLE 转 FLOAT32 计算）；图模式/IR 仅 FLOAT32；无额外取值范围限制。
- lerp 按 fp32 中间精度求值；张量位的 NaN/±Inf/-0.0/subnormal 输入未做特殊处理，遵循 IEEE 754 浮点语义；有限极值输入下中间量溢出或 0×inf 也可能产生 ±Inf/NaN，输出取决于 x1、x2 与 weight 的组合（如 x1=+Inf、x2 有限、weight=1 时结果为 NaN）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_lerp_scalar](examples/test_aclnn_foreach_lerp_scalar.cpp) | 通过[aclnnForeachLerpScalar](docs/aclnnForeachLerpScalar.md)接口方式调用ForeachLerpScalar算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_lerp_scalar_proto.h)构图方式调用ForeachLerpScalar算子。         |
