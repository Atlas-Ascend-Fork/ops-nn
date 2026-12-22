# ForeachDivScalarList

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

- 算子功能：对张量列表x和标量列表scalars执行逐元素除法。

- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  scalars = [{scalars_0}, {scalars_1}, ... {scalars_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \frac{x_i}{{\rm scalars}_i} (i=0,1,...n-1)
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
      <td>表示进行除法运算的第一个输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、HWCN、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>scalars</td>
      <td>输入</td>
      <td>表示进行除法运算的第二个输入标量列表，对应公式中的`scalars`。元素个数与`x`中Tensor的个数相等。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示进行除法运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x`的数据类型和数据格式一致，shape size（元素个数）大于等于入参`x`的shape size（元素个数）；单成员多出的元素不会被写入计算结果。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、HWCN、NDHWC、NCDHW</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：x和y的数据类型不支持BFLOAT16。

## 约束说明

- 图模式（Kernel）输出不支持非连续Tensor；aclnn 接口支持非连续输出。
- aclnn 接口的 x、out 为运行时张量，维度为 0-8；scalars 元素个数与 x 的 Tensor 个数相等；不支持负维（-1/-2）；图模式声明支持动态 shape/rank。
- x 支持非连续输入；零 stride、非零 storage offset 不属于公开支持范围。
- 单成员元素数/字节数无公开上限，请确保不超过 Device 可分配范围。
- 图模式下，输出`y`的每个Tensor的shape与入参`x`对应位置的Tensor逐成员一致（维度与各维大小均相同）。
- 浮点次正规数按设备默认浮点语义处理（FTZ，按 0 处理）；结果可能与高精度参考的有限值不同。
- 成员Tensor维度数为0-8；成员维度超过8、`y`的shape size小于`x`、输出非连续Tensor等无效输入，在图模式（Kernel）与算子直调路径下由tiling统一校验并拒绝。
- 上述列表长度、dtype、shape、维度等约束在aclnn接口路径下返回ACLNN_ERR_PARAM_INVALID（161002）；图模式（Kernel）与算子直调由tiling统一校验，失败返回tiling错误（对应ACLNN_ERR_INNER_TILING_ERROR语义）；输出非连续Tensor仅在图模式（Kernel）与算子直调路径下由tiling校验拒绝（aclnn接口支持非连续输出）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_div_scalar_list](examples/test_aclnn_foreach_div_scalar_list.cpp) | 通过[aclnnForeachDivScalarList](docs/aclnnForeachDivScalarList.md)接口方式调用ForeachDivScalarList算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_div_scalar_list_proto.h)构图方式调用ForeachDivScalarList算子。         |
