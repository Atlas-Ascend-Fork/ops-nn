# ForeachAddList

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 960PR系列产品</term>   |     √    |
|  <term>Ascend 350系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：两个Tensor列表中的元素逐个相加，并可以通过alpha参数调整相加系数。

- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = x1_i + x2_i * alpha (i=0,1,...n-1)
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
      <td>表示加法运算的第一个输入张量列表，对应公式中的`x1`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示加法运算的第二个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>表示`x2`的系数`alpha`，元素个数为1。当`x1`为FLOAT32、FLOAT16、INT32时，`alpha`与`x1`的数据类型一致。当`x1`为BFLOAT16时，`alpha`为FLOAT32。当`x1`为INT16、INT8、UINT8时，`alpha`为INT32。</td>
      <td>FLOAT32、FLOAT16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示加法运算的输出张量列表，对应公式中的`y`。数据类型、数据格式和各Tensor的shape与入参`x1`一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 350系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>、<term>Ascend 960PR系列产品</term>的`x1`、`x2`和`y`支持INT64。当`x1`为INT64时，`alpha`支持INT32和INT64。计算前将INT32的`alpha`符号扩展为INT64。
- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16、INT16、INT8、UINT8。

## 约束说明

- 图模式下输出需为连续Tensor。
- 入参`x1`、`x2`和出参`out`支持包含的最大Tensor个数均为256。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_add_list](examples/test_aclnn_foreach_add_list.cpp) | 通过[aclnnForeachAddList](docs/aclnnForeachAddList.md)接口方式调用ForeachAddList算子。 |
| aclnn接口  | [test_aclnn_foreach_add_list_v2](examples/test_aclnn_foreach_add_list_v2.cpp) | 通过[aclnnForeachAddListV2](docs/aclnnForeachAddListV2.md)接口方式调用ForeachAddList算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/foreach_add_list_proto.h)构图方式调用ForeachAddList算子。         |
