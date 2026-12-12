# ApplyGradientDescent

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>         |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：用于在梯度下降训练过程中更新模型参数。

- 计算公式：

  $$
  var = var - alpha \times delta
  $$

  其中，var表示待更新的模型参数，alpha表示学习率，delta表示参数的梯度。

- 精度说明：当输入数据类型为FLOAT16或BFLOAT16时，算子内部先将输入数据转换为FLOAT32完成中间计算，再将结果转换回原数据类型输出；特殊值遵循IEEE 754语义，NaN、Inf随输入按位传播。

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
      <td>var</td>
      <td>输入</td>
      <td>待更新的模型参数，公式中的var。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>学习率，控制参数更新的步长，公式中的alpha。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>delta</td>
      <td>输入</td>
      <td>对应参数var的梯度值，公式中的delta。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的模型参数，公式中的var。输出与输入var为同名端口，更新结果原地写入输入var的内存。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>布尔属性，默认为False。当前版本为兼容TensorFlow接口的占位属性，算子不读取该属性，取值不影响计算结果。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- var、delta输入张量与输出var必须具有相同的形状；alpha为标量输入，shape大小必须为1。
- var、alpha、delta及输出var的数据类型必须保持一致，且仅支持FLOAT、FLOAT16、BFLOAT16。
- 输入张量必须为连续内存布局，不支持非连续tensor。
- 输入为空张量时，GEIR通路直接返回空输出，不进入算子计算。
- 不满足上述约束的输入，会在图编译/tiling阶段校验失败并报错终止。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式调用 | [test_geir_apply_gradient_descent](./examples/test_geir_apply_gradient_descent.cpp)   | 通过[算子IR](./op_graph/apply_gradient_descent_proto.h)构图方式调用ApplyGradientDescent算子。 |
