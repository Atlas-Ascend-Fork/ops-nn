# HardSigmoid

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

HardSigmoid对输入张量`self`的每个元素$x$应用以下公式，输出形状与输入相同。

$$
\operatorname{HardSigmoid}(x) = \operatorname{clip}(\alpha x + \beta,\, 0,\, 1)
$$

ACLNN接口固定使用$\alpha = 1/6$、$\beta = 1/2$。GE图模式使用相同的默认值，构图时可设置`alpha`和`beta`。默认系数对应的分段公式如下。

$$
\operatorname{HardSigmoid}(x) =
\begin{cases}
1, & x > 3 \\
0, & x \le -3 \\
\dfrac{x}{6} + \dfrac{1}{2}, & -3 < x \le 3
\end{cases}
$$

输入类型为`INT32`时，输出值向零截断并转换为`INT32`。

## 参数说明

<table style="table-layout: fixed; width: 800px">
  <colgroup>
    <col style="width: 110px">
    <col style="width: 130px">
    <col style="width: 300px">
    <col style="width: 180px">
    <col style="width: 80px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>self</code></td>
      <td>输入</td>
      <td>输入张量，支持空张量，最多8维。</td>
      <td>FLOAT、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td><code>out</code></td>
      <td>输出</td>
      <td>输出张量，支持空张量。数据类型和形状均与<code>self</code>相同。</td>
      <td>FLOAT、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td><code>alpha</code></td>
      <td>属性</td>
      <td>GE可选属性，表示斜率α，默认值为1/6。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td><code>beta</code></td>
      <td>属性</td>
      <td>GE可选属性，表示偏移量β，默认值为1/2。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

<term>Atlas训练系列产品</term>支持的数据类型为`FLOAT`、`FLOAT16`和`INT32`。

## 约束说明

- 输入张量的秩范围为0到8，支持标量。
- GE图模式支持动态形状。维度值`-1`表示该维度的大小未知，形状`{-2}`表示秩未知，实际秩由运行时输入确定。

## 调用说明

| 调用方式 | 示例 | 说明 |
| --- | --- | --- |
| [aclnnHardsigmoid](docs/aclnnHardsigmoid&aclnnInplaceHardsigmoid.md) | [C++示例](examples/test_aclnn_hard_sigmoid.cpp) | 将结果写入输出张量。 |
| [aclnnInplaceHardsigmoid](docs/aclnnHardsigmoid&aclnnInplaceHardsigmoid.md) | [C++示例](examples/test_aclnn_inplace_hard_sigmoid.cpp) | 在输入张量上原地更新。 |
| GE图模式 | [构图示例](examples/arch35/test_geir_hard_sigmoid.cpp) | 构图时可指定`alpha`和`beta`。 |
