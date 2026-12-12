# BinaryCrossEntropy

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：计算x和y的二元交叉熵。
- 计算公式:

  当reduction为None时：

  $$
  \ell(x, y)= L = \{l_{1},...,l_{n}\}^{T}, \ell_{n} = -  weight_{n}[y_{n}·log(x_{n}) + (1 - y_{n})·log(1-x_{n})]
  $$

  当reduction不为None时：

  $$
  \ell(x, y)
  \begin{cases}
  mean(L), & if\ reduction = mean \\
  sum(L), & if\ reduction = sum \\
  \end{cases}
  $$

## 参数说明

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">参数名</th>
      <th style="white-space: nowrap">输入/输出/属性</th>
      <th style="white-space: nowrap">描述</th>
      <th style="white-space: nowrap">数据类型</th>
      <th style="white-space: nowrap">数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>表示预测的概率值，公式中的输入`x`。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>表示目标张量，公式中的输入`y`。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>表示权重张量，公式中的输入`weight`。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>表示计算输出</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>表示规约方式，公式中的输入`reduction`，输出规约的枚举值。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>

  </tbody></table>

## 约束说明

- **维度范围**：输入张量x、y、weight支持维度范围0-8维（包含标量，即0维张量）。
- **数据类型**：所有输入张量的数据类型必须一致，支持BFLOAT16、FLOAT16、FLOAT32。
- **值域约束**：
  - x: 取值范围[0, 1]（预测概率值）。
  - y: 取值范围[0, 1]（目标标签，通常为0或1）。
  - weight: 权重值必须为正数。
- **输出shape**：
  - 当reduction为"none"时，输出shape与x一致。
  - 当reduction为"mean"或"sum"时，输出为标量（rank-0张量，shape为()）。
- **空张量处理**：
  - reduction="none"时：kernel路径拒绝空张量输入（返回错误码），aclnn路径支持空张量并输出同shape的空张量。
  - reduction="mean"或"sum"时：所有路径支持空张量输入，输出标量。
- **非连续tensor**：支持非连续tensor输入（stride与连续布局不同），但输出不支持别名写（alias-write）和stride-0广播视图。
- **计算细节**：算子内部对log(x)与log(1-x)的**结果**做-100下限钳位（log结果不小于-100），因此x取边界值0或1时输出为有限值而非inf。


## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_binary_cross_entropy.cpp](examples/test_aclnn_binary_cross_entropy.cpp) | 通过[aclnnBinaryCrossEntropy](docs/aclnnBinaryCrossEntropy.md)接口方式调用BinaryCrossEntropy算子。 |
