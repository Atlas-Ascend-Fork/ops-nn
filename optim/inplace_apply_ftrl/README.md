# InplaceApplyFtrl

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term>| × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

InplaceApplyFtrl实现FTRL-Proximal（Follow The Regularized Leader）优化器的单步参数更新，用于稀疏特征场景下的在线学习与大规模推荐模型训练。算子读取当前权重 `var`、梯度平方累积器 `accum`、线性累加器 `linear` 与当前步梯度 `grad`，按FTRL公式就地更新 `var`、`accum`、`linear` 三个状态量；`lr`、`l1`、`l2`、`lr_power` 为标量超参。内部计算固定使用fp32，输入与输出可为bfloat16、float16或float32。

标准V1更新公式为：

$$
\begin{aligned}
accum_{new} &= accum + grad \cdot grad \\
\sigma &= accum_{new}^{-lr\_power} - accum^{-lr\_power} \\
linear_{new} &= linear + grad - \frac{\sigma}{lr} \cdot var \\
y &= \frac{accum_{new}^{-lr\_power}}{lr} + 2 \cdot l2 \\
x &= l1 \cdot sign(linear_{new}) - linear_{new} \\
var &= \begin{cases} x / y, & |linear_{new}| > l1 \\ 0, & |linear_{new}| \le l1 \end{cases} \\
accum &= accum_{new},\quad linear = linear_{new}
\end{aligned}
$$

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
<td>var</td>
<td>输入</td>
<td>模型权重变量w，就地更新的状态量，shape与accum、linear、grad完全一致。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>accum</td>
<td>输入</td>
<td>梯度平方累积器n（n ≥ 0），就地更新的状态量。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>linear</td>
<td>输入</td>
<td>线性累加器z，就地更新的状态量。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>输入</td>
<td>当前步梯度g，与var同shape同dtype。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>输入</td>
<td>学习率 η（η > 0），rank-0标量，运行时广播到var的shape。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>l1</td>
<td>输入</td>
<td>L1正则化强度 λ₁（λ₁ ≥ 0），rank-0标量。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>l2</td>
<td>输入</td>
<td>L2正则化强度 λ₂（λ₂ ≥ 0），rank-0标量。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>lr_power</td>
<td>输入</td>
<td>学习率衰减幂次p（p ≤ 0，通常取 -0.5），rank-0标量。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>var</td>
<td>输出</td>
<td>更新后的权重w'，与输入var同shape同dtype，就地写回var。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>accum</td>
<td>输出</td>
<td>更新后的梯度平方累加器n'，与输入accum同shape同dtype，就地写回accum。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>linear</td>
<td>输出</td>
<td>更新后的线性累加器z'，与输入linear同shape同dtype，就地写回linear。</td>
<td>bfloat16、float16、float32</td>
<td>ND</td>
</tr>
<tr>
<td>use_locking</td>
<td>可选属性</td>
<td>是否对更新加锁，默认false，当前仅支持false。</td>
<td>Bool</td>
<td>-</td>
</tr>
</tbody>
</table>

## 约束说明

- `var`、`accum`、`linear`、`grad` 四个张量的shape必须完全相同，不支持张量间广播。
- `lr`、`l1`、`l2`、`lr_power` 必须为rank-0标量（0-d Tensor；GE会将0-d Tensor规范化为存储shape {1}，因此显式shape为 {1} 的单元素Tensor同样被接受），数据类型与 `var` 一致。
- 八个输入端口必须使用相同的数据类型，不支持混合dtype，仅支持bfloat16、float16、float32三种组合。
- 张量秩rank ∈ [0, 8]。
- 数据格式仅支持ND（Tiling阶段对全部输入与输出做格式校验，非ND将拒绝执行）。
- `lr > 0`、`l1 ≥ 0`、`l2 ≥ 0`、`lr_power ≤ 0`。标量超参以Tensor输入、数据位于device侧，host侧无法读取其数值，该值域约束由调用方保证，违反时计算结果未定义。
- 内部计算固定使用fp32，bfloat16与float16输入会先提升为fp32计算再回写原dtype。
- `use_locking` 当前仅支持默认值false，传入true时Tiling阶段报错。
- `var`、`accum`、`linear`、`grad` 四个输入与 `var`、`accum`、`linear` 三个输出在算子定义层声明了AutoContiguous：非连续Tensor（如经切片、转置得到）会被框架自动转换为连续布局后再参与计算，调用方无需手动连续化。
- 支持空Tensor（numel=0）：Tiling阶段设置BlockDim=1直接返回，kernel跳过计算。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_inplace_apply_ftrl_dynamic.cpp](./examples/test_geir_inplace_apply_ftrl_dynamic.cpp) | 通过GE图模式调用，算子IR定义见 [算子IR](op_graph/inplace_apply_ftrl_proto.h)。 |
