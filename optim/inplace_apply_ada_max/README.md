# InplaceApplyAdaMax

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：执行AdaMax优化器的单步参数更新。AdaMax是Adam优化器的变体，使用无穷范数 $L_{\infty}$ 代替二阶矩估计，对权重`var`、一阶矩`m`、无穷范数`v`进行更新。输出端口名 `var`/`m`/`v` 与输入同名（GE inplace 别名），框架将输出内存别名到输入内存，实现原地更新。

- **计算公式**：

  给定时间步 $t$ 的梯度 $g_t$，衰减系数 $\beta_1, \beta_2$，学习率 $lr$，数值稳定常数 $\epsilon$，以及外部传入的偏差校正因子 $\beta_1^t$：

  $$
  \begin{aligned}
  m_{t} &= \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t \\
  v_{t} &= \max(\beta_2 \cdot v_{t-1},\ |g_t|) \\
  var_{t} &= var_{t-1} - \frac{lr}{1 - \beta_1^t} \cdot \frac{m_t}{v_t + \epsilon}
  \end{aligned}
  $$

  算子原型：9输入 + 3输出 (var/m/v，输出名与输入同名 = GE inplace 别名) + 1属性 (use_locking)。对齐 canndev `REG_OP(ApplyAdaMaxD)`。

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 600px">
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
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>输入</td>
    <td>待更新的权重参数张量，对应公式中的var。1-8维ND格式。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>输入</td>
    <td>一阶矩张量，对应公式中的m。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输入</td>
    <td>无穷范数估计张量（$L_{\infty}$），对应公式中的v。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>偏差校正因子 $\beta_1^t$，由外部传入。shape必须为 [1] 的scalar Tensor。须保证 $1 - \beta_1^t \neq 0$。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的lr。shape必须为 [1] 的scalar Tensor。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1</td>
    <td>输入</td>
    <td>一阶矩衰减系数 $\beta_1$，取值范围 [0, 1)。shape必须为 [1] 的scalar Tensor。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>无穷范数衰减系数 $\beta_2$，取值范围 [0, 1)。shape必须为 [1] 的scalar Tensor。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>数值稳定常数 $\epsilon$，必须大于0。shape必须为 [1] 的scalar Tensor。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>当前梯度 $g_t$，对应公式中的grad。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>语义占位的bool属性，默认false。当前实现不强制互斥锁。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的权重张量，与输入var共享Device内存（inplace别名）。shape/dtype与输入var完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>输出</td>
    <td>更新后的一阶矩张量，与输入m共享Device内存（inplace别名）。shape/dtype与输入m完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输出</td>
    <td>更新后的无穷范数张量，与输入v共享Device内存（inplace别名）。shape/dtype与输入v完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

无

## 数值精度说明

- **与 TensorFlow 的计算序一致**：float32 下，本算子的计算序与 TensorFlow `ResourceApplyAdaMax` 一致：一阶矩 $m$ 采用增量形式 $m_{t-1} + (g_t - m_{t-1}) \cdot (1 - \beta_1)$，其中的乘加为单次舍入；`var` 更新中的乘减同样为单次舍入。$\beta_1^t$ 大于 0.5 时，float32 计算结果与 TensorFlow 逐位一致。$\beta_1^t$ 不大于 0.5 时，学习率调整系数 $lr / (1 - \beta_1^t)$ 的计算方式与 TensorFlow 略有不同（本算子为精确相除后一次舍入，TensorFlow 为 float32 相除），`var` 输出可能出现微小差异（差异来自该系数的取整，在 `var` 的更新量与原值相消时会被放大）。此外，部分 TensorFlow 构建会将次正规数冲洗为零，次正规数输出可能与 TensorFlow 不同。

- **`var` 输出接近 0 时的相对误差**：当 `var` 的更新量与其原值近似相消、使 `var` 输出接近 0 时，舍入误差被放大，相对误差天然偏大。这是该计算公式在 float32 下的固有特性，TensorFlow 同样如此。

- **$\beta_1$ 取值较小时的精度特性**：当 $\beta_1$ 取值较小（如 0 或接近 0）时，增量形式相对高精度计算结果的偏差会大于直接的加权形式 $\beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$（例如 $\beta_1 = 0$ 时加权形式的结果精确等于 $g_t$，而增量形式需要先对 $g_t - m_{t-1}$ 进行舍入）。本算子为保持与 TensorFlow 一致而沿用增量形式，因此在该取值范围内的精度特性与 TensorFlow 相同，属已知特性。

- **float16 输入的计算方式**：float16 输入先提升为 float32 进行计算，计算完成后再转换回 float16 输出。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| 图模式 | [test_geir_inplace_apply_ada_max](examples/arch35/test_geir_inplace_apply_ada_max.cpp) | 通过[算子IR](op_graph/inplace_apply_ada_max_proto.h)构图方式调用InplaceApplyAdaMax算子。 |
