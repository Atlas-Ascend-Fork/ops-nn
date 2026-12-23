# gemm_symm

## 产品支持情况

<!-- npu="960" id11 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id5 -->

## 功能说明

- 接口功能：

  对称矩阵乘接口，通过`is_inplace`选择两种对称矩阵乘模式（其中inplace模式对标cublas `symm`）：

  - `is_inplace=False`（输出对称）：计算`Y = α × (A @ B) + β × C`，结果写入独立输出`Y`（新张量），不修改`c`。调用方保证`A @ B`与`C`对称。
  - `is_inplace=True`（默认，输入对称）：`side`决定对称矩阵的位置。`side="left"`（默认）时`a`为对称矩阵（仅`fill_mode`指定的三角（含对角）有效，镜像三角可为任意数据），`b`为稠密矩阵，计算`C_out = α × (A_sym @ B) + β × C`；`side="right"`（暂不支持）时`b`为对称矩阵（仅`fill_mode`指定的三角（含对角）有效，镜像三角可为任意数据），`a`为稠密矩阵，计算`C_out = α × (A @ B_sym) + β × C`。结果原地写回`c`，并返回`c`本身（同一Tensor对象）。

<!-- npu="950" id12 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持inplace和非inplace模式。
<!-- end id12 -->
<!-- npu="960" id14 -->
- <term>Ascend 960DT系列产品</term>：仅支持inplace模式。
<!-- end id14 -->

- 计算公式：

  `is_inplace=False`（`a`为`(…, m, k)`，`b`为`(…, k, m)`，2~3维）：

  $$
  Y = \alpha \times (A @ B) + \beta \times C
  $$

  `is_inplace=True`（2~6维）：

  - `side="left"`（默认，`a`为对称矩阵，`b`为稠密矩阵）：

    $$
    C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
    $$

  - `side="right"`（暂不支持，`b`为对称矩阵，`a`为稠密矩阵）：

    $$
    C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
    $$

  `side`仅支持`"left"`（`"right"`暂不支持）。

## 函数原型

```python
cann_ops_nn.gemm_symm(a, b, c, *, alpha=1.0, beta=1.0,
                     transpose_a=False, transpose_b=False,
                     is_inplace=True, fill_mode="up", side="left",
                     cube_math_type=0) -> Tensor
```

> 说明：`is_inplace=True`时`c`是原地更新的输入/输出buffer，会修改`c`并返回`c`本身。对外只提供一个接口`cann_ops_nn.gemm_symm`（底层对应`torch.ops.cann_ops_nn.gemm_symm`）；内部根据`is_inplace`路由到对应aclnn实现（`is_inplace=True`路由到`InplaceGemmSymm`，`is_inplace=False`路由到非inplace实现）。

## 参数说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>a</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>公式中的左矩阵A。<br>非inplace：<code>transpose_a=False</code>时为<code>(…, m, k)</code>，<code>transpose_a=True</code>时为转置存储的<code>(…, k, m)</code>；<br>inplace：<code>side="left"</code>时为对称矩阵（仅<code>fill_mode</code>指定的三角（含对角）有效，镜像三角可为任意数据），<code>side="right"</code>时为稠密矩阵（暂不支持）；<code>transpose_a</code>无效果（忽略）。支持非连续Tensor。</td>
        <td>float16、bfloat16；inplace另支持float32（HF32）</td>
        <td>非inplace：2~3维；inplace：2~6维，前导轴为batch</td>
    </tr>
    <tr>
        <td>b</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>公式中的右矩阵B。<br>非inplace：<code>transpose_b=False</code>时为<code>(…, k, m)</code>，<code>transpose_b=True</code>时为转置存储的<code>(…, m, k)</code>；<br>inplace：<code>side="left"</code>时为稠密矩阵，<code>side="right"</code>时为对称矩阵（仅<code>fill_mode</code>指定的三角（含对角）有效，镜像三角可为任意数据，暂不支持）；<code>transpose_b=True</code>时以转置布局存储。数据类型与a一致。支持非连续Tensor。</td>
        <td>float16、bfloat16；inplace另支持float32（HF32）</td>
        <td>与a的维度数一致，batch轴与a一致</td>
    </tr>
    <tr>
        <td>c</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>公式中的残差矩阵C。<br>非inplace：<code>(…, m, m)</code>，不原地修改c；<code>beta</code>为0时不读取C，但仍需传入；<br>inplace：<code>(…, m, n)</code>，为原地更新的in/out buffer，结果写回该Tensor并返回同一Tensor对象；batch轴与a一致（不支持广播）。支持非连续Tensor。</td>
        <td>float16、bfloat16；inplace另支持float32（HF32）</td>
        <td>非inplace：<code>(…, m, m)</code>；inplace：<code>(…, m, n)</code></td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>Scalar</td>
        <td>可选</td>
        <td>矩阵乘结果的缩放系数，对应公式中的α。默认值1.0。</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Scalar</td>
        <td>可选</td>
        <td>C的缩放系数，对应公式中的β。默认值1.0。</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_a</td>
        <td>bool</td>
        <td>可选</td>
        <td>是否按转置布局解读a。非inplace：为True时a以<code>(…, k, m)</code>存储；inplace：忽略。默认值False。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>transpose_b</td>
        <td>bool</td>
        <td>可选</td>
        <td>是否按转置布局解读b。非inplace：为True时b以<code>(…, m, k)</code>存储；inplace：为True时b以<code>(…, n, m)</code>存储，按<code>(…, m, n)</code>解读。默认值False。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>is_inplace</td>
        <td>bool</td>
        <td>可选</td>
        <td>是否原地累加：<code>True</code>（默认，输入对称，原地写回c）或<code>False</code>（输出对称）。默认值<code>True</code>。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>fill_mode</td>
        <td>str</td>
        <td>可选</td>
        <td>非inplace：仅支持<code>"full"</code>；<br>inplace：<code>"up"</code>（上三角，含对角）或<code>"low"</code>（下三角，含对角），指定a中有效的三角。默认值<code>"up"</code>。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>side</td>
        <td>str</td>
        <td>可选</td>
        <td>非inplace：仅支持<code>"out"</code>；<br>inplace：<code>"left"</code>（默认）表示<code>a</code>为对称矩阵（<code>A_sym @ B</code>），<code>"right"</code>表示<code>b</code>为对称矩阵（<code>A @ B_sym</code>，暂不支持）。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>cube_math_type</td>
        <td>int</td>
        <td>可选</td>
        <td>Cube计算精度模式，取值范围<code>0~4</code>，默认值<code>0</code>。非inplace下FLOAT16/BFLOAT16输入保持输出dtype（<code>0</code>），<code>4</code>表示乘积在Fixpipe阶段保持fp32精度，其余值按输出dtype转换；inplace下FLOAT16/BFLOAT16忽略该值（保持输入dtype）；FLOAT32仅支持<code>1</code>或<code>3</code>（HF32计算，fp32累加/输出），其余值报参数错误。</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>输出名</th>
    <th>输出类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y / c</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>非inplace：新张量Y（不修改c）；<br>inplace：输入的c本身（同一Tensor对象），已原地更新为C_out。</td>
        <td>与a相同</td>
        <td>非inplace：<code>(…, m, m)</code>；inplace：<code>(…, m, n)</code></td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持推理场景下使用。
- a、b、c（及输出）数据类型必须一致，支持FLOAT16、BFLOAT16；`is_inplace=True`另支持FLOAT32（HF32计算，`cube_math_type`仅支持`1`/`3`）；数据格式仅支持ND；支持非连续Tensor。
- 模式参数约束：`is_inplace=False`时仅支持`side="out"`、`fill_mode="full"`；`is_inplace=True`时仅支持`side="left"`、`fill_mode="up"`/`"low"`；`side`决定对称矩阵位置（`left`为`a`，`right`为`b`）。Python默认参数为`is_inplace=True`、`side="left"`、`fill_mode="up"`；非inplace模式必须显式传`is_inplace=False`、`side="out"`、`fill_mode="full"`。`side="right"`暂不支持。
- `is_inplace=False`：维度仅支持2或3；m的取值范围为`[1, INT32_MAX]`，k和batch的取值范围为`[0, INT32_MAX]`。k为0或α为0时不做矩阵乘，输出`β × C`（β为0时输出全0）。`y`为独立输出，不原地更新c；调用方需保证`A @ B`对称，β不为0时输出的对称性还依赖C对称。
- `is_inplace=True`：维度支持2~6，前导轴为batch；`side="left"`时`a`为对称矩阵、`b`为稠密矩阵，`side="right"`时`b`为对称矩阵、`a`为稠密矩阵（暂不支持）；`transpose_a`忽略，`transpose_b`生效（b以`(…, n, m)`存储）。`c`必选且原地更新；m、n或batch为0时为空张量no-op；α为0时输出`β × C`；β为0时不读取C（C中的NaN/Inf不会传播）。
- inplace模式：m、n及batch维乘积取值范围为`[0, INT32_MAX]`。
- c必须与a的batch轴一致（原地更新/残差更新均不支持广播）。

## 确定性计算

默认支持确定性计算（每个输出block由单条Mmad链按固定顺序累加，无原子操作与切K归约）。

## 调用示例

- 非inplace模式（单算子eager）

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, k = 128, 64
  a = torch.randn(m, k, dtype=torch.float16).npu()
  b = torch.randn(k, m, dtype=torch.float16).npu()
  c = torch.randn(m, m, dtype=torch.float16).npu()

  # 非inplace模式：Y = alpha * (A @ B) + beta * C，输出为新张量（必须显式传side="out", fill_mode="full"）。
  y = cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, is_inplace=False, fill_mode="full", side="out")
  print("result: ", y)
  ```

- inplace模式（单算子eager，原地写回c）

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, n = 128, 64
  a = torch.randn(m, m, dtype=torch.float16).npu()
  a = 0.5 * (a + a.t())  # 对称化输入；仅fill_mode指定的三角有效
  b = torch.randn(m, n, dtype=torch.float16).npu()
  c = torch.randn(m, n, dtype=torch.float16).npu()

  # C_out = alpha * (sym(A) @ B) + beta * C，结果原地写回c，返回值即c本身
  c = cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, is_inplace=True, fill_mode="up", side="left")
  print("result: ", c)
  ```

- inplace模式（transpose_b，b以`(n, m)`存储）

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  m, n = 128, 64
  a = torch.randn(m, m, dtype=torch.float16).npu()
  a = 0.5 * (a + a.t())
  b_t = torch.randn(n, m, dtype=torch.float16).npu()  # transpose_b=True：存 (n, m)
  c = torch.randn(m, n, dtype=torch.float16).npu()

  c = cann_ops_nn.gemm_symm(a, b_t, c, is_inplace=True, fill_mode="up", transpose_b=True)
  print("result: ", c)
  ```
