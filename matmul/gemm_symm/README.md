# GemmSymm

简体中文 | [English](./README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：`GemmSymm`通过`is_inplace`在同一个aclnn接口上提供两种对称矩阵乘模式：
  - `is_inplace=False`（输出对称）：计算`Y = alpha * (A @ B) + beta * C`，结果写入独立输出`y`。调用方保证`A @ B`对称，`beta`非零时`c`也必须对称。
  - `is_inplace=True`（默认，输入对称，对标cublas `symm`）：`side`决定对称矩阵的位置。`side="left"`（默认）时`a`为对称矩阵（仅`fill_mode`指定的三角（含对角）有效，镜像三角可为任意数据），`b`为稠密矩阵，计算`C_out = alpha * (A_sym @ B) + beta * C`；`side="right"`（暂不支持）时`b`为对称矩阵（仅`fill_mode`指定的三角（含对角）有效，镜像三角可为任意数据），`a`为稠密矩阵，计算`C_out = alpha * (A @ B_sym) + beta * C`。结果原地写回`c`，aclnn输出`y`必须传`nullptr`。

- <term>Ascend 950PR&950DT系列产品</term>：支持inplace和非inplace模式。
- <term>Ascend 960DT系列产品</term>：仅支持inplace模式。

- 计算公式：

  - `is_inplace=False`（`a`为`(…, m, k)`，`b`为`(…, k, m)`，2~3维）：

    $$
    Y = \alpha \times (A @ B) + \beta \times C
    $$

    当`transpose_a=true`时，`a`以`(…, k, m)`存储；当`transpose_b=true`时，`b`以`(…, m, k)`存储。转置只改变读入布局，输出始终为`(…, m, m)`。

  - `is_inplace=True`（2~6维，前导轴为batch）：

    - `side="left"`（默认，`a`为对称矩阵，`b`为稠密矩阵）：

      $$
      C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
      $$

    - `side="right"`（暂不支持，`b`为对称矩阵，`a`为稠密矩阵）：

      $$
      C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
      $$

    `side`仅支持`"left"`（`"right"`暂不支持）；`transpose_b=true`时`b`以`(…, n, m)`存储；`fill_mode`为`"up"`/`"low"`，指定对称矩阵（`side="left"`时为`a`，`side="right"`时为`b`）中有效的上/下三角（含对角）。

- 实现原理：
  - 非inplace模式使用CATLASS对称矩阵乘kernel（头文件位于`op_kernel/arch35/catlass`，不依赖外部catlass库），输出完整对称矩阵；对角块只写一次，非对角块使用同一次乘积写出`(m, n)`与`(n, m)`。
  - inplace模式拆分在`matmul/inplace_gemm_symm/`中实现（Blaze `MatmulSymm`装配）：按`(行面板i, N块nc)`调度，A侧按对称三角取块并复用L1数据，AIV对角prologue在workspace生成对称对角块，epilogue完成`alpha * acc + beta * C`的原地更新。
  - 短路路径：非inplace模式下`k == 0`或`alpha == 0`时不执行矩阵乘，输出`beta * C`；inplace模式下`m`、`n`或batch乘积为0时为空张量no-op，`alpha == 0`时输出`beta * C`，`beta == 0`时不读取`c`。非inplace模式下aclnn的`c`仅可在`beta == 0`时为`nullptr`（torch接口`c`必传）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| ---- | ---- | ---- | ---- | ---- |
| a | 输入 | 非inplace：左矩阵A，`(…, m, k)`（`transpose_a=true`时为`(…, k, m)`）；inplace：`side="left"`时为对称矩阵（仅`fill_mode`指定三角有效），`side="right"`时为稠密矩阵（暂不支持）。 | FLOAT16、BFLOAT16、FLOAT32（仅inplace，HF32） | ND |
| b | 输入 | 非inplace：右矩阵B，`(…, k, m)`（`transpose_b=true`时为`(…, m, k)`）；inplace：`side="left"`时为稠密矩阵，`side="right"`时为对称矩阵（仅`fill_mode`指定三角有效，暂不支持）。 | 与a一致 | ND |
| c | 输入/输出 | 残差矩阵C。非inplace：`(…, m, m)`，不原地修改，torch接口必传，aclnn在`beta == 0`时可传`nullptr`；inplace：必传`(…, m, n)`，作为in/out buffer原地更新。 | 与a一致 | ND |
| y | 输出 | 结果矩阵Y。非inplace：独立输出`(…, m, m)`；inplace：必须传`nullptr`，结果写回`c`。 | 与a一致 | ND |
| alpha | 属性 | 矩阵乘结果的缩放系数，默认1.0。 | FLOAT | - |
| beta | 属性 | C的缩放系数，默认1.0。 | FLOAT | - |
| transpose_a | 属性 | 非inplace：是否按转置布局解读a；inplace：忽略。默认false。 | BOOL | - |
| transpose_b | 属性 | 是否按转置布局解读b。默认false。 | BOOL | - |
| is_inplace | 属性 | 是否原地累加：`True`（默认，输入对称，原地写回c）或`False`（输出对称）。 | BOOL | - |
| fill_mode | 属性 | 非inplace模式下仅支持`"full"`；inplace模式下支持`"up"`（默认）或`"low"`，指定对称矩阵（`side="left"`时为`a`，`side="right"`时为`b`）的有效三角。 | STRING | - |
| side | 属性 | 非inplace模式下仅支持`"out"`；inplace模式下`"left"`（默认）表示`a`为对称矩阵（`A_sym @ B`），`"right"`表示`b`为对称矩阵（`A @ B_sym`，暂不支持）。 | STRING | - |
| cube_math_type | 属性 | Cube计算精度模式，取值范围0~4；非inplace模式FLOAT16/BFLOAT16建议取0（取4时乘积以fp32保留至Fixpipe）；inplace模式16位输入忽略该值，FLOAT32仅支持1或3。 | INT | - |

## 约束说明

- 数据类型：非inplace模式支持FLOAT16、BFLOAT16；inplace模式另支持FLOAT32（HF32计算，`cube_math_type`仅支持1或3，累加与输出为FP32）。同一调用中a、b、c、y的数据类型必须一致，格式仅支持ND；torch接口支持非连续Tensor。
- 维度与范围：非inplace模式仅支持2~3维，m取`[1, INT32_MAX]`，k和batch取`[0, INT32_MAX]`；inplace支持2~6维，前导轴为batch且各输入batch轴一致（不支持广播），m、n及batch维乘积取`[0, INT32_MAX]`。
- 模式参数约束：`is_inplace=False`时仅支持`side="out"`、`fill_mode="full"`；`is_inplace=True`时仅支持`side="left"`（`"right"`暂不支持）、`fill_mode="up"`/`"low"`；`side`决定对称矩阵位置（`left`为`a`，`right`为`b`）。inplace模式下`transpose_a`忽略，`transpose_b`生效。Python默认参数为`is_inplace=True`、`side="left"`、`fill_mode="up"`；非inplace模式必须显式传`is_inplace=False`、`side="out"`、`fill_mode="full"`。
- 非inplace模式下调用方必须保证按`transpose_a`、`transpose_b`计算的`A @ B`对称；`beta != 0`时输出的对称性还依赖`c`对称。
- 图模式：暂不支持。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/arch35/test_aclnn_gemm_symm.cpp">test_aclnn_gemm_symm</a><br><a href="./examples/arch35/test_aclnn_gemm_symm_inplace.cpp">test_aclnn_gemm_symm_inplace</a></td>
    <td>两段式接口：<code>aclnnGemmSymmGetWorkspaceSize</code> + <code>aclnnGemmSymm</code>，通过模式参数选择inplace/非inplace模式；接口原型与参数说明详见<a href="./docs/aclnnGemmSymm.md">aclnnGemmSymm</a>。</td>
  </tr>
  <tr>
    <td>torch调用</td>
    <td><a href="./docs/torchapi_gemm_symm.md">torchapi_gemm_symm</a></td>
    <td><code>cann_ops_nn.gemm_symm(a, b, c, *, alpha=1.0, beta=1.0, transpose_a=False, transpose_b=False, is_inplace=True, fill_mode="up", side="left", cube_math_type=0)</code>；inplace模式下原地更新<code>c</code>并返回<code>c</code>，对外仅提供该单一接口。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td>-</td>
    <td>暂不支持（见约束说明）。</td>
  </tr>
</tbody>
</table>

## 目录结构

```text
gemm_symm/
├── CMakeLists.txt
├── op_api/                               # aclnn统一接口（inplace/非inplace）与l0op
├── op_host/                              # OpDef与非inplace模式infer-shape
├── op_kernel/arch35/                     # 非inplace模式CATLASS kernel
├── docs/                                 # aclnn/torchapi文档
├── examples/arch35/                      # aclnn调用示例（inplace/非inplace）
├── torch_extension/                      # torch扩展（gemm_symm）
└── tests/                                # UT/ST
```

inplace模式的独立算子实现（tiling/kernel）位于`matmul/inplace_gemm_symm/`。
