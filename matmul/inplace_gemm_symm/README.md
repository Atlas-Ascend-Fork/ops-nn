# InplaceGemmSymm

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

- 算子功能：inplace矩阵乘算子，计算`C_out = alpha * (A_sym @ B) + beta * C`。`side`决定对称矩阵位置：`side="left"`（默认）时`a`为对称矩阵（仅`fill_mode`指定的三角（含对角）有效，镜像三角可为任意数据），`b`为稠密矩阵；`side="right"`（暂不支持）时`b`为对称矩阵，`a`为稠密矩阵。`c`同时作为输入与输出（in/out buffer），结果原地写回`c`。
- 计算公式：

  $$
  C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
  $$

  `side`仅支持`"left"`（A<sub>sym</sub>在左，`"right"`暂不支持）；`fill_mode`为`"up"`（默认）/`"low"`，指定对称矩阵（`side="left"`时为`a`，`side="right"`时为`b`）的有效三角。`transpose_b=true`时`b`以`(..., n, m)`存储并按`(..., m, n)`解读。

- 实现原理：基于Blaze `MatmulSymm`装配（MIX：DAV_3510为1 AIC : 2 AIV，DAV_9201/9202为1 AIC : 1 AIV）。按`(行面板i, N块nc)`调度，A侧仅读取存储三角并复用L1数据（NZ/ZN对偶视图），AIV对角prologue在workspace生成对称对角块，epilogue完成`alpha * acc + beta * C`的原地更新。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| ---- | ---- | ---- | ---- | ---- |
| a | 输入 | `side="left"`时为对称矩阵（仅`fill_mode`指定三角有效），`side="right"`时为稠密矩阵（暂不支持）。 | FLOAT16、BFLOAT16、FLOAT32（HF32） | ND |
| b | 输入 | `side="left"`时为稠密矩阵，`side="right"`时为对称矩阵（仅`fill_mode`指定三角有效，暂不支持）；`transpose_b=true`时以转置布局存储。 | 与a一致 | ND |
| c | 输入/输出 | 稠密矩阵`(..., m, n)`，作为in/out buffer原地更新。 | 与a一致 | ND |
| y | 输出 | 与`c`同地址的结果输出。 | 与a一致 | ND |
| alpha | 属性 | A<sub>sym</sub> @ B的缩放系数，默认1.0。 | FLOAT | - |
| beta | 属性 | C的缩放系数，默认1.0。 | FLOAT | - |
| transpose_a | 属性 | 忽略。默认false。 | BOOL | - |
| transpose_b | 属性 | 为true时b以`(..., n, m)`转置存储并按`(..., m, n)`解读。默认false。 | BOOL | - |
| symm_type | 属性 | 内部GE属性，固定为`"inplace"`，用于对齐OpDef/L0/Host/Kernel ST的属性顺序，不对外提供。 | STRING | - |
| op_impl_mode | 属性 | Cube计算模式；FLOAT32输入按HF32计算，16位输入保持dtype。 | INT | - |
| side | 属性 | `"left"`（默认）表示`a`为对称矩阵（`A_sym @ B`），`"right"`表示`b`为对称矩阵（`A @ B_sym`，暂不支持）。 | STRING | - |
| fill_mode | 属性 | 对称矩阵的有效三角：`"up"`（默认）或`"low"`（`side="left"`时为`a`，`side="right"`时为`b`）。 | STRING | - |

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>：支持（DAV_3510，MIX 1:2）。
- <term>Ascend 960DT系列产品</term>：支持（DAV_9201/9202，MIX 1:1）。
- a、b、c、y数据类型必须一致，支持FLOAT16、BFLOAT16、FLOAT32；FLOAT32使用HF32 cube模式（fp32累加与输出）。格式仅支持ND（非FRACTAL_NZ）。
- 维度支持2~6维，前导轴为batch；m、n、batch乘积取值范围为`[0, INT32_MAX]`，各输入batch轴必须一致（不支持广播）。
- `side`仅支持`"left"`（`"right"`暂不支持）；`fill_mode`仅支持`"up"`/`"low"`；`transpose_a`忽略，`transpose_b`生效。
- 短路路径：m、n或batch乘积为0时为空张量no-op；alpha == 0时输出`beta * C`（beta == 0时输出全0，不读取c）；beta == 0时不读取c，c中的NaN/Inf不会传播。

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
    <td>-</td>
    <td>无独立公共aclnn接口，由<a href="../gemm_symm/docs/aclnnGemmSymm.md">aclnnGemmSymm</a>在inplace模式下自动路由调用。</td>
  </tr>
  <tr>
    <td>torch调用</td>
    <td>-</td>
    <td>由<a href="../gemm_symm/docs/torchapi_gemm_symm.md">gemm_symm</a>在<code>is_inplace=True</code>下自动路由调用（<code>gemm_symm_inplace</code>）。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td>-</td>
    <td>暂不支持。</td>
  </tr>
</tbody>
</table>

## 目录结构

```text
inplace_gemm_symm/
├── CMakeLists.txt
├── op_api/                              # l0op接口
├── op_host/
│   ├── inplace_gemm_symm_def.cpp        # OpDef注册
│   └── op_tiling/                       # 独立tiling与arch35策略
├── op_kernel/arch35/                    # Blaze kernel（MIX：3510 1:2 / 9201 1:1）
└── tests/                               # ST
```
