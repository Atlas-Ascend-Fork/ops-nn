<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# BatchMatMulV3

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- **算子功能**：`BatchMatMulV3` 对输入张量的最后两个维度执行批量矩阵乘法，并支持叠加可选偏置；输入支持 2 至 8 维（最多 6 个批次轴）。
- **计算公式**：

  $$
  y[b, m, n] = \sum_{k=0}^{K-1} \text{op}(x_1)[b, m, k] \cdot \text{op}(x_2)[b, k, n] + \text{bias}[b, n]
  $$

- **Ascend 950 优化**：当左矩阵批次间距大于单个矩阵元素数时，`aclnnBatchMatMul` 检查数据类型、布局、步长与存储边界，符合条件的 FLOAT32 输入直接透传批次间距与偏移量，避免额外连续化拷贝；具体限制与调度规则见 [FastArch35](./docs/FastArch35.md)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x1` | 输入 | 左矩阵张量，2 至 8 维。 | FLOAT16、BFLOAT16、FLOAT32 | ND |
| `x2` | 输入 | 右矩阵张量，2 至 8 维。 | FLOAT16、BFLOAT16、FLOAT32 | ND（FLOAT16/BFLOAT16 亦支持 FRACTAL_NZ） |
| `bias` | 输入（可选） | 偏置张量，形状为 `[N]`、`[1, N]` 或 `[..., 1, N]`；带批次轴时需与输出对应维度一致。 | FLOAT16、BFLOAT16、FLOAT32 | ND |
| `y` | 输出 | 矩阵乘法输出张量。 | FLOAT16、BFLOAT16、FLOAT32 | ND |
| `adj_x1` | 属性（可选，默认 `false`） | 是否对左矩阵最后两维转置。 | BOOL | — |
| `adj_x2` | 属性（可选，默认 `false`） | 是否对右矩阵最后两维转置。 | BOOL | — |
| `enable_hf32` | 属性（可选，默认 `false`） | FLOAT32 计算是否允许使用 HF32。 | BOOL | — |

## 约束说明

- 仅在 Ascend 950（`DAV_3510`）上启用小矩阵批量乘及非连续左矩阵批次间距透传快路径；不满足快路径条件时自动回退至常规路径。
- 非连续左矩阵透传快路径要求输入输出均为 FLOAT32、`M`/`K`/`N` 为 16 的倍数且在 `[16, 128]` 范围内、右矩阵连续且左矩阵批次间距满足存储边界校验。

## 编译与验证

在仓库根目录执行以下命令：

```bash
bash build.sh --pkg --experimental --soc=ascend950 --ops=batch_mat_mul_v3 --vendor_name=exp_batch_mat_mul_v3 --noaicpu
bash build.sh -u --ophost --experimental --soc=ascend950 --ops=batch_mat_mul_v3
```

部署同一版本的算子包和 API 库后，在 Ascend 950 环境执行：

```bash
python3 experimental/matmul/batch_mat_mul_v3/tests/st/arch35/test_fast_batch_matmul.py
```

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn接口 | [test_aclnn_batchmatmul.cpp](./examples/test_aclnn_batchmatmul.cpp) | 通过 [aclnnBatchMatMul](./docs/aclnnBatchMatMul.md)、[aclnnAddbmm](./docs/aclnnAddbmm&aclnnInplaceAddbmm.md)、[aclnnBaddbmm](./docs/aclnnBaddbmm&aclnnInplaceBaddbmm.md)、[aclnnEinsum](./docs/aclnnEinsum.md) 接口调用批量矩阵乘算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | BatchMatMulV3 | 2026/12/28 | 新增 Ascend 950PR 小矩阵批量乘 Cube 内核、Strided-A 批次间距透传优化及测试 |
