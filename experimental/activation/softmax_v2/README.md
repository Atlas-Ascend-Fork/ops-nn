<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SoftmaxV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- **算子功能**：`SoftmaxV2` 沿指定维度对输入张量 `x` 执行 Softmax 归一化，输出张量 `y` 的形状与输入一致。
- **计算公式**：

  $$
  y_i = \frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)}, \quad m = \max_j x_j
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入 | 输入张量，Ascend 950 支持 1D–8D。 | FLOAT、FLOAT16、BFLOAT16（Atlas A2 支持 FLOAT、FLOAT16） | ND |
| `y` | 输出 | 归一化后的输出张量，形状与 `x` 相同。 | 默认与 `x` 相同；Ascend 950 上 FLOAT16 输入配合 `half_to_float=true` 时输出 FLOAT | ND |
| `axes` | 属性（可选，默认 `[-1]`） | Ascend 950 归一化维度列表（单元素），取值范围为 `[-rank, rank - 1]`。 | LIST_INT | — |
| `half_to_float` | 属性（可选，默认 `false`） | Ascend 950 是否将 FLOAT16 输入提升为 FLOAT 输出。 | BOOL | — |
| `dim` | 属性（可选，默认 `3`） | Atlas A2 4 维输入的归一化轴，取值范围 `[0, 3]`。 | INT | — |

## 约束说明

- 每次计算仅支持单个归一化维度；`DOUBLE` 由系统算子库的 AI CPU 路径处理，本目录仅提供 AI Core 实现。
- Ascend 950（`DAV_3510`）上针对 FLOAT/BFLOAT16 且 `half_to_float=false`、非 batch-invariant 场景提供 AR/ARA 寄存器常驻与流式快路径，并由 [check_fast_softmax.py](./tests/st/arch35/check_fast_softmax.py) 覆盖全部新增快路径 key 的实机精度校验。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn接口 | [test_aclnn_softmax_v2.cpp](./examples/test_aclnn_softmax_v2.cpp) | 通过单算子包自动生成的 `aclnnSoftmaxV2` 接口调用 SoftmaxV2（合入/安装后亦可通过系统 [aclnnSoftmax](./docs/aclnnSoftmax.md) 接口调用）。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | SoftmaxV2 | 2026/12/28 | 新增 Ascend 950PR AR/ARA 寄存器常驻与流式快路径优化、图推理与精度测试 |
