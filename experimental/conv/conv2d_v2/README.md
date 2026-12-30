<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Conv2dV2（DepthwiseConv1d）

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

- **算子功能**：`aclnnConvolution` 在 Ascend 950 上为符合条件的一维逐通道卷积调用 `DepthwiseConv1d` 快速路径；输入逻辑形状为 `[1, C, L]`，卷积核为 `[C, 1, K]`，可选偏置为 `[C]`，每个通道独立计算一维卷积，不满足快速路径条件时自动回退原厂卷积分派逻辑。
- **计算公式**：

  $$
  y[0, c, t] = \sum_{k=0}^{K-1} x[0, c, t + k \times \text{dilation} - \text{pad}] \cdot w[c, 0, k] + b[c]
  $$

  输出长度 $L_{\text{out}} = L + 2 \times \text{pad} - (K - 1) \times \text{dilation}$。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入 | 输入张量，形状为 `[1, C, L]`。 | BFLOAT16、FLOAT | ND（逻辑格式 NCL） |
| `weight` | 输入 | 卷积核张量，形状为 `[C, 1, K]`。 | BFLOAT16、FLOAT | ND（逻辑格式 NCL） |
| `bias` | 输入 | 偏置张量，形状为 `[C]`。为保持 Kernel GM 参数布局一致，原型中声明为必填输入，由属性 `has_bias` 控制是否生效；无偏置（`has_bias=0`）时由 `op_api` 传入非空占位张量且 Kernel 不读取其数值。 | BFLOAT16、FLOAT | ND |
| `y` | 输出 | 输出张量，形状为 `[1, C, L_out]`，数据类型与 `x` 一致。 | BFLOAT16、FLOAT | ND（逻辑格式 NCL） |
| `pad` | 属性（可选，默认 `0`） | 两侧对称填充元素数，FP32 不超过 7，BF16 不超过 15。 | INT | — |
| `has_bias` | 属性（可选，默认 `0`） | 是否叠加偏置（`0` 或 `1`）。 | INT | — |
| `is_nlc` | 属性（可选，默认 `0`） | 输入物理存储是否为 NLC 非连续视图（`0` 或 `1`）。 | INT | — |
| `dilation` | 属性（可选，默认 `1`） | 卷积膨胀率，范围为 `[1, 16]`。 | INT | — |
| `enable_hf32` | 属性（可选，默认 `0`） | FP32 下是否按 HF32 计算（`0` 或 `1`）。 | INT | — |

## 约束说明

- 快速路径要求 `groups = C`、步长为 1、左右填充对称、非转置卷积、`batch = 1`、`L >= K`，且卷积核长度 `K` 与膨胀率 `dilation` 均在 `[1, 16]` 范围内。
- 输入、卷积核、偏置和输出的数据类型须一致；FP32 每侧最多填充 7 个元素，BF16 每侧最多填充 15 个元素。
- 物理布局为 NLC 的非连续输入仅支持 BF16、通道数为 128 的倍数、`K = 4`、`dilation = 1` 且 `pad <= 3`。
- 不满足快速路径条件时，接口沿用原卷积分派逻辑调用内置卷积等算子。

## 编译与验证

在仓库根目录执行以下命令：

```bash
bash build.sh --pkg --experimental --soc=ascend950 --ops=conv2d_v2 --vendor_name=exp_conv2d_v2 --noaicpu
bash build.sh -u --ophost --experimental --soc=ascend950 --ops=conv2d_v2
bash build.sh -u --opapi --experimental --soc=ascend950 --ops=conv2d_v2
bash build.sh -u --opgraph --experimental --soc=ascend950 --ops=conv2d_v2
```

安装自定义算子包并加载环境变量后，可运行 Ascend 950 精度验证脚本：

```bash
python3 experimental/conv/conv2d_v2/tests/st/arch35/check_fast.py
```

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn接口 | [test_aclnn_conv2d_v2.cpp](./examples/test_aclnn_conv2d_v2.cpp) | 通过 [aclnnConvolution](./docs/aclnnConvolution.md) 接口方式调用卷积算子并命中 Ascend 950 一维逐通道卷积快路径。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | Conv2DV2 / DepthwiseConv1d | 2026/12/28 | 新增 Ascend 950PR 一维逐通道卷积 DepthwiseConv1d 快路径实现、单元测试与精度验证 |
