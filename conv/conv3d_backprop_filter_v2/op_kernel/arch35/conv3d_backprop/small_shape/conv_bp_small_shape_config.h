/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_config.h
 * \brief 小shape模板配置与上下文。准入（host侧保证）：group=1/pad=0/stride=1/dilation=1、
 *        batch*dout*ho*wo<=65536、fp16/bf16、x/dedy/y均为NCDHW、每核单基本块(totalCnt<=coreNum)、
 *        baseN为hk*wk*16整倍（保证singleCoreN==baseN，核内无n/m子块迭代）。
 */

#ifndef CONV_BP_SMALL_SHAPE_CONFIG_H
#define CONV_BP_SMALL_SHAPE_CONFIG_H

#include "basic_api/kernel_basic_intf.h"

namespace BpSmallShape {

constexpr uint32_t SS_C0 = 16; // fp16/bf16通道对齐
// 小块mmad需补PIPE_M同步的阈值（M*N < 2560），与通用路径MMAD_THRESHOLD一致
constexpr uint32_t SS_MMAD_BARRIER_THRESHOLD = 2560;
// load3d pad_bottom兼容值（与通用路径一致；本模板pad全0，窗口不越界）
constexpr uint8_t SS_PAD_BOTTOM_COMPAT = 255;
// 缓冲深度上限（tiling pbuffer取值DB_OFF=1/DB_ON=2）
constexpr uint32_t SS_MAX_DB = 2;

struct SmallShapeConfig {
    // NCDHW shape
    uint32_t batch;
    uint32_t cout;
    uint32_t cin;
    uint32_t dout;
    uint32_t ho;
    uint32_t wo;
    uint32_t di;
    uint32_t hi;
    uint32_t wi;
    uint32_t dk;
    uint32_t hk;
    uint32_t wk;
    // 基本块：singleCoreM==baseM、singleCoreN==baseN（host准入保证），K按baseK分块
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint32_t coreNum; // = totalCnt = blockDim，每核恰好一个基本块
    // 缓冲开关（直传dwTiling，取值DB_OFF=1/DB_ON=2）：
    //   al1Pbuffer/bl1Pbuffer驱动L1缓冲集乒乓、al0Pbuffer/bl0Pbuffer驱动L0A/L0B半区乒乓、
    //   cl0Pbuffer驱动L0C视图分半（本模板单子块全量累加+块尾单次搬出，无乒乓对象）
    uint32_t al1Pbuffer;
    uint32_t bl1Pbuffer;
    uint32_t cl0Pbuffer;
    uint32_t al0Pbuffer;
    uint32_t bl0Pbuffer;
};

// 三模块（LoadIn/MmadCompute/StoreOut）共享的精简上下文，由串联类一次派生
template <typename SrcT>
struct SmallShapeCtx {
    // 量纲（Init派生）
    uint32_t hwK;  // hk*wk
    uint32_t dhwK; // dk*hwK
    uint32_t howo; // ho*wo（单轮K全长）
    uint32_t dhwO; // dout*ho*wo（dedy相邻cout步长）
    uint32_t dhwI; // di*hi*wi（fmap相邻cin步长）
    uint32_t hwI;  // hi*wi（fmap相邻din步长）
    uint32_t kIter;
    // 本核基本块
    uint32_t mLen;    // cout段长（尾核取尾值）
    uint32_t nLen;    // cin*hwK段长
    uint32_t ciSlice; // nLen/hwK
    uint64_t yBase;   // y NCDHW块基址
    // GM与L1/L0视图（l1a/l1b指向当前缓冲集、l0a/l0b指向当前半区，由串联类按乒乓切换）
    GlobalTensor<SrcT> dyGm;
    GlobalTensor<SrcT> fmapGm;
    GlobalTensor<float> yGm;
    LocalTensor<SrcT> l1a;
    LocalTensor<SrcT> l1b;
    LocalTensor<SrcT> l0a;
    LocalTensor<SrcT> l0b;
    LocalTensor<float> l0c;
    SmallShapeConfig cfg;
};

__aicore__ inline uint32_t CeilDivU64(uint64_t a, uint32_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

// 当前K分块长度
__aicore__ inline uint32_t ChunkKLen(const SmallShapeConfig& cfg, uint32_t k)
{
    const uint32_t kStart = k * cfg.baseK;
    const uint32_t howo = cfg.ho * cfg.wo;
    return (kStart + cfg.baseK <= howo) ? cfg.baseK : (howo - kStart);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_CONFIG_H
