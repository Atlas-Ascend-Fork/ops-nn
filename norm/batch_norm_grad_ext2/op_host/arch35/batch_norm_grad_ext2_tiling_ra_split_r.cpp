/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_ext2_tiling_ra_split_r.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "batch_norm_grad_ext2_tiling_ra_split_r.h"

using namespace AscendC;

namespace optiling {

constexpr uint64_t STAGE0_R_ELEM_NUM = 4; // mainX, foldX, mainDy, foldDy
constexpr uint64_t STAGE0_A_ELEM_NUM = 4; // mean, rstd, dbeta, dgamma
constexpr uint64_t STAGE2_A_ELEM_NUM = 5; // mean, rstd, dbeta, dgamma, gamma
constexpr uint64_t STAGE2_R_ELEM_NUM = 3; // dy, x, dx
constexpr uint64_t DOUBLE_BUFF = 2;
constexpr uint64_t WORKSPACE_NUM = 6;      // fp32: dbeta_hi/lo/sat + dgamma_hi/lo/sat
constexpr uint64_t WORKSPACE_NUM_FP16 = 4; // fp16: 无 sat 伴生（|x*dy| <= 2^32、R <= 2^32，不会饱和）
constexpr uint64_t ULONG_BIT_LEN = 64;
constexpr int64_t R_LOOP_FACTOR = 64;
constexpr int64_t LIMIT_ADIM_FACTOR = 16;
constexpr uint64_t FLOAT_BYTE_SIZE = sizeof(float);
constexpr uint64_t BNG_RA_SPLIT_R_TK_BASE = 11000000;
constexpr uint64_t BNG_RA_SPLIT_R_TILING_KEY = 50000000;
constexpr size_t BNG_WORKSPACE_RESERVED = 16 * 1024 * 1024;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_FUOR = 4;
constexpr int64_t RECOMPUTE_OR_SPLITR_SHAPE = 1024;

// ---------------------------------------------------------------------------------------------
// kernel 侧 dgamma/dbeta "lane = r" 归约的门控（必须与
// op_kernel/arch35/batch_norm_grad_ext2_ra_split_r_regbase.h 的 kRLane* / EnableRLaneDd
// 逐字一致；kernel 里的 r0Dim == 1 由本模板 IsCapable 保证，所以这里多一个 r0Dim 判断、
// 语义等价）。
//
// 为什么只给"通道极少、R 极长"的形状：旧 stage0 把 lane 当通道用，a = 3 时一条 64-lane 向量
// 只有 3 条有效（4.7%），L1_168（NHWC (5758,84,3,3)、fp32、is_training=true，融合后
// r1 = 1,451,016 / a = 3 / r0 = 1）实测 588.8us、aiv_vec_ratio = 0.951（纯向量受限）。
// 新路径把 r 放进 lane，每元素指令数约降 21×。
//
// host 不需要改 tilingKey / workspace / stage1：新路径的 partial 仍是
// workspace [word][core][channel]（6 段 hi/lo/sat × usedCoreNum × aDim，见 WORKSPACE_NUM），
// 这里用同一判据做两件事：(1) 按同一 UB 预算校验 kernel 的 stage0 tile 放得下；(2) 日志。
// ---------------------------------------------------------------------------------------------
static constexpr int64_t BNG_RLANE_MAX_A_DIM = 8;
static constexpr int64_t BNG_RLANE_MIN_R1 = 65536;
static constexpr int64_t BNG_RLANE_CORE_FACTOR = 4;
static constexpr int64_t BNG_RLANE_TILE_BUDGET_BYTES = 128 * 1024;
static constexpr int64_t BNG_RLANE_CHUNK_CAP = 4096;

static bool EnableRLaneDd(int64_t aDimV, int64_t r0DimV, int64_t r1DimV, int64_t usedCoreNumV)
{
    // aDimV >= 2：a==1 的形状保持旧路径（见 kernel 侧同名函数的注释：L1_rangebound_highpre_341
    // 在 lane=r 归约下 dgamma 出现 NaN/Inf 不匹配）。
    return (aDimV >= 2) && (aDimV <= BNG_RLANE_MAX_A_DIM) && (r0DimV == 1) && (r1DimV >= BNG_RLANE_MIN_R1) &&
           (aDimV * r1DimV >= BNG_RLANE_CORE_FACTOR * usedCoreNumV);
}

bool BatchNormGradExt2TilingRASplitR::IsCapable()
{
    if (r0Dim != 1 || r1Dim < R_LOOP_FACTOR || r1Dim < aDim) {
        return false;
    }

    // 当r1Dim大于1024且aDim小于1024，且r1Dim大于aDim的4倍时，使能此模板。
    if (r1Dim > RECOMPUTE_OR_SPLITR_SHAPE && aDim < RECOMPUTE_OR_SPLITR_SHAPE && r1Dim > aDim * CONST_FUOR) {
        return true;
    }

    return false;
}

ge::graphStatus BatchNormGradExt2TilingRASplitR::DoOpTiling()
{
    dyTypeSize_ = ge::GetSizeByDataType(dyDtype);
    // fp16 的归约不可能饱和（|x*dy| <= 65504^2 = 2^32、R <= 2^32、|sum dy| <= 2^48 << FLT_MAX），
    // 缩放伴生累加器恒为 0 且从不参与结果，内核 fp16 实例化把它整段编译掉了。
    workspaceNum_ = (dyDtype == ge::DT_FLOAT) ? WORKSPACE_NUM : WORKSPACE_NUM_FP16;
    int64_t blockFactor = Ops::Base::CeilDiv(r1Dim, static_cast<int64_t>(coreNum));
    blockFactor_ = std::max(R_LOOP_FACTOR, blockFactor);
    usedCoreNum_ = Ops::Base::CeilDiv(r1Dim, blockFactor_);
    tailBlockFactor_ = (r1Dim % blockFactor_ == 0) ? blockFactor_ : r1Dim % blockFactor_;
    // dgamma/dbeta 归约路径（kernel 内分支，不改 tilingKey）：见文件头的 EnableRLaneDd。
    // dy 必须 fp32 —— 与 kernel 的 IsSameType<DY_TYPE, float> 一一对应（fp16 形状保持旧路径）。
    rLaneDd_ = (dyDtype == ge::DT_FLOAT) && EnableRLaneDd(aDim, r0Dim, r1Dim, usedCoreNum_);
    aFactor_ = std::min(Ops::Base::GetVRegSize(context_) / dyTypeSize_, aDim);
    aFactorAlign_ = Ops::Base::CeilAlign(aFactor_, static_cast<int64_t>(blockSize / dyTypeSize_));
    aLoopTimes_ = Ops::Base::CeilDiv(aDim, aFactorAlign_);
    aFactorTail_ = (aDim % aFactorAlign_ == 0) ? aFactorAlign_ : aDim % aFactorAlign_;

    OP_CHECK_IF(ge::GRAPH_SUCCESS != Stage0Stage1UbTiling(),
                OP_LOGE_WITHOUT_REPORT(context_, "failed Stage0Stage1UbTiling."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ge::GRAPH_SUCCESS != Stage2UbTiling(), OP_LOGE_WITHOUT_REPORT(context_, "failed Stage2UbTiling."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradExt2TilingRASplitR::Stage0Stage1UbTiling()
{
    // 一次计算一个tiling块
    rLoopFactor_ = std::min(R_LOOP_FACTOR, blockFactor_);
    binaryBlockCnt_ = Ops::Base::CeilDiv(blockFactor_, rLoopFactor_);
    binaryFoldPoint_ = (binaryBlockCnt_ <= 1) ? 1 : 1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(binaryBlockCnt_ - 1));
    cacheBuffCnt_ = ULONG_BIT_LEN - __builtin_clzl(binaryBlockCnt_);
    binaryBlockTail_ = (blockFactor_ % rLoopFactor_) == 0 ? rLoopFactor_ : blockFactor_ % rLoopFactor_;
    lastCoreBlockCnt_ = Ops::Base::CeilDiv(tailBlockFactor_, rLoopFactor_);
    lastCoreFoldPoint_ = (lastCoreBlockCnt_ <= 1) ? 1 :
                                                    1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(lastCoreBlockCnt_ - 1));
    lastCoreLoopTail_ = (tailBlockFactor_ % rLoopFactor_) == 0 ? rLoopFactor_ : tailBlockFactor_ % rLoopFactor_;

    // 校验UB是否越界
    uint64_t rElemUbSize = Ops::Base::CeilAlign(
        aFactorAlign_ * rLoopFactor_ * STAGE0_R_ELEM_NUM * dyTypeSize_ * DOUBLE_BUFF, blockSize / dyTypeSize_);
    // double-fp32 累加器：每个 A 子块 dbeta/dgamma 各一组 hi/lo
    int64_t vlFp32 = static_cast<int64_t>(Ops::Base::GetVRegSize(context_) / FLOAT_BYTE_SIZE);
    int64_t accBlockNum = Ops::Base::CeilDiv(aFactorAlign_, vlFp32);
    // fp32 6 段：dbeta/dgamma 各 hi/lo + 各自的缩放伴生累加（见 comp_sum.h CompAddScaled）；
    // fp16 4 段：饱和不可能，伴生累加不分配（与内核 compAccBuf_ 的 4 段一致）
    uint64_t compAccUbSize = Ops::Base::CeilAlign(accBlockNum * vlFp32 * workspaceNum_ * FLOAT_BYTE_SIZE,
                                                  blockSize / FLOAT_BYTE_SIZE);
    uint64_t aElemUbSize = Ops::Base::CeilAlign(aFactorAlign_ * STAGE0_A_ELEM_NUM * DOUBLE_BUFF * FLOAT_BYTE_SIZE,
                                                blockSize / FLOAT_BYTE_SIZE);
    uint64_t oneStepUbSize = rElemUbSize + compAccUbSize + aElemUbSize;
    OP_CHECK_IF(ubSize < oneStepUbSize,
                OP_LOGE_WITHOUT_REPORT(context_, "ubSize %lu less than oneStepUbSize: %lu.", ubSize, oneStepUbSize),
                return ge::GRAPH_FAILED);
    if (rLaneDd_) {
        // kernel 的新 stage0：dy/x 各双缓冲 [aDim][chunk]，chunk 由固定 UB 预算推出
        // （与 kernel 的 ComputeRLaneChunk 同一公式：预算 / (2 张量 × 2 缓冲 × sizeof) / aDim，
        //   向下取整到整向量 VL），外加每通道 6 段的持久 lane 累加器。
        const int64_t elemBudget = BNG_RLANE_TILE_BUDGET_BYTES / (2 * 2 * dyTypeSize_);
        int64_t chunk = elemBudget / aDim;
        chunk = chunk / vlFp32 * static_cast<int64_t>(vlFp32);
        chunk = std::min(chunk, BNG_RLANE_CHUNK_CAP);
        chunk = std::max(chunk, static_cast<int64_t>(vlFp32));
        const int64_t rLaneTileUb = 2 * 2 * aDim * chunk * dyTypeSize_;
        const int64_t rLaneAccUb = 6 * aDim * static_cast<int64_t>(vlFp32) * FLOAT_BYTE_SIZE;
        OP_CHECK_IF(ubSize < rLaneTileUb + rLaneAccUb,
                    OP_LOGE_WITHOUT_REPORT(context_, "rLaneDd ubSize %lu less than tile %ld + acc %ld.", ubSize,
                                           rLaneTileUb, rLaneAccUb),
                    return ge::GRAPH_FAILED);
        OP_LOGI(context_->GetNodeName(), "rLaneDd enabled: aDim %ld, r1Dim %ld, usedCoreNum %ld, rChunk %ld", aDim,
                r1Dim, usedCoreNum_, chunk);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradExt2TilingRASplitR::Stage2UbTiling()
{
    uint64_t aElemUbSize = Ops::Base::CeilAlign(aFactorAlign_ * STAGE2_A_ELEM_NUM * FLOAT_BYTE_SIZE * DOUBLE_BUFF,
                                                blockSize / FLOAT_BYTE_SIZE);
    uint64_t rElemUbSize = Ops::Base::CeilAlign(aFactorAlign_ * STAGE2_R_ELEM_NUM * dyTypeSize_ * DOUBLE_BUFF,
                                                blockSize / dyTypeSize_);
    OP_CHECK_IF(
        ubSize < aElemUbSize + rElemUbSize,
        OP_LOGE_WITHOUT_REPORT(context_, "ubSize %lu less than oneTileUbSize: %lu.", ubSize, aElemUbSize + rElemUbSize),
        return ge::GRAPH_FAILED);
    int64_t dxLoopFactor = Ops::Base::FloorDiv(ubSize - aElemUbSize, rElemUbSize);
    dxLoopFactor_ = std::min(blockFactor_, dxLoopFactor);
    dxLoopTimes_ = Ops::Base::CeilDiv(blockFactor_, dxLoopFactor_),
    dxLoopTail_ = (blockFactor_ % dxLoopFactor_ == 0) ? dxLoopFactor_ : blockFactor_ % dxLoopFactor_;
    dxLastCoreFactor_ = std::min(tailBlockFactor_, dxLoopFactor);
    dxLastCoreTimes_ = Ops::Base::CeilDiv(tailBlockFactor_, dxLastCoreFactor_),
    dxLastCoreTail_ = (tailBlockFactor_ % dxLastCoreFactor_ == 0) ? dxLastCoreFactor_ :
                                                                    tailBlockFactor_ % dxLastCoreFactor_;
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormGradExt2TilingRASplitR::GetTilingKey() const { return BNG_RA_SPLIT_R_TILING_KEY; }

ge::graphStatus BatchNormGradExt2TilingRASplitR::GetWorkspaceSize()
{
    workspaceSize_ = BNG_WORKSPACE_RESERVED + usedCoreNum_ * aDim * FLOAT_BYTE_SIZE * workspaceNum_;
    OP_LOGI(context_->GetNodeName(), "Workspace size: %ld", workspaceSize_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

void BatchNormGradExt2TilingRASplitR::PrintTilingData()
{
    OP_LOGI(context_->GetNodeName(),
            "BatchNormGradExt2TilingRASplitR tilingData: useCoreNum is %ld, rDim is %ld, aDim is %ld, "
            "blockFactor is %ld, tailBlockFactor %ld, rLoopFactor is %ld, binaryBlockCnt is %ld, "
            "binaryFoldPoint is %ld, binaryBlockTail is %ld, lastCoreBlockCnt is %ld, lastCoreFoldPoint is %ld, "
            "lastCoreLoopTail is %ld, aFactor %ld, aFactorAlign is %ld, aFactorTail is %ld, aLoopTimes is %ld, "
            "dxLoopFactor %ld, dxLoopTail is %ld, dxLoopTimes %ld, dxLastCoreFactor %ld, dxLastCoreTail is %ld, "
            "dxLastCoreTimes %ld, cacheBuffCnt is %ld, rLaneDd is %d, tilingKey is %ld",
            usedCoreNum_, tilingData_.rDim, tilingData_.aDim, tilingData_.blockFactor, tilingData_.tailBlockFactor,
            tilingData_.rLoopFactor, tilingData_.binaryBlockCnt, tilingData_.binaryFoldPoint,
            tilingData_.binaryBlockTail, tilingData_.lastCoreBlockCnt, tilingData_.lastCoreFoldPoint,
            tilingData_.lastCoreLoopTail, tilingData_.aFactor, tilingData_.aFactorAlign, tilingData_.aFactorTail,
            tilingData_.aLoopTimes, tilingData_.dxLoopFactor, tilingData_.dxLoopTail, tilingData_.dxLoopTimes,
            tilingData_.dxLastCoreFactor, tilingData_.dxLastCoreTail, tilingData_.dxLastCoreTimes,
            tilingData_.cacheBuffCnt, static_cast<int32_t>(rLaneDd_), GetTilingKey());
    return;
}

ge::graphStatus BatchNormGradExt2TilingRASplitR::PostTiling()
{
    tilingData_.usedCoreNum = usedCoreNum_;
    tilingData_.rDim = r1Dim;
    // fl32(1 / R_exact)：host 侧用 double 求倒数再舍入一次（aicore 侧禁止 double）。
    // 不能写成 fl32(1/fl32(R))：R > 2^24 且不可表示时 fl32(R) != R，会让 dscale/R 整通道
    // 带 (R-fl32(R))/R 的同号偏差（与 comp_sum.h 里两字商/两字倒数修的是同一类问题）。
    tilingData_.reciprocal = static_cast<float>(1.0 / static_cast<double>(r1Dim));
    tilingData_.aDim = aDim;
    tilingData_.blockFactor = blockFactor_;
    tilingData_.tailBlockFactor = tailBlockFactor_;
    tilingData_.rLoopFactor = rLoopFactor_;
    tilingData_.binaryBlockCnt = binaryBlockCnt_;
    tilingData_.binaryFoldPoint = binaryFoldPoint_;
    tilingData_.binaryBlockTail = binaryBlockTail_;
    tilingData_.lastCoreBlockCnt = lastCoreBlockCnt_;
    tilingData_.lastCoreFoldPoint = lastCoreFoldPoint_;
    tilingData_.lastCoreLoopTail = lastCoreLoopTail_;
    tilingData_.aFactor = aFactor_;
    tilingData_.aFactorAlign = aFactorAlign_;
    tilingData_.aFactorTail = aFactorTail_;
    tilingData_.aLoopTimes = aLoopTimes_;
    tilingData_.dxLoopFactor = dxLoopFactor_;
    tilingData_.dxLoopTail = dxLoopTail_;
    tilingData_.dxLoopTimes = dxLoopTimes_;
    tilingData_.dxLastCoreFactor = dxLastCoreFactor_;
    tilingData_.dxLastCoreTail = dxLastCoreTail_;
    tilingData_.dxLastCoreTimes = dxLastCoreTimes_;
    tilingData_.cacheBuffCnt = cacheBuffCnt_;

    uint64_t tilingKey = GetTilingKey();
    context_->SetTilingKey(tilingKey);
    context_->SetScheduleMode(CONST_ONE);
    context_->SetBlockDim(usedCoreNum_);
    auto* tilingDataOut = context_->GetTilingData<std::decay_t<decltype(tilingData_)>>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingDataOut);
    *tilingDataOut = tilingData_;
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNormGradExt2, BatchNormGradExt2TilingRASplitR, BNG_RA_SPLIT_R_TK_BASE);

} // namespace optiling
