/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_inner_product_tiling.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_inner_product_tiling.h"
#include <algorithm>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_key.h"
#include "error_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "conv/common/op_host/op_tiling/convbp_tiling_debug_util.h"
#include "op_common/op_host/util/platform_util.h"

using Ops::NN::Optiling::RecursiveSum;

namespace {
const int32_t kConv3DbpDim = 5;

struct MSplitChoice {
    bool enabled = false;
    uint64_t tileW = 0;
    uint64_t mCnt = 0;
    uint64_t criticalWork = 0;
};

MSplitChoice EvaluateMSplit(uint64_t width, uint64_t baseM, uint64_t parallelWork, uint64_t coreNum, uint64_t tileW)
{
    MSplitChoice choice;
    choice.tileW = tileW;
    choice.mCnt = Ops::Base::CeilDiv(width, tileW);
    const uint64_t rounds = Ops::Base::CeilDiv(parallelWork * choice.mCnt, coreNum);
    // tileW < baseM 时仍只算一个基本块；localW 会将实际 baseM 收缩到 tileW。
    choice.criticalWork = rounds * Ops::Base::CeilDiv(tileW, baseM);
    return choice;
}

MSplitChoice SelectMSplit(uint64_t width, uint64_t baseM, uint64_t m0, uint64_t parallelWork, uint64_t coreNum,
                          uint64_t currentTileM, uint64_t minTileM)
{
    if (width == 0 || baseM == 0 || m0 == 0 || parallelWork == 0 || coreNum == 0 || currentTileM == 0 ||
        minTileM == 0) {
        return {};
    }
    MSplitChoice best = EvaluateMSplit(width, baseM, parallelWork, coreNum, currentTileM);
    const uint64_t qLimit = std::min(Ops::Base::CeilDiv(width, minTileM), coreNum);
    for (uint64_t q = 2; q <= qLimit; ++q) {
        const uint64_t tileW = Ops::Base::CeilAlign(Ops::Base::CeilDiv(width, q), m0);
        if (tileW < minTileM || tileW >= width) {
            continue;
        }
        MSplitChoice candidate = EvaluateMSplit(width, baseM, parallelWork, coreNum, tileW);
        // 仅接受严格改善；相同代价保留较早的候选，避免无收益地增加任务数。
        if (candidate.criticalWork < best.criticalWork) {
            candidate.enabled = true;
            best = candidate;
        }
    }
    return best;
}

MSplitChoice SelectLocalWSplit(uint64_t width, uint64_t baseM, uint64_t m0, uint64_t parallelWork, uint64_t coreNum)
{
    if (m0 == 0) {
        return {};
    }
    constexpr uint64_t LOCAL_W_SPLIT_TILE_MIN = 256;
    const uint64_t minTileM = std::min(baseM, LOCAL_W_SPLIT_TILE_MIN);
    const uint64_t fullTileW = Ops::Base::CeilAlign(width, m0);
    MSplitChoice best = SelectMSplit(width, baseM, m0, parallelWork, coreNum, fullTileW, minTileM);
    // 即使不切 W，局部 A1 窗口和完整 Kw 合入 K 仍生效，整 W 基线可以提交。
    best.enabled = best.tileW != 0;
    return best;
}
} // namespace

namespace Ops {
namespace NN {
namespace Conv {
namespace {

bool IsOutputPaddingAllZero(gert::TilingContext* context, optiling::OpTypeV2 opType)
{
    const bool hasOutputPadding = opType == optiling::OpTypeV2::kConv3DTransposeV2 ||
                                  opType == optiling::OpTypeV2::kExtendConvTranspose ||
                                  opType == optiling::OpTypeV2::kExtendConvTransposeV2;
    // Conv3DBackpropInputV2 has no output_padding attribute; transpose variants do.
    if (!hasOutputPadding) {
        return true;
    }

    const auto outputPadding = GetAttrVector(context, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
    if (outputPadding.size() != static_cast<size_t>(kConv3DbpDim)) {
        return false;
    }
    for (const auto& value : outputPadding) {
        if (value != 0) {
            return false;
        }
    }
    return true;
}

bool IsSplitAdmissionAttrsValid(const Conv3dBpInputV2RunInfo& runInfo, gert::TilingContext* context,
                                optiling::OpTypeV2 opType)
{
    const bool isUnitDilation = runInfo.dilation_d == 1 && runInfo.dilation_h == 1 && runInfo.dilation_w == 1;
    const bool isZeroPadding = runInfo.pad_h == 0 && runInfo.pad_t == 0 && runInfo.pad_u == 0 && runInfo.pad_d == 0 &&
                               runInfo.pad_l == 0 && runInfo.pad_r == 0;
    const int32_t maxStrideW = std::min(runInfo.kernel_w, PAD_DIM_UP);
    // splitW/balanceM当前只支持dilation=1,pad=0,outputpadding=0,stride<min(kw,255)场景
    return isUnitDilation && isZeroPadding && IsOutputPaddingAllZero(context, opType) && runInfo.stride_w < maxStrideW;
}

} // namespace

bool Conv3DDXV2InnerProductTiling::IsCapable()
{
    if (!IsArchAfter35(context_) && !IsSocVersionFuse(context_)) {
        return false;
    }

    if (Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }

    return true;
}

ge::graphStatus Conv3DDXV2InnerProductTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable InnerProduct tiling");
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: InnerProduct got tiling from knowledge_tiling successfully.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    // 计算K轴分段大小实现Cout轴切分，判断是否需要切分
    if (CalcKSegment() == ge::GRAPH_SUCCESS && tilingRunInfo_.enableSplitK) {
        OP_LOGD(opName_, "Enable Split K.");
    }

    // 更新并设置L0基本块
    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    // 核间默认不切K，只设置MN方向分核
    L1TilingParams l1Params;
    if (!InitL1Params(l1Params, l0Params)) {
        return ge::GRAPH_FAILED;
    }

    // 设置MN和循环轴的核间切分策略，只允许调小baseMN
    CoreTilingParams coreParams;
    SetSingleCoreInfo(coreParams, l0Params);
    // 切 Hk/Wk 模式下 baseK 与 Hk/Wk 的切分粒度相关, 不在此处重算
    if (IsSocVersion960() && tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK) {
        // 核间切分调小 baseM/baseN 后 L0A/L0B 的容量约束放宽, 按调整后的基本块重新计算 baseK 且只增大,
        // 减少 K 轴迭代次数
        l0Params.baseK = std::max(l0Params.baseK,
                                  CalculateOptimalBaseK(l0Params.baseM, l0Params.baseN, l0Params, tilingRunInfo_));
    }

    // 更新并设置K方向的L1载入策略
    CalStepK(l1Params, l0Params);

    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params); // L1合法性兜底, 兜底也不行就报错
        if (IsL1ParamsValid(l1Params, l0Params)) {
            SetSingleCoreInfo(coreParams, l0Params); // 重新设置核间切分数据, AdjustBaseMNK可能重新放大基本块
            if (!IsL1ParamsValid(l1Params, l0Params)) {
                // 重设核间切分后基本块可能重新放大超过L1, 需再次兜底
                LegalProtection(l1Params, l0Params);
            }
        }
        if (!IsL1ParamsValid(l1Params, l0Params)) {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                  "params exceed max L1 limit size. baseM:%u, baseN:%u, baseK:%u, stepKa:%u, "
                                  "stepKb:%u, al1Pbuffer:%u, bl1Pbuffer:%u, l1Size:%lu bytes",
                                  l0Params.baseM, l0Params.baseN, l0Params.baseK, l1Params.stepKa, l1Params.stepKb,
                                  static_cast<uint32_t>(l1Params.al1Pbuffer),
                                  static_cast<uint32_t>(l1Params.bl1Pbuffer), platformInfo_.l1_size);
            return ge::GRAPH_FAILED;
        }
    }

    if (IsSocVersion960()) {
        OptimizeL0CBufferMode(coreParams, l1Params, l0Params); // L0C双缓冲与baseM权衡
        OptimizeL1BufferMode(coreParams, l1Params, l0Params);  // 单迭代轴场景关闭A1双缓冲
    }

    SetTilingCondition(coreParams, l1Params, l0Params);
    if (!CheckVectorCoreNum()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "check vector coreNum failed.");
        return ge::GRAPH_FAILED;
    }

    ApplyBalancedMSplit(coreParams, l0Params);
    SetTilingData(coreParams, l1Params, l0Params);
    // 切w与当前tiling结果对比
    const uint64_t baselineCriticalWork = GetStrategyCriticalWork(l0Params.baseM, coreParams.singleCoreCin,
                                                                  coreParams.singleCoreM);
    TryJointLocalWSplit(baselineCriticalWork);

    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2InnerProductTiling::CheckBasicSplitKCondition()
{
    // 判断c04场景,group场景和8bit场景，返回不支持
    if (tilingRunInfo_.enableC04Flag || (unlikely(runInfo_.groups > 1)) ||
        context_->GetOutputDesc(Y_INDEX)->GetDataType() == ge::DT_INT8) {
        tilingRunInfo_.enableSplitK = 0;
        return false;
    }
    return true;
}

void Conv3DDXV2InnerProductTiling::SetSplitKRunInfo(uint32_t hkWk, uint32_t coutThreshold, uint32_t coutSegmentCount)
{
    tilingRunInfo_.kSegment = static_cast<uint64_t>(coutThreshold);
    tilingRunInfo_.kSegmentTail = runInfo_.dedy_cout_g - (coutSegmentCount - 1) * tilingRunInfo_.kSegment;
    // kValueSegment: 每次循环计算的 K 大小 = kSegment * HkWk，对齐到k0
    tilingRunInfo_.kValueSegment = Ops::Base::CeilAlign(tilingRunInfo_.kSegment * hkWk,
                                                        static_cast<uint64_t>(tilingRunInfo_.k0));

    tilingRunInfo_.enableSplitK = (coutSegmentCount > 1) ? 1 : 0;

    if (tilingRunInfo_.enableSplitK) {
        // workspace累加支持fp16、bf16
        if (static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT16) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_BF16) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_HIFLOAT8) ||
            static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT8_E4M3FN)) {
            tilingRunInfo_.useUbAccumForSplitK = true;
        }
    } else {
        // 未开启切K且Dtype为fp32
        tilingRunInfo_.useUbAccumForSplitK = false;
    }
}

ge::graphStatus Conv3DDXV2InnerProductTiling::CalcKSegment()
{
    if (!CheckBasicSplitKCondition()) {
        return ge::GRAPH_FAILED;
    }

    // 超出累加阈值准入
    uint64_t kValue = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.lenHkWkC0;
    uint32_t kValueThreshold = (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK) ? MAX_K_VALUE_SPLIT_K :
                                                                                  MAX_K_VALUE_TILING_KERNEL;
    if (static_cast<int32_t>(runInfo_.c_dtype_bytes) == ge::GetSizeByDataType(ge::DT_FLOAT) &&
        runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW) {
        kValueThreshold = MAX_K_VALUE_FP32_DN;
    }
    if (kValue < kValueThreshold) {
        return ge::GRAPH_FAILED;
    }

    uint32_t hkWk;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        hkWk = static_cast<uint32_t>(runInfo_.kernel_w);
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        hkWk = 1;
    } else {
        hkWk = static_cast<uint32_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    }

    // CoutThreshold: 每个K段能容纳的Cout数量 -> CoutThreshold = FloorAlign(65536 / HkWk, k0)
    uint32_t coutThreshold = (hkWk >= kValueThreshold) ? runInfo_.dedy_cout_g :
                                                         std::max(Ops::Base::FloorDiv(kValueThreshold, hkWk), ONE_U32);
    coutThreshold = std::max(Ops::Base::FloorAlign(coutThreshold, tilingRunInfo_.k0), ONE_U32);
    // CoutSegmentCount: Cout方向的分段数量 -> CoutSegmentCount = ceil(Cout / CoutThreshold)
    uint32_t coutSegmentCount = std::max(Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedy_cout_g), coutThreshold),
                                         ONE_U32);

    SetSplitKRunInfo(hkWk, coutThreshold, coutSegmentCount);

    return ge::GRAPH_SUCCESS;
}

Conv3DDXV2InnerProductTiling::LocalWAttemptState Conv3DDXV2InnerProductTiling::SnapshotLocalWAttempt() const
{
    LocalWAttemptState state;
    state.tilingRunInfo = tilingRunInfo_;
    state.initOutputFlag = runInfo_.initOutputFlag;
    state.loadB1Condition = loadB1Condition_;
    state.loadB2Condition = loadB2Condition_;
    state.kernelSplitMode = kernelSplitMode_;
    state.groupConvMode = groupConvMode_;
    state.a1DbFlag = a1DbFlag_;
    state.b1DbFlag = b1DbFlag_;
    state.isBiasFullLoad = isBiasFullLoad_;
    state.singleIterateDk = singleIterateDk_;
    state.enableLocalWSplit = enableLocalWSplit_;
    state.localWSplitTileW = localWSplitTileW_;
    return state;
}

void Conv3DDXV2InnerProductTiling::RestoreLocalWAttempt(const LocalWAttemptState& state)
{
    tilingRunInfo_ = state.tilingRunInfo;
    runInfo_.initOutputFlag = state.initOutputFlag;
    loadB1Condition_ = state.loadB1Condition;
    loadB2Condition_ = state.loadB2Condition;
    kernelSplitMode_ = state.kernelSplitMode;
    groupConvMode_ = state.groupConvMode;
    a1DbFlag_ = state.a1DbFlag;
    b1DbFlag_ = state.b1DbFlag;
    isBiasFullLoad_ = state.isBiasFullLoad;
    singleIterateDk_ = state.singleIterateDk;
    enableLocalWSplit_ = state.enableLocalWSplit;
    localWSplitTileW_ = state.localWSplitTileW;
}

bool Conv3DDXV2InnerProductTiling::ChooseLocalWTile(const L0TilingParams& l0Params)
{
    if (l0Params.baseM == 0 || l0Params.baseN == 0) {
        return false;
    }
    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(l0Params.baseN));
    const uint64_t parallelWork = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                                  nCnt;
    MSplitChoice choice = SelectLocalWSplit(static_cast<uint64_t>(runInfo_.dedx_w), l0Params.baseM, tilingRunInfo_.m0,
                                            parallelWork, static_cast<uint64_t>(coreNum_));
    if (!choice.enabled || GetLocalWSplitL1Width(l0Params.baseM) == 0) {
        return false;
    }
    localWSplitTileW_ = choice.tileW;
    return true;
}

bool Conv3DDXV2InnerProductTiling::RunLocalWRecompute(L0TilingParams& l0Params, L1TilingParams& l1Params,
                                                      CoreTilingParams& coreParams)
{
    InitBaseMNK(l0Params);
    if (!ChooseLocalWTile(l0Params)) {
        return false;
    }
    if (!InitL1Params(l1Params, l0Params)) {
        return false;
    }
    SetSingleCoreInfo(coreParams, l0Params);
    CalStepK(l1Params, l0Params);
    const uint32_t baseMBeforeProtection = l0Params.baseM;
    const uint32_t baseNBeforeProtection = l0Params.baseN;
    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params);
    }
    if (!IsL1ParamsValid(l1Params, l0Params)) {
        return false;
    }

    if (l0Params.baseM != baseMBeforeProtection || l0Params.baseN != baseNBeforeProtection) {
        if (!ChooseLocalWTile(l0Params)) {
            return false;
        }
        SetSingleCoreInfo(coreParams, l0Params);
        CalStepK(l1Params, l0Params);
        if (!IsL1ParamsValid(l1Params, l0Params)) {
            return false;
        }
    }
    SetTilingCondition(coreParams, l1Params, l0Params);
    return loadB1Condition_ == ENABLE_LOCAL_W &&
           (loadB2Condition_ == B2_TRANSPOSE_AND_REVERSE || loadB2Condition_ == B2_REVERSE_ONLY);
}

uint64_t Conv3DDXV2InnerProductTiling::GetStrategyCriticalWork(uint64_t baseM, uint64_t singleCoreCin,
                                                               uint64_t singleCoreM) const
{
    if (baseM == 0 || singleCoreCin == 0 || singleCoreM == 0) {
        return UINT64_MAX;
    }
    const uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, singleCoreCin);
    const uint64_t parallelWork = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                                  nCnt;
    // 复用balanceM评分
    const MSplitChoice current = EvaluateMSplit(static_cast<uint64_t>(runInfo_.dedx_w), baseM, parallelWork,
                                                static_cast<uint64_t>(coreNum_), singleCoreM);
    return current.criticalWork;
}

bool Conv3DDXV2InnerProductTiling::TryJointLocalWSplit(uint64_t baselineCriticalWork)
{
    if (!IsSplitAdmissionAttrsValid(runInfo_, context_, opType_) || !IsJointLocalWSplitCapable()) {
        return false;
    }

    const LocalWAttemptState saved = SnapshotLocalWAttempt();
    auto restore = [this, &saved]() { RestoreLocalWAttempt(saved); };

    enableLocalWSplit_ = true;
    tilingRunInfo_.tilingHkWkMode = NO_TILING_HWK;
    tilingRunInfo_.lenHkWkC0 = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * tilingRunInfo_.k0;
    tilingRunInfo_.kValue = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.lenHkWkC0;
    tilingRunInfo_.enableSplitK = 0;
    tilingRunInfo_.useUbAccumForSplitK = false;
    runInfo_.initOutputFlag = 0;

    L0TilingParams l0Params;
    L1TilingParams l1Params;
    CoreTilingParams coreParams;
    if (!RunLocalWRecompute(l0Params, l1Params, coreParams)) {
        restore();
        return false;
    }
    // 与当前已决定的tiling策略对比评分，仅当切w严格更优时才启用
    const uint64_t localWCriticalWork = GetStrategyCriticalWork(l0Params.baseM, coreParams.singleCoreCin,
                                                                coreParams.singleCoreM);
    if (localWCriticalWork >= baselineCriticalWork) {
        OP_LOGD(context_->GetNodeName(),
                "Skip joint local-W tiling: criticalWork=%ld not better than current tiling criticalWork=%ld",
                static_cast<int64_t>(localWCriticalWork), static_cast<int64_t>(baselineCriticalWork));
        restore();
        return false;
    }
    SetTilingData(coreParams, l1Params, l0Params);
    const uint64_t mCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), localWSplitTileW_);
    OP_LOGW(
        context_->GetNodeName(),
        "Enable joint local-W tiling: W=%ld, mCnt=%ld, tileW=%ld, baseM=%u, baseN=%u, baseK=%u, stepKa=%u, stepKb=%u, "
        "localL1W=%ld, coreNum=%ld, criticalWork=%ld, baselineCriticalWork=%ld",
        static_cast<int64_t>(runInfo_.dedx_w), static_cast<int64_t>(mCnt), static_cast<int64_t>(localWSplitTileW_),
        l0Params.baseM, l0Params.baseN, l0Params.baseK, l1Params.stepKa, l1Params.stepKb,
        static_cast<int64_t>(GetLocalWSplitL1Width(l0Params.baseM)), static_cast<int64_t>(tilingData_.get_coreNum()),
        static_cast<int64_t>(localWCriticalWork), static_cast<int64_t>(baselineCriticalWork));
    return true;
}

bool Conv3DDXV2InnerProductTiling::IsBalancedMBusinessAdmitted() const
{
    // 支持可选 bias 的 origin g=1，以及无 bias 的 depthwise 组扩维。
    const bool isOriginGroupOne = groupConvMode_ == TILING_GROUP_MODE_ORIGIN &&
                                  loadB2Condition_ == B2_TRANSPOSE_AND_REVERSE && runInfo_.groups == 1 &&
                                  runInfo_.real_g == 1 && runInfo_.enlarge == 1;
    const bool validEnlargedGroups = runInfo_.real_g > 0 && runInfo_.enlarge > 1 &&
                                     runInfo_.real_g == (runInfo_.groups + runInfo_.enlarge - 1) / runInfo_.enlarge;
    const bool isEnlargedDepthwise = groupConvMode_ == TILING_GROUP_MODE_ENLARGE &&
                                     loadB2Condition_ == B2_REVERSE_ONLY && runInfo_.groups > 1 &&
                                     runInfo_.real_g < runInfo_.groups && validEnlargedGroups &&
                                     runInfo_.dedx_cin == runInfo_.groups && runInfo_.dedy_cout == runInfo_.groups &&
                                     runInfo_.dedx_cin_g == runInfo_.enlarge &&
                                     runInfo_.dedy_cout_g == runInfo_.enlarge && !hasBiasFlag_;
    return isOriginGroupOne || isEnlargedDepthwise;
}

bool Conv3DDXV2InnerProductTiling::IsBalancedMSplitCapable()
{
    const bool isNormalRowCMode = (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK &&
                                   loadB1Condition_ == TPL_GM_TO_L1) ||
                                  (tilingRunInfo_.tilingHkWkMode == TILING_HK &&
                                   loadB1Condition_ == ENABLE_TILING_HK) ||
                                  (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK &&
                                   loadB1Condition_ == ENABLE_TILING_HK_WK);
    if (!IsOneDimSplitInputAdmitted() || runInfo_.dedx_w <= 0 || !IsStrictOneDimShape(runInfo_) ||
        !IsNcdhwOnly(runInfo_) || !isNormalRowCMode || IsExclusiveProviderActive(tilingRunInfo_, kernelSplitMode_) ||
        runInfo_.offsetX != 0) {
        return false;
    }
    return IsBalancedMBusinessAdmitted();
}

bool Conv3DDXV2InnerProductTiling::ApplyBalancedMSplit(CoreTilingParams& coreParams, const L0TilingParams& l0Params)
{
    if (!IsSplitAdmissionAttrsValid(runInfo_, context_, opType_) || !IsBalancedMSplitCapable() ||
        coreParams.singleCoreM == 0 || coreParams.singleCoreCin == 0 || l0Params.baseM == 0) {
        return false;
    }

    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, coreParams.singleCoreCin);
    uint64_t parallelWork = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g);
    parallelWork *= nCnt;

    MSplitChoice choice = SelectMSplit(static_cast<uint64_t>(runInfo_.dedx_w), l0Params.baseM, tilingRunInfo_.m0,
                                       parallelWork, static_cast<uint64_t>(coreNum_), coreParams.singleCoreM,
                                       l0Params.baseM);
    if (!choice.enabled) {
        return false;
    }

    const uint64_t oldTileM = coreParams.singleCoreM;
    coreParams.singleCoreM = choice.tileW;
    OP_LOGW(context_->GetNodeName(),
            "Enable balanced M split for %s: W=%ld, oldTileM=%ld, tileM=%ld, mCnt=%ld, P=%ld, baseM=%u, "
            "criticalWork=%ld",
            groupConvMode_ == TILING_GROUP_MODE_ENLARGE ? "group-enlarge" : "origin-group-one",
            static_cast<int64_t>(runInfo_.dedx_w), static_cast<int64_t>(oldTileM), static_cast<int64_t>(choice.tileW),
            static_cast<int64_t>(choice.mCnt), static_cast<int64_t>(parallelWork), l0Params.baseM,
            static_cast<int64_t>(choice.criticalWork));
    return true;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductTiling, 101);

} // namespace Conv
} // namespace NN
} // namespace Ops
