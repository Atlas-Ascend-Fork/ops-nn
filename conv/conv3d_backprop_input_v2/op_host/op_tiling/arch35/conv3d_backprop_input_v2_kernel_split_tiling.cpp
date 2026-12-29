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
 * \file conv3d_backprop_input_v2_kernel_split_tiling.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_kernel_split_tiling.h"
#include <map>
#include <numeric>
#include <vector>
#include <algorithm>
#include <log/log.h>
#include "error_util.h"
#include <util/math_util.h>
#include <register/op_impl_registry.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_key.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/common/op_host/op_tiling/conv_math_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"

using Ops::NN::Optiling::RecursiveSum;

namespace {
constexpr uint32_t KERNEL_SPLIT_HW = 1;
constexpr uint32_t KERNEL_SPLIT_H = 2;
constexpr uint32_t CV_FUSE_COUT1_LIMIT = 2;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

ge::graphStatus Conv3DDXV2KernelSplitTiling::GetShapeAttrsInfo()
{
    if (!IsArchAfter35(context_) && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }

    if (Conv3DBackpropInputV2BaseTiling::GetPublicShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tilingRunInfo_.enableSplitKernelFlag = CheckKernelSplitEnable();
    if (!tilingRunInfo_.enableSplitKernelFlag) {
        return ge::GRAPH_SUCCESS;
    }

    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                 static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = kernelSplitPara_.splitHkWkC0 *
                            runInfo_.dedy_cout1_g; // kernel_d是单独的循环，不算在L0的K值上
    tilingRunInfo_.lenHkWkC0 = static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw *
                               tilingRunInfo_.k0;
    uint64_t vecUseSize = tilingRunInfo_.n0 * runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w *
                          dtypeByteL0b_ * TWO;
    tilingRunInfo_.enableVecTransFlag = runInfo_.filterFormat == ge::FORMAT_NCDHW && !kSCoutFullLoad_ &&
                                        (vecUseSize <= platformInfo_.ub_size) &&
                                        (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w != 1);

    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2KernelSplitTiling::IsCapable()
{
    if (!IsArchAfter35(context_) && !IsSocVersionFuse(context_)) {
        return false;
    }

    if (Conv3DDXV2KernelSplitTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }

    if (!tilingRunInfo_.enableSplitKernelFlag) {
        return false;
    }

    return true;
}

uint64_t Conv3DDXV2KernelSplitTiling::GetTilingKey() const
{
    const uint64_t tilingKey = GET_TPL_TILING_KEY(loadB2Condition_, kernelSplitMode_, 0);
    OP_LOGD(context_->GetNodeName(), "loadB2Condition_, loadB1Condition_, kernelSplitMode_ are: [%u, %u, %u]",
            loadB2Condition_, loadB1Condition_, kernelSplitMode_);
    return tilingKey;
}

int32_t Conv3DDXV2KernelSplitTiling::CalFmapHForKernelSplit(const int32_t& mL1Size, bool isKernelSplitOnlyH) const
{
    int32_t hiCal;
    int32_t splitW = isKernelSplitOnlyH ?
                         kernelSplitPara_.curWi :
                         Ops::Base::CeilDiv(static_cast<int32_t>(kernelSplitPara_.curWi), runInfo_.stride_w);
    if (mL1Size % splitW == 0) {
        hiCal = Ops::Base::CeilDiv(mL1Size, splitW);
    } else if (mL1Size > splitW) {
        hiCal = mL1Size / splitW + FMAP_H_NUM;
    } else {
        hiCal = FMAP_H_NUM;
    }
    int32_t khDilation = (Ops::Base::CeilDiv(runInfo_.kernel_h, runInfo_.stride_h) - 1) * runInfo_.dilation_h + 1;
    int32_t hoCal = (hiCal - 1) + khDilation;
    int64_t hoExpand = static_cast<int64_t>(runInfo_.dedy_h);
    return static_cast<int32_t>(std::min(static_cast<int64_t>(hoCal), hoExpand));
}

void Conv3DDXV2KernelSplitTiling::SetParamForKernelSplit(bool isKernelSplitOnlyH)
{
    kernelSplitPara_.curWi = runInfo_.dedx_w;
    if (isKernelSplitOnlyH) {
        kernelSplitPara_.curStrideW = runInfo_.stride_w;
        kernelSplitPara_.strideHW = runInfo_.stride_h;
        kernelSplitPara_.maxSplitKw = runInfo_.kernel_w;
        kernelSplitPara_.splitHiWi = static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_h, runInfo_.stride_h)) *
                                     runInfo_.dedx_w;
        kernelSplitPara_.subSplitHkWkC0 = static_cast<uint64_t>(runInfo_.kernel_h / runInfo_.stride_h) *
                                          runInfo_.kernel_w * blockSize_;
    } else {
        kernelSplitPara_.curStrideW = 1;
        kernelSplitPara_.strideHW = runInfo_.stride_h * runInfo_.stride_w;
        kernelSplitPara_.maxSplitKw = Ops::Base::CeilDiv(runInfo_.kernel_w, runInfo_.stride_w);
        if (runInfo_.dedx_w % runInfo_.stride_w != 0) {
            kernelSplitPara_.curWi += 1; // wi非对齐strideW场景,需要手动将wi对齐stidew,保证输出重排结果正确
        }
        kernelSplitPara_.splitHiWi = static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_h, runInfo_.stride_h)) *
                                     Ops::Base::CeilDiv(runInfo_.dedx_w, runInfo_.stride_w);
        kernelSplitPara_.subSplitHkWkC0 = static_cast<uint64_t>(runInfo_.kernel_h / runInfo_.stride_h) *
                                          (runInfo_.kernel_w / runInfo_.stride_w) * blockSize_;
    }
    kernelSplitPara_.maxSplitKh = Ops::Base::CeilDiv(runInfo_.kernel_h, runInfo_.stride_h);
    kernelSplitPara_.splitHkWkC0 = static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw *
                                   blockSize_;
    kernelSplitPara_.isKernelSplitOnlyH = isKernelSplitOnlyH;
}

bool Conv3DDXV2KernelSplitTiling::CheckKernelSplitHW11Enable()
{
    uint64_t mValueForCheck = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t nValueForCheck = static_cast<uint64_t>(runInfo_.dedx_cin1_g) * BLOCK_CUBE;
    uint64_t kValueForCheck = runInfo_.dedy_cout1_g * BASIC_BLOCK_SIZE_32 / dtypeByteL0b_;
    if (mValueForCheck <= BASIC_BLOCK_SIZE_256) { // Mvalue过小没有基本快数量及计算轮次上的优化
        return false;
    }
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t mCnt = Ops::Base::CeilDiv(mValueForCheck, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    uint64_t nCnt = Ops::Base::CeilDiv(nValueForCheck, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    if (!IsSocVersion960() && batchDepth * mCnt * nCnt <= coreNum_) { // 优化前无法分满核则不走kernel拆分
        return false;
    }
    if (runInfo_.dedx_cin_g <= BASIC_BLOCK_SIZE_32 || runInfo_.dedy_cout_g <= BASIC_BLOCK_SIZE_32) { // 小shape不准入
        return false;
    }
    if (mValueForCheck * kValueForCheck * dtypeByteL0a_ <= static_cast<uint64_t>(platformInfo_.l0_ab_size) &&
        nValueForCheck * kValueForCheck * dtypeByteL0b_ <=
            static_cast<uint64_t>(platformInfo_.l0_ab_size)) { // 不用切块的小shape不准入
        return false;
    }
    // 判断是否能走进fullload tiling模板
    bool fullLoadCondition = (runInfo_.kernel_d <= 1) && (mValueForCheck > nValueForCheck) &&
                             (runInfo_.dedx_w <= static_cast<int32_t>(BASIC_BLOCK_SIZE_512));
    if (fullLoadCondition) {
        bool isMTE2BoundThreshold = (mValueForCheck * nValueForCheck) <
                                    (mValueForCheck + nValueForCheck) * BASIC_BLOCK_SIZE_512;
        bool isFixpBoundThreshold = kValueForCheck <= BASIC_BLOCK_SIZE_128;
        if (isMTE2BoundThreshold || isFixpBoundThreshold) {
            uint64_t bestBaseN = BASIC_BLOCK_SIZE_256;
            bestBaseN = std::min(bestBaseN, nValueForCheck);
            if (kValueForCheck * bestBaseN * dtypeByteL0b_ * TWO <= static_cast<uint64_t>(platformInfo_.l1_size)) {
                return false; // 能走进fullload tiling模板的用例
            }
        }
    }
    if (runInfo_.dedx_h > runInfo_.dedx_w || runInfo_.dedx_cin_g > runInfo_.dedy_cout_g) {
        return false; // MTE2 bound性能恶化 经验判断公式
    }
    return true;
}

bool Conv3DDXV2KernelSplitTiling::CheckBestBlockEnable(uint64_t nValue, uint64_t bestBlockCnt)
{
    if (IsSocVersionFuse(context_)) {
        return nValue <= static_cast<uint64_t>(BASIC_BLOCK_SIZE_64) && runInfo_.dedx_cin_g >= BLOCK_CUBE;
    }
    return bestBlockCnt >= static_cast<uint64_t>(coreNum_) && nValue <= static_cast<uint64_t>(BASIC_BLOCK_SIZE_128) &&
           runInfo_.dedx_cin_g >= BLOCK_CUBE;
}

bool Conv3DDXV2KernelSplitTiling::CheckShapeConditions()
{
    if (!IsSocVersionFuse(context_) &&
        (runInfo_.filterFormat == ge::FORMAT_NDHWC &&      // CV耦合架构，kernel拆分省scalar，性能有收益
         (kSCoutFullLoad_ || runInfo_.dedx_cin_g == 1))) { // cin较小，则转为NDHWC性能较差
        return false;
    }

    // 经验值，耦合架构下，K轴小场景kernel拆分没有明显收益，会引入更多scaler
    if (IsSocVersionFuse(context_) && runInfo_.dedy_cout1 <= CV_FUSE_COUT1_LIMIT) {
        return false;
    }

    if (runInfo_.kernel_h == 1 && runInfo_.kernel_w == 1) {
        if (!CheckKernelSplitHW11Enable()) {
            return false;
        }
        kSCoutFullLoad_ = false;
    }
    // 12 经验值，wi较小时kernel拆分性能较差
    if (!kSCoutFullLoad_ && (runInfo_.dedx_w < 12 ||
                             (runInfo_.dedx_w <= BLOCK_CUBE && kernelSplitPara_.splitHiWi <= BASIC_BLOCK_SIZE_256))) {
        return false; // wi 大于10小于16时，需要M方向足够大, 才能体现kernel拆分的优势
    }
    if (kSCoutFullLoad_ && runInfo_.dedx_w <= TWO_U32) {
        return false; // 全载时wi小于等于2性能不佳，且易触发问题
    }
    return true;
}

bool Conv3DDXV2KernelSplitTiling::IsBaseShapeFitKernelSplitHW(const uint32_t bestBaseMN)
{
    uint64_t availableL1size = platformInfo_.l1_size;
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT);
        // biasL1 size 需按 64B 对齐：kernel 侧 InitBiasTque 按 64B 分配（L1→BT DataCopy 按 64B 粒度）。
        uint64_t biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, BYTE_64);
        availableL1size -= biasSize;
    }

    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        uint64_t scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin_g * vectorScaleCount;
        availableL1size -= scaleSize;
    }

    uint32_t curBaseM = kernelSplitPara_.splitHiWi > bestBaseMN ? bestBaseMN : kernelSplitPara_.splitHiWi;
    int32_t curHo = CalFmapHForKernelSplit(curBaseM);
    uint64_t a1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * runInfo_.dedy_w * blockSize_;
    uint64_t cout1A1 = std::max(static_cast<uint64_t>(1), availableL1size / BUFFER_NUM_DB / a1Size);
    uint64_t cout1 = static_cast<uint64_t>(runInfo_.dedy_cout1_g);
    cout1A1 = cout1A1 >= cout1 ? cout1 : cout1A1;

    kSCoutFullLoad_ = false;
    if (cout1A1 * a1Size > availableL1size) {
        return false;
    }
    uint64_t nValue = static_cast<uint64_t>(runInfo_.dedx_cin1_g) * BLOCK_CUBE;
    uint32_t curBaseN = nValue > bestBaseMN ? bestBaseMN : nValue;
    uint64_t b1Size = static_cast<uint64_t>(dtypeByteL0b_) * curBaseN * kernelSplitPara_.splitHkWkC0;
    uint64_t cout1B1 = (availableL1size - cout1A1 * a1Size) / b1Size;

    uint64_t bestBlockCnt = static_cast<uint64_t>(kernelSplitPara_.splitHiWi / BASIC_BLOCK_SIZE_512) * runInfo_.dedx_d *
                            runInfo_.batch_n;
    bool bestBlockEnable = CheckBestBlockEnable(nValue, bestBlockCnt);

    bool aBFullLoad = cout1B1 >= cout1 * kernelSplitPara_.strideHW && cout1A1 >= cout1 &&
                      curBaseN >= static_cast<uint32_t>(runInfo_.dedx_cin_g) &&
                      (runInfo_.dedy_d == 1 || runInfo_.kernel_d == 1);

    // A B矩阵都全载时，才会在cout全载模板, A B全载时，若cin较小，则转为NDHWC性能较差，仍走cout全载模板
    if (aBFullLoad && !bestBlockEnable && runInfo_.groups == 1 &&
        static_cast<uint32_t>(runInfo_.dedy_cout_g) <= BASIC_BLOCK_SIZE_256) {
        kSCoutFullLoad_ = true;
    }

    if (kernelSplitPara_.isA16W8GroupNoEnlarge) {
        return true;
    }

    return CheckShapeConditions();
}

bool Conv3DDXV2KernelSplitTiling::CheckKernelSplitHWEnable(bool isEnableKernelSplitFlag2,
                                                           const int32_t kernelSplitStrideVal,
                                                           const uint32_t bestBaseMN)
{
    // cout=cin=1,kernel_h/w=2的场景，假设使能kernel拆分会拆成1*1的子kernel同时cin/cout极小会造成算力浪费，无明显收益，故暂不支持kernel拆分
    if (!kernelSplitPara_.isA16W8GroupNoEnlarge && runInfo_.dedx_cin_g == 1 && runInfo_.dedy_cout_g == 1 &&
        isEnableKernelSplitFlag2) {
        return false;
    }

    // 512: 2倍baseM，wi是奇数场景下且wi>512时，由于实现复杂scalar过重暂不支持
    if ((runInfo_.dedx_w % kernelSplitStrideVal != 0 && runInfo_.dedx_w > 512) ||
        !IsBaseShapeFitKernelSplitHW(bestBaseMN)) {
        return false;
    }

    kernelSplitMode_ = KERNEL_SPLIT_HW;
    return true;
}

bool Conv3DDXV2KernelSplitTiling::IsBaseShapeFitKernelSplitH(const uint32_t bestBaseMN)
{
    uint32_t curBaseM = kernelSplitPara_.splitHiWi > bestBaseMN ? bestBaseMN : kernelSplitPara_.splitHiWi;
    int32_t curHo = CalFmapHForKernelSplit(curBaseM, true);
    uint64_t minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo * runInfo_.dedy_w * kernelSplitPara_.curStrideW *
                         blockSize_;
    uint64_t minB1Size = static_cast<uint64_t>(dtypeByteL0b_) * kernelSplitPara_.splitHkWkC0 * BLOCK_CUBE;
    if ((minA1Size + minB1Size) > platformInfo_.l1_size) {
        return false; // coutA1 coutB1都为1时，需要的L1 Size 大于 L1 Buffer Size, 不走kernel拆分
    }

    return true;
}

bool Conv3DDXV2KernelSplitTiling::CheckKernelSplitHEnable(const uint32_t bestBaseMN, const bool relaxSmallShapeGate)
{
    // 32 : 经验阈值 cin cout wi较小时，转置及输出重排性能较差, kenrel拆分性能差
    // 性能模型判 H 优时放宽 wi 门禁(小 wi 的性能风险已由模型条件覆盖)
    if (runInfo_.dedx_cin_g < BLOCK_CUBE || runInfo_.dedy_cout_g < BLOCK_CUBE ||
        (runInfo_.dedx_w < SMALL_DEDX_W_THRESHOLD && !relaxSmallShapeGate)) {
        return false;
    }

    // 当前仅支持pad为0, kernelHW[5, 16], strideH[2, kernelH - 1], hi对齐strideH, filter format NDHWC
    if (runInfo_.kernel_h < runInfo_.stride_h || runInfo_.kernel_h > BLOCK_CUBE) {
        return false;
    }

    // base基本块是否满足kernel splitH要求
    if (!IsBaseShapeFitKernelSplitH(bestBaseMN)) {
        return false;
    }

    kernelSplitMode_ = KERNEL_SPLIT_H;
    return true;
}

// CalcKernelSplitHWSchemeBySearch: 按 HW 拆分执行一次基本块搜索, 得到后续流程实际会下发的 baseM/baseN。
// 搜索的输入(初始基本块、每核任务数上限)依赖拆分模式确定之后才赋值的字段, 此处临时按 HW 模式填入,
// 赋值与 GetShapeAttrsInfo、InitBaseMNK 一致, 搜索结束后恢复原值。
void Conv3DDXV2KernelSplitTiling::CalcKernelSplitHWSchemeBySearch(uint32_t& baseM, uint32_t& baseN)
{
    const TilingRunInfo savedRunInfo = tilingRunInfo_;
    const KernelSplitPara savedPara = kernelSplitPara_;
    const auto savedMode = kernelSplitMode_;

    SetParamForKernelSplit(false);
    kernelSplitMode_ = KERNEL_SPLIT_HW;
    tilingRunInfo_.enableSplitKernelFlag = true;
    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                 static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = kernelSplitPara_.splitHkWkC0 * runInfo_.dedy_cout1_g;
    // 前置转置开关的赋值与 GetShapeAttrsInfo 一致, 搜索按它区分 B 矩阵写入 L1 的方式
    const uint64_t vecUseSize = tilingRunInfo_.n0 * runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w *
                                dtypeByteL0b_ * TWO;
    tilingRunInfo_.enableVecTransFlag = runInfo_.filterFormat == ge::FORMAT_NCDHW && !kSCoutFullLoad_ &&
                                        (vecUseSize <= platformInfo_.ub_size) &&
                                        (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w != 1);

    L0TilingParams l0Params;
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;
    // 初始基本块与 InitBaseMNK 一致
    const bool isLargeKernel = runInfo_.kernel_d * kernelSplitPara_.maxSplitKh * kernelSplitPara_.maxSplitKw > 1;
    l0Params.baseM = isLargeKernel ? BASIC_BLOCK_SIZE_512 : BASIC_BLOCK_SIZE_256;
    l0Params.baseN = isLargeKernel ? BASIC_BLOCK_SIZE_128 : BASIC_BLOCK_SIZE_256;
    l0Params.baseK = isLargeKernel ? BASIC_BLOCK_SIZE_64 / dtypeByteL0b_ : BASIC_BLOCK_SIZE_128 / dtypeByteL0b_;
    baseM = l0Params.baseM;
    baseN = l0Params.baseN;
    uint32_t baseK = l0Params.baseK;
    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params);
    }
    AdjustBaseMNAndSearch(l0Params, baseM, baseN, baseK);

    tilingRunInfo_ = savedRunInfo;
    kernelSplitPara_ = savedPara;
    kernelSplitMode_ = savedMode;
}

bool Conv3DDXV2KernelSplitTiling::IsPreferKernelSplitHOverHW()
{
    if (!IsSocVersion960() || runInfo_.groups != 1) {
        return false;
    }
    // 仅对 kernel == stride 的完美切分建模(HW 限定 stride=2, 此时 kernel 即 2x2);
    // kernel > stride 场景 H 的 W 向放大倍数未建模, 维持 HW 优先
    if (runInfo_.kernel_h != runInfo_.stride_h || runInfo_.kernel_w != runInfo_.stride_w) {
        return false;
    }
    const uint64_t strideH = static_cast<uint64_t>(runInfo_.stride_h);
    const uint64_t strideW = static_cast<uint64_t>(runInfo_.stride_w);
    const uint64_t dedxW = static_cast<uint64_t>(runInfo_.dedx_w);
    const uint64_t dedxH = static_cast<uint64_t>(runInfo_.dedx_h);
    const uint64_t kernelW = static_cast<uint64_t>(runInfo_.kernel_w);
    const uint64_t kernelD = static_cast<uint64_t>(runInfo_.kernel_d);
    const uint64_t kernelH = static_cast<uint64_t>(runInfo_.kernel_h);
    // 两种模式分别估算计算核与向量核两条时间线, 取较大者作为每核耗时。
    // 计算核: 每个块按首个子核的装载加上该块全部子核的计算计入, 其余子核的装载以及后续块的装载都与计算重叠。
    // 向量核: 每次输出重排的耗时由固定开销与按有效速率搬运的字节组成, 各次重排依次执行。
    // 不经过 workspace 时结果直接从 UB 写回; 经过 workspace 时需先从 workspace 读回, 且各子核的结果
    // 交错写出, 写回粒度更细, 有效速率更低。
    // 只按 H 拆时, 基本块在默认基本块与形状上限的较小者之内, 按 M 方向折半取若干候选, 取估算耗时最小者;
    // 按 HW 拆时, 基本块取搜索实际会下发的块(见 CalcKernelSplitHWSchemeBySearch)。
    constexpr double rateFactor = 0.8;
    constexpr uint64_t defaultBaseM = 512;
    constexpr uint64_t defaultBaseN = 128;
    constexpr uint64_t baseMCandidateNum = 3;
    constexpr double stepMinCycles = static_cast<double>(K_ITER_MIN_CYCLES); // 每个 K 分步的时长下限(周期)
    // 以下三个速率为各段搬运的吞吐上限(字节/周期, 定义见 conv3d_backprop_input_v2_inner_product_tiling.h)
    // 乘以有效系数 rateFactor, 与基本块搜索的装载代价模型使用同一组上限; 其中 L1 到 L0 的装载速率
    // 搜索模型可从平台信息读取, 此处取默认值
    const double aLoadRate = static_cast<double>(MTE2_ENGINE_BYTES_PER_CYCLE) * rateFactor; // A 矩阵 GM -> L1
    // B 矩阵: 未开前置转置时为跳写 L1, 开启前置转置后连续写入。前置转置的开关在拆分模式确定之后才置位,
    // 此处按其开启条件预判: 权重为 NCDHW 格式、卷积核不为 1x1x1、权重转置所需的 UB 放得下
    const uint64_t bytesB = dtypeByteL0b_;
    const bool vecTransExpected = runInfo_.filterFormat == ge::FORMAT_NCDHW && !kSCoutFullLoad_ &&
                                  kernelD * kernelH * kernelW != 1 &&
                                  static_cast<uint64_t>(BLOCK_CUBE) * kernelD * kernelH * kernelW * bytesB * DB_ON <=
                                      platformInfo_.ub_size;
    const double bL1WriteRate = static_cast<double>(vecTransExpected ? MTE2_ENGINE_BYTES_PER_CYCLE :
                                                                       L1_STRIDED_WRITE_BYTES_PER_CYCLE) *
                                rateFactor;
    const double l1ToL0Rate = static_cast<double>(L0_LOAD_BYTES_PER_CYCLE_DEFAULT) * rateFactor; // L1 -> L0A/L0B
    // 输出重排的耗时参数与基本块搜索共用, 见 conv3d_backprop_input_v2_inner_product_tiling.h
    constexpr double rearrangeFixedCycles = static_cast<double>(KS_REARRANGE_FIXED_CYCLES);
    constexpr double rearrangeWriteRate = static_cast<double>(KS_REARRANGE_WRITE_BYTES_PER_CYCLE);
    constexpr double rearrangeWorkSpaceFixedCycles = static_cast<double>(KSW_REARRANGE_FIXED_CYCLES);
    constexpr double workSpaceReadRate = static_cast<double>(KSW_READ_BYTES_PER_CYCLE);
    constexpr double rearrangeWorkSpaceWriteRate = static_cast<double>(KSW_WRITE_BYTES_PER_CYCLE);
    constexpr double minGainRatio = 0.05; // 只按 H 拆的估算耗时至少低 5% 才选择
    const uint64_t bytesA = dtypeByteL0a_;
    const uint64_t bytesOut = dtypeByteL0c_;
    const uint64_t coutAligned = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * blockSize_;
    const uint64_t nValue = static_cast<uint64_t>(runInfo_.dedx_cin1_g) * BLOCK_CUBE;
    const uint64_t layers = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    const uint64_t splitWi = Ops::Base::CeilDiv(dedxW, strideW);
    const double cubeMacsPerCycle = BLOCK_CUBE * BLOCK_CUBE * BLOCK_CUBE * 2 / dtypeByteL0b_;
    const double l0ElementNum = static_cast<double>(platformInfo_.l0_ab_size) / DB_ON / bytesB;

    // 一种模式在给定 baseM 下的每核耗时; subKernelNum 为每块的子核(相位)数, tapsPerSub 为每个子核的
    // 核位置数, realPositions 为每块覆盖的输出位置数
    auto cyclesOfScheme = [this, &dedxH, &dedxW, &strideH, &strideW, &splitWi, &kernelW, &kernelD, &nValue, &layers,
                           &l0ElementNum, &coutAligned, &cubeMacsPerCycle, &l1ToL0Rate, &bytesA, &bytesB, &bytesOut,
                           &aLoadRate, &bL1WriteRate](bool isOnlyH, uint64_t baseM, uint64_t baseN) -> double {
        const uint64_t virtualM = isOnlyH ? Ops::Base::CeilDiv(dedxH, strideH) * dedxW :
                                            Ops::Base::CeilDiv(dedxH, strideH) * splitWi;
        // 只按 H 拆时相位属于任务编号(块数中已按相位数统计), 每个任务只处理一个相位、每个虚拟行一个输出位置
        const uint64_t subKernelNum = isOnlyH ? 1 : strideH * strideW;
        const uint64_t tapsPerSub = isOnlyH ? kernelW : 1;
        const uint64_t realPositions = isOnlyH ? 1 : strideH * strideW;
        uint64_t baseK = static_cast<uint64_t>(l0ElementNum / std::max(baseM, baseN)) / blockSize_ * blockSize_;
        baseK = std::max(baseK, static_cast<uint64_t>(blockSize_));
        baseK = std::min(baseK, coutAligned * tapsPerSub);
        const uint64_t mTiles = Ops::Base::CeilDiv(virtualM, baseM);
        const uint64_t nTiles = Ops::Base::CeilDiv(nValue, baseN);
        const uint64_t blocks = layers * mTiles * nTiles * (isOnlyH ? strideH : 1);
        const uint64_t blocksPerCore = Ops::Base::CeilDiv(blocks, static_cast<uint64_t>(coreNum_));

        const double stepMmad = static_cast<double>(baseM) * baseN * baseK / cubeMacsPerCycle;
        const double stepL0Load = static_cast<double>(std::max(baseM, baseN)) * baseK * bytesB / l1ToL0Rate;
        const double stepCycles = std::max({stepMmad, stepL0Load, static_cast<double>(stepMinCycles)});
        const uint64_t steps = Ops::Base::CeilDiv(coutAligned * tapsPerSub, baseK) * subKernelNum * kernelD;
        const double computeCycles = steps * stepCycles;

        const uint64_t aRows = isOnlyH ? Ops::Base::CeilDiv(baseM, dedxW) : Ops::Base::CeilDiv(baseM, splitWi);
        const double aBytes = static_cast<double>(aRows) * runInfo_.dedy_w * coutAligned * subKernelNum * kernelD *
                              bytesA;
        const double bBytes = static_cast<double>(baseN) * coutAligned * tapsPerSub * subKernelNum * kernelD * bytesB;
        const double loadCycles = aBytes / aLoadRate + bBytes / bL1WriteRate;
        const double cubeCoreCycles = static_cast<double>(blocksPerCore) * (loadCycles / subKernelNum + computeCycles);

        // HW 模式是否经 workspace 重排与下发的判断相同, 见 CalcKernelSplitWorkspaceReadBytes
        const bool useWorkSpace = !isOnlyH && CalcKernelSplitWorkspaceReadBytes(baseM, baseN) > 0;
        const double unitBytes = static_cast<double>(baseM) * baseN * bytesOut * realPositions / subKernelNum;
        const double rearrangeCycles = !useWorkSpace ? rearrangeFixedCycles + unitBytes / rearrangeWriteRate :
                                                       rearrangeWorkSpaceFixedCycles + unitBytes / workSpaceReadRate +
                                                           unitBytes / rearrangeWorkSpaceWriteRate;
        const double vectorCoreCycles = rearrangeCycles * blocksPerCore * subKernelNum;

        return std::max(cubeCoreCycles, vectorCoreCycles);
    };
    auto coreCyclesH = [&cyclesOfScheme, &defaultBaseM, &defaultBaseN, &nValue, &dedxH, &strideH, &dedxW]() -> double {
        const uint64_t virtualM = Ops::Base::CeilDiv(dedxH, strideH) * dedxW;
        double bestCycles = 0;
        for (uint64_t i = 0; i < baseMCandidateNum; ++i) {
            const uint64_t baseM = std::max(std::min(defaultBaseM, virtualM) >> i, static_cast<uint64_t>(BLOCK_CUBE));
            const double cycles = cyclesOfScheme(true, baseM, std::min(defaultBaseN, nValue));
            bestCycles = (i == 0) ? cycles : std::min(bestCycles, cycles);
        }
        return bestCycles;
    };

    const double hDur = coreCyclesH(); // 按 HW 拆分的耗时按搜索实际会下发的块估算: 搜索从初始基本块出发,
                                       // 每核任务数不超过初始方案的轮数,
    // 这里按 M 方向折半取到的候选(尤其是无需经过 workspace 的小块)可能不在搜索范围内
    uint32_t hwBaseM = 0;
    uint32_t hwBaseN = 0;
    CalcKernelSplitHWSchemeBySearch(hwBaseM, hwBaseN);
    // 按 HW 拆分时每块的行数按 dx 宽度的一半向下对齐后再切任务, 估算使用对齐后的 baseM
    const uint64_t hwAlignedM = std::max(static_cast<uint64_t>(hwBaseM) / splitWi, ONE_U64) * splitWi;
    const double hwDur = cyclesOfScheme(false, hwAlignedM, hwBaseN);
    return hDur <= hwDur * (1 - minGainRatio);
}

bool Conv3DDXV2KernelSplitTiling::CheckDtypeCompatibility()
{
    if (!IsSocVersionFuse(context_)) {
        // 非52场景，kernel拆分不支持group
        return runInfo_.groups == 1;
    }

    size_t filterIndex = FILTER_INDEX;
    size_t outputBackpropIndex = OUTPUT_BP_INDEX;
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        outputBackpropIndex = FILTER_INDEX;
        filterIndex = OUTPUT_BP_INDEX;
    }

    ge::DataType filterDtype = context_->GetInputDesc(filterIndex)->GetDataType();
    ge::DataType outputBackpropDtype = context_->GetInputDesc(outputBackpropIndex)->GetDataType();
    if (outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_INT8) {
        kernelSplitPara_.isA16W8 = true;
        if (runInfo_.groups > 1 && runInfo_.enlarge == 1) {
            kernelSplitPara_.isA16W8GroupNoEnlarge = true;
            return true;
        }
        return false;
    } else {
        return runInfo_.groups == 1;
    }
}

bool Conv3DDXV2KernelSplitTiling::CheckBasicConstraints()
{
    if (runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1) {
        return false;
    }

    if (runInfo_.filterFormat != ge::FORMAT_NCDHW && runInfo_.filterFormat != ge::FORMAT_NDHWC) {
        return false;
    }

    bool isPadAlign = (runInfo_.pad_u == runInfo_.pad_d && runInfo_.pad_l == runInfo_.pad_r);
    return isPadAlign;
}

bool Conv3DDXV2KernelSplitTiling::CheckShapeValue() const
{
    if (kernelSplitPara_.isA16W8GroupNoEnlarge) {
        return true;
    }
    constexpr uint32_t bestBaseMN = 256; // kernel拆分M N最优基本块
    uint64_t mValue = static_cast<uint64_t>(runInfo_.dedx_w) * runInfo_.dedx_h;
    return !(mValue < bestBaseMN &&
             runInfo_.dedy_cout1_g == 1); // 当输入shape较少时，拆分后还多了几次数据搬运，性能可能没有正收益
}

bool Conv3DDXV2KernelSplitTiling::CheckKernelSizeStrideMatch(int32_t kernelSplitStrideVal, uint32_t splitKernelSize1,
                                                             uint32_t splitKernelSize2, uint32_t splitKernelSize3,
                                                             uint32_t splitKernelSize4)
{
    return (runInfo_.kernel_w == splitKernelSize1 && runInfo_.kernel_h == splitKernelSize1) ||
           (runInfo_.kernel_w == splitKernelSize2 && runInfo_.kernel_h == splitKernelSize2) ||
           (runInfo_.kernel_w == splitKernelSize3 && runInfo_.kernel_h == splitKernelSize3) ||
           (runInfo_.kernel_w == splitKernelSize4 && runInfo_.kernel_h == splitKernelSize4);
}

bool Conv3DDXV2KernelSplitTiling::TryKernelSplitHW(uint32_t bestBaseMN)
{
    // 因为ub重排后搬出GM（NCDHW->NDHWC），数据必须32B对齐，无法实现
    if (runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.yFormat != ge::FORMAT_NCDHW) {
        return false;
    }
    constexpr int32_t kernelSplitStrideVal = 2; // 2:当前仅stride等于2的kernel拆分
    constexpr uint32_t splitKernelSize1 = 1;    // 1:当前支持kernel等于1, stride等于2的kernel拆分
    constexpr uint32_t splitKernelSize2 = 2;    // 2:当前支持kernel等于2, stride等于2的kernel拆分
    constexpr uint32_t splitKernelSize3 = 3;    // 3:当前支持kernel等于3, stride等于2的kernel拆分
    constexpr uint32_t splitKernelSize4 = 4;    // 4:当前支持kernel等于4, stride等于2的kernel拆分

    bool strideMatch = (runInfo_.stride_w == kernelSplitStrideVal && runInfo_.stride_h == kernelSplitStrideVal);
    if (!strideMatch) {
        return false;
    }

    bool kernelSizeMatch = CheckKernelSizeStrideMatch(kernelSplitStrideVal, splitKernelSize1, splitKernelSize2,
                                                      splitKernelSize3, splitKernelSize4);
    if (!kernelSizeMatch) {
        return false;
    }

    bool isEnableKernelSplitFlag2 = (runInfo_.kernel_w == splitKernelSize2 && runInfo_.kernel_h == splitKernelSize2);
    SetParamForKernelSplit(false);
    return CheckKernelSplitHWEnable(isEnableKernelSplitFlag2, kernelSplitStrideVal, bestBaseMN);
}

bool Conv3DDXV2KernelSplitTiling::TryKernelSplitH(uint32_t bestBaseMN, bool relaxSmallShapeGate)
{
    constexpr int32_t kernelSplitStrideVal = 2;
    if (runInfo_.stride_h < kernelSplitStrideVal || runInfo_.kernel_h < kernelSplitStrideVal) {
        return false;
    }

    SetParamForKernelSplit();
    return CheckKernelSplitHEnable(bestBaseMN, relaxSmallShapeGate);
}

bool Conv3DDXV2KernelSplitTiling::CheckKernelSplitEnable()
{
    if (!CheckDtypeCompatibility() || !CheckBasicConstraints() || !CheckShapeValue()) {
        return false;
    }

    // kernel拆分不支持offsetX
    if (runInfo_.offsetX != 0) {
        return false;
    }

    constexpr uint32_t bestBaseMN = 256;

    // 性能模型判 H 更优时优先尝试 H 拆分(放宽 wi 门禁), H 不可行时回退 HW, 保持原 HW 优先语义
    if (!hasDualOutput_) {
        if (IsPreferKernelSplitHOverHW() && TryKernelSplitH(bestBaseMN, true)) {
            return true;
        }
        if (TryKernelSplitHW(bestBaseMN)) {
            return true;
        }
    }

    return TryKernelSplitH(bestBaseMN);
}

void Conv3DDXV2KernelSplitTiling::UpdateWorkSpaceSize(L0TilingParams& l0Params)
{
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        int32_t dtypeRatio = (dtypeByteL0c_ == 1) ? 2 : 1; // 8bit fixpipe搬ub需要对齐到32
        int32_t evenWi = Ops::Base::CeilDiv(static_cast<int32_t>(kernelSplitPara_.curWi), runInfo_.stride_w);
        int32_t alignWi = Ops::Base::CeilAlign(evenWi, BLOCK_CUBE * dtypeRatio);
        int32_t hi = Ops::Base::CeilDiv(static_cast<int32_t>(l0Params.baseM), evenWi);
        if (runInfo_.dedx_w % runInfo_.stride_w != 0) { // 奇数场景下，每个HW平面都需要在最后补一行
            hi += 1;
        }

        uint64_t curUbSize = static_cast<uint64_t>(hi) * alignWi * dtypeByteL0c_ * dtypeRatio * l0Params.baseN *
                             4; // 4:输出重排时，需要4块HW_SIZE * baseN数据来实现
        if (curUbSize > platformInfo_.ub_size || kernelSplitPara_.curWi % BLOCK_CUBE != 0) {
            usrSpaceSizeForKernelSplit_ = curUbSize * coreNum_;
            kSUseWorkSpace_ = 1;
        }

        // L0C 单帧只需容纳一次矩阵乘的结果 baseM * baseN(fixpipe 每次只搬 baseM 行, 无论输出是否经过 workspace)
        uint64_t curL0cSize = l0Params.baseM * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON;

        if (curL0cSize > platformInfo_.l0_c_size) {
            l0Params.cl0Pbuffer = DB_OFF;
        }
    }
}

// 960 族 KERNEL_SPLIT_HW: 任务数恰为核数的整数倍且每核多于一个任务时, 把每核的多个 M 块合并成一个任务:
// 每核行数按合并倍数放大, baseM 不变(任务内仍按 baseM 分块计算), 每个核只处理一个任务, 减少任务之间的
// 固定开销(任务初始化、与向量核的同步、流水线重新填满)。M 块数不能被合并倍数整除时保持原分核。
void Conv3DDXV2KernelSplitTiling::MergeKernelSplitTasksForSingleWave(CoreTilingParams& coreParams) const
{
    if (kernelSplitMode_ != KERNEL_SPLIT_HW || coreParams.singleCoreM == 0) {
        return;
    }
    const uint64_t mCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(coreParams.singleCoreM));
    const uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    const uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    const uint64_t totalCnt = batchDepth * static_cast<uint64_t>(runInfo_.real_g) * mCnt * nCnt;
    if (totalCnt <= static_cast<uint64_t>(coreNum_) || totalCnt % static_cast<uint64_t>(coreNum_) != 0) {
        return;
    }
    const uint64_t merge = totalCnt / static_cast<uint64_t>(coreNum_);
    if (mCnt % merge != 0) {
        return;
    }
    coreParams.singleCoreM = static_cast<uint32_t>(coreParams.singleCoreM * merge);
}

void Conv3DDXV2KernelSplitTiling::SetTilingCondition([[maybe_unused]] const CoreTilingParams& coreParams,
                                                     const L1TilingParams& l1Params,
                                                     [[maybe_unused]] const L0TilingParams& l0Params)
{
    a1DbFlag_ = l1Params.al1Pbuffer == DB_ON;
    b1DbFlag_ = l1Params.bl1Pbuffer == DB_ON;
    loadB2Condition_ = B2_REVERSE_ONLY; // kernel拆分默认走只逆序不转置
}

void Conv3DDXV2KernelSplitTiling::SetTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                                const L0TilingParams& l0Params)
{
    SetCommonTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_kSCoutFullLoad(kSCoutFullLoad_);
    tilingData_.set_kSUseWorkSpace(kSUseWorkSpace_);
    uint64_t totalCnt = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                        Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                        Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, coreParams.singleCoreM) *
                        Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    if (kernelSplitPara_.isKernelSplitOnlyH) {
        totalCnt *= runInfo_.stride_h;
    }
    if (tilingRunInfo_.enableVecTransFlag) {
        uint64_t cntCoutCin1 = static_cast<uint64_t>(runInfo_.dedy_cout_g) *
                               Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                  static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t tmpCnt = Ops::Base::CeilDiv(cntCoutCin1, GetCVRation()); // v100, v120 C:V=1:2
        totalCnt = std::max(totalCnt, tmpCnt); // vector需要的aiCoreNum和cube需要的aiCoreNum不一定一样，取大值
    }
    tilingData_.set_coreNum(std::min(totalCnt, static_cast<uint64_t>(coreNum_)));

    SetTilingCondition(coreParams, l1Params, l0Params);
}

ge::graphStatus Conv3DDXV2KernelSplitTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable kernel split tiling");
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: KernelSplit got tiling from knowledge_tiling successfully.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    // 更新并设置L0基本块
    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    // 核间默认不切K，只设置MN方向分核
    L1TilingParams l1Params;
    InitL1Params(l1Params, l0Params);

    // 设置MN和循环轴的核间切分策略, 允许重写BaseMNK
    CoreTilingParams coreParams;
    SetSingleCoreInfo(coreParams, l0Params);
    if (kernelSplitTailSafeFailed_) {
        return ge::GRAPH_FAILED;
    }

    // Lever B: 按"每核 M 行数 = waves*baseM"择优重选 baseM, 改善核利用率/消除尾轮;
    // 只在能找到更优且完全合法的候选时改写 baseM, 否则保持 master 选择(后续链路不变)
    BalanceBaseMForKernelSplit(l0Params, l1Params, coreParams);

    // 核间切分后 baseM/baseN 通常小于 InitBaseMNK 时的满配值, L0 有富余:
    // 用真实 baseM/baseN 重新取 L0 允许的最大 baseK, 减少 kIter 迭代次数(摊薄每 kIdx 的固定 scalar 开销)
    BoostBaseKForKernelSplit(l0Params);

    // 更新并设置K方向的L1载入策略
    Conv3DBackpropInputV2BaseTiling::CalStepK(l1Params, l0Params);

    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params); // L1合法性兜底
        if (IsL1ParamsValid(l1Params, l0Params)) {
            // 重新设置核间切分数据，只允许调小baseMN
            SetSingleCoreInfo(coreParams, l0Params);
            if (kernelSplitTailSafeFailed_) {
                return ge::GRAPH_FAILED;
            }
        } else {
            OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                   "params exceed max L1 limit size. baseM:%u, baseN:%u, baseK:%u, stepKa:%u, "
                                   "stepKb:%u, al1Pbuffer:%u, bl1Pbuffer:%u, l1Size:%lu bytes",
                                   l0Params.baseM, l0Params.baseN, l0Params.baseK, l1Params.stepKa, l1Params.stepKb,
                                   static_cast<uint32_t>(l1Params.al1Pbuffer),
                                   static_cast<uint32_t>(l1Params.bl1Pbuffer), platformInfo_.l1_size);
            return ge::GRAPH_PARAM_INVALID;
        }
    }

    if (tilingRunInfo_.lenHkWkC0 != kernelSplitPara_.subSplitHkWkC0 && l0Params.baseK != tilingRunInfo_.k0) {
        // 子kernel不对齐，需要调整baseK确保完整加载hkwk
        uint32_t cout1A1 = l1Params.stepKa * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        uint32_t cout1B1 = l1Params.stepKb * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        // cout1不变，更新baseK,stepka,stepkb,满足完整加载hkwk要求
        ShrinkBaseKForKernelSplit(l1Params, l0Params, cout1A1, cout1B1);
    }
    UpdateWorkSpaceSize(l0Params);
    if (IsSocVersion960()) {
        MergeKernelSplitTasksForSingleWave(coreParams);
    }
    if (!Conv3DBackpropInputV2BaseTiling::CheckVectorCoreNum()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "check vector coreNum failed.");
        return ge::GRAPH_FAILED;
    }
    SetTilingData(coreParams, l1Params, l0Params);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2KernelSplitTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = GetSysWorkspaceSize();
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }

    if (isGetTilingFromRepo) {
        workspaces[0] = usrSpaceSize;
        return ge::GRAPH_SUCCESS;
    }

    if (tilingRunInfo_.enableVecTransFlag) {
        size_t usrSpaceSizeForVecTrans = static_cast<size_t>(runInfo_.dedy_cout_g) * runInfo_.kernel_d *
                                         runInfo_.kernel_h * runInfo_.kernel_w *
                                         Ops::Base::CeilAlign(static_cast<size_t>(runInfo_.dedx_cin_g),
                                                              static_cast<size_t>(tilingRunInfo_.n0)) *
                                         dtypeByteL0b_; // n0即Cin0
        workspaces[0] += usrSpaceSizeForVecTrans;
        OP_LOGD(opName_, "Enable vector transpose weight matrix before cube, usrSpaceSize = %ld bytes",
                usrSpaceSizeForVecTrans);
    }

    if (usrSpaceSizeForKernelSplit_ > 0) {
        workspaces[0] += usrSpaceSizeForKernelSplit_;
        OP_LOGD(opName_, "Enable kernel split, usrSpaceSize = %ld bytes", usrSpaceSizeForKernelSplit_);
    }
    OP_LOGD(opName_, "workspaces[0] = %ld bytes", workspaces[0]);

    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2KernelSplitTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;

    // Kernel大于1时格式转换Bound, baseM大，baseN小, 方便掩盖右矩阵转换
    // Kernel为1时带宽需求高使用计算访存比最高的256*256基本块
    uint32_t bestBaseM = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseN = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseK = BASIC_BLOCK_SIZE_128 / dtypeByteL0b_;

    if (runInfo_.kernel_d * kernelSplitPara_.maxSplitKh * kernelSplitPara_.maxSplitKw > 1) {
        bestBaseM = BASIC_BLOCK_SIZE_512;
        bestBaseN = BASIC_BLOCK_SIZE_128;
        bestBaseK = BASIC_BLOCK_SIZE_64 / dtypeByteL0b_;
    }
    l0Params.baseM = bestBaseM;
    l0Params.baseN = bestBaseN;
    l0Params.baseK = bestBaseK;
    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params); // 耦合架构scalar bound严重，pingpong性能无收益，关闭pingpong可以掩盖scalar时间
    }

    AdjustBaseMNK(l0Params, tilingRunInfo_);
}

void Conv3DDXV2KernelSplitTiling::UpdateL0CBufferMode(L0TilingParams& l0Params)
{
    // 在baseM*baseN*DB_ON等于L0c大小时，切H场景有偶现的aic问题，经测试关掉db性能无影响
    l0Params.cl0Pbuffer = DB_OFF;
    uint32_t usedL0cSize = l0Params.baseM * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON;
    if (usedL0cSize < platformInfo_.l0_c_size ||
        (kernelSplitMode_ == KERNEL_SPLIT_HW && usedL0cSize == platformInfo_.l0_c_size)) {
        l0Params.cl0Pbuffer = DB_ON;
    }
}

void Conv3DDXV2KernelSplitTiling::EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    uint32_t hoCal = CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH); // 此处默认stepM=1
    uint64_t curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) * hoCal * runInfo_.dedy_w *
                           kernelSplitPara_.curStrideW * tilingRunInfo_.m0;
    bool isNeedShrinkStepKa = !kernelSplitPara_.isKernelSplitOnlyH && runInfo_.kernel_h == 3; // 3 : 子kernel不一致
    Conv3DBackpropInputV2BaseTiling::EqualL1MatchStepMNKCore(l1Params, l0Params, curHiWiSize, isNeedShrinkStepKa);
}

void Conv3DDXV2KernelSplitTiling::LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    Conv3DBackpropInputV2BaseTiling::LadderMatchStepMNK(l1Params, l0Params);

    if (!kernelSplitPara_.isKernelSplitOnlyH && runInfo_.kernel_h == 3) { // 3 : kernelH为3时, 子kernel不一致
        uint32_t minCoutA1 = l0Params.baseK / tilingRunInfo_.k0;
        uint32_t cout1A1 = (l1Params.stepKa * l0Params.baseK) / tilingRunInfo_.lenHkWkC0;
        if (cout1A1 > minCoutA1) {
            cout1A1 = (cout1A1 / minCoutA1) * minCoutA1;
            l1Params.stepKa = tilingRunInfo_.lenHkWkC0 * cout1A1 / l0Params.baseK;
            l1Params.stepKb = l1Params.stepKa;
        }
    }
}

bool Conv3DDXV2KernelSplitTiling::IsL1ParamsValid(const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    if (!Conv3DBackpropInputV2BaseTiling::IsHkWkAligned(l1Params, l0Params)) {
        return false;
    }

    uint64_t bL1Size = 0;
    Conv3DBackpropInputV2BaseTiling::CalcBL1Size(l1Params, l0Params, bL1Size);
    uint64_t kernelHW = static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw;
    uint64_t coutNum = std::max(l1Params.stepKa * l0Params.baseK / kernelHW, ONE_U64);
    uint64_t a1PixelNum = static_cast<uint64_t>(
                              CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH)) *
                          runInfo_.dedy_w * kernelSplitPara_.curStrideW * coutNum;
    uint64_t aL1Size = a1PixelNum * dtypeByteL0a_ * l1Params.al1Pbuffer;

    uint64_t biasSize = 0;
    uint64_t scaleSize = 0;
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT);
        // biasL1 size 需按 64B 对齐：kernel 侧 InitBiasTque 按 64B 分配（L1→BT DataCopy 按 64B 粒度）。
        biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, BYTE_64);
    }
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin_g * vectorScaleCount;
    }
    return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
}

bool Conv3DDXV2KernelSplitTiling::ShrinkBaseMN(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    uint32_t baseMOri = l0Params.baseM;
    uint32_t baseNOri = l0Params.baseN;
    uint32_t baseMStart = l0Params.baseM;
    uint32_t baseNStart = l0Params.baseN;
    uint32_t minBaseM = std::max(static_cast<uint32_t>(kernelSplitPara_.curWi),
                                 static_cast<uint32_t>(tilingRunInfo_.m0));
    uint64_t baseBL1Size = tilingRunInfo_.lenHkWkC0 * dtypeByteL0b_;
    uint64_t minBL1Size = baseBL1Size * l0Params.baseN;
    uint64_t baseAL1Size = runInfo_.dedy_w * kernelSplitPara_.curStrideW * tilingRunInfo_.k0 * dtypeByteL0a_;
    uint32_t hoSize = 1;
    bool isNstep = (minBL1Size >= platformInfo_.l1_size ||
                    baseBL1Size > baseAL1Size); // 此时L1B所需空间更大，需要先减少L1B大小
    while (baseMStart > minBaseM || baseNStart > static_cast<uint32_t>(tilingRunInfo_.m0)) {
        if (baseMStart > minBaseM && baseMStart > baseNStart && !isNstep) {
            baseMStart = std::max(baseMStart - tilingRunInfo_.m0, static_cast<uint32_t>(tilingRunInfo_.m0));
        } else {
            baseNStart = std::max(baseNStart - tilingRunInfo_.n0, static_cast<uint32_t>(tilingRunInfo_.n0));
        }
        l0Params.baseM = baseMStart;
        l0Params.baseN = baseNStart;
        hoSize = CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH);
        if (baseAL1Size * hoSize + baseBL1Size * l0Params.baseN <= platformInfo_.l1_size) {
            return true;
        }
    }

    l0Params.baseM = baseMOri;
    l0Params.baseN = baseNOri;
    return false;
}

void Conv3DDXV2KernelSplitTiling::ShrinkBaseKForKernelSplit(L1TilingParams& l1Params, L0TilingParams& l0Params,
                                                            uint32_t coutA1, uint32_t coutB1)
{
    uint32_t baseKStart = l0Params.baseK;
    uint64_t minCout1 = coutA1 > coutB1 ? coutB1 : coutA1;

    // 检查当前 baseK 下 cout1*lenHkWkC0 是否对齐，不对齐则需处理
    bool needShrink = (minCout1 * kernelSplitPara_.splitHkWkC0) % baseKStart != 0 ||
                      (minCout1 * kernelSplitPara_.subSplitHkWkC0) % baseKStart != 0;
    // 960 族优先对齐 cout1（保持大 baseK 不浪费 L0 容量）；非 960 走原有缩 baseK 路径
    if (IsSocVersion960() && needShrink && minCout1 > 1) {
        uint64_t alignedMin = minCout1;
        while (alignedMin > 1) {
            alignedMin--;
            if ((alignedMin * kernelSplitPara_.splitHkWkC0) % baseKStart == 0 &&
                (alignedMin * kernelSplitPara_.subSplitHkWkC0) % baseKStart == 0) {
                break;
            }
        }
        // 仅当找到 >1 的对齐解时才缩放 cout1；递减到 1 仍未对齐说明该 baseK 下
        // 无法通过对齐 cout1 满足约束，需回退到缩小 baseK 的路径（否则 baseK 与
        // cout1*splitHkWkC0 不对齐，后续 L1 装载参数非法导致 950 L1 兜底失败）
        if (alignedMin > 1) {
            // 按比例缩放 coutA1/coutB1，保持 AL1/BL1 利用率均衡
            uint32_t ratioA = static_cast<uint32_t>(minCout1 > 0 ? alignedMin * coutA1 / minCout1 : coutA1);
            uint32_t ratioB = static_cast<uint32_t>(minCout1 > 0 ? alignedMin * coutB1 / minCout1 : coutB1);
            coutA1 = (coutA1 == minCout1) ? static_cast<uint32_t>(alignedMin) : ratioA;
            coutB1 = (coutB1 == minCout1) ? static_cast<uint32_t>(alignedMin) : ratioB;
            if (coutA1 < 1) {
                coutA1 = 1;
            }
            if (coutB1 < 1) {
                coutB1 = 1;
            }
            l1Params.stepKa = Ops::Base::CeilDiv(static_cast<uint64_t>(coutA1) * kernelSplitPara_.splitHkWkC0,
                                                 static_cast<uint64_t>(baseKStart));
            l1Params.stepKb = Ops::Base::CeilDiv(static_cast<uint64_t>(coutB1) * kernelSplitPara_.splitHkWkC0,
                                                 static_cast<uint64_t>(baseKStart));
            return;
        }
    }

    // 对齐 cout1 失败时回退：逐步缩小 baseK 直到满足对齐
    while (baseKStart > static_cast<uint32_t>(tilingRunInfo_.k0) &&
           ((minCout1 * kernelSplitPara_.splitHkWkC0) % baseKStart != 0 ||
            (minCout1 * kernelSplitPara_.subSplitHkWkC0) % baseKStart != 0)) {
        baseKStart = std::max(baseKStart - tilingRunInfo_.k0, static_cast<uint32_t>(tilingRunInfo_.k0));
    }

    l0Params.baseK = baseKStart;
    l1Params.stepKa = Ops::Base::CeilDiv(static_cast<uint64_t>(coutA1 * kernelSplitPara_.splitHkWkC0),
                                         static_cast<uint64_t>(l0Params.baseK));
    l1Params.stepKb = Ops::Base::CeilDiv(static_cast<uint64_t>(coutB1 * kernelSplitPara_.splitHkWkC0),
                                         static_cast<uint64_t>(l0Params.baseK));
}

// baseK 放大: 仅当 (a) 内积模板 NO_TILING_HWK/非 C04, (b) 保持 L0 双缓冲, (c) 放大后仍放得进
// L0A/L0B, (d) kValue 能被整除(不产生新的 K 尾块) 时才生效; 否则保持原 baseK。
// 960 族在 k0 的整数倍中从大到小取值, 并要求各子 kernel 的 K 分步都能按完整的 hkwk 装载;
// 其余芯片只取原 baseK 的整数倍。
void Conv3DDXV2KernelSplitTiling::BoostBaseKForKernelSplit(L0TilingParams& l0Params)
{
    if (tilingRunInfo_.tilingHkWkMode != 0U || tilingRunInfo_.enableC04Flag) { // 0 == NO_TILING_HWK
        return;
    }
    if (l0Params.al0Pbuffer != DB_ON || l0Params.bl0Pbuffer != DB_ON) {
        return; // 关闭双缓冲场景不改(会牵动 stepK/流水语义)
    }
    const uint32_t baseKOld = l0Params.baseK;
    if (baseKOld == 0 || tilingRunInfo_.kValue == 0) {
        return;
    }
    const uint32_t k0 = tilingRunInfo_.k0;
    uint32_t maxBaseK = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ /
                        std::max(l0Params.baseM, l0Params.baseN);
    maxBaseK = std::max(maxBaseK / k0, ONE_U32) * k0;
    if (maxBaseK <= baseKOld) {
        return;
    }
    if (IsSocVersion960()) {
        // 各子 kernel 尺寸不一致时 baseK 不必与最大子 kernel 的 K 长度成倍数关系: 只要存在一种每次装载的通道数,
        // 使该通道数乘以最大子 kernel 和最小子 kernel 的 K 长度都能被 baseK 整除, K 分步即可按完整的 hkwk 装载
        // (对齐条件与 ShrinkBaseKForKernelSplit 一致)
        // 该通道数不能超过 L1 实际能装载的通道块数, 否则对齐检查在通道数等于 baseK 时必然通过: A1、B1 各按 L1 的
        // 一半计算, 开启双缓冲时再减半, 且不超过输出的通道块数(与 ShrinkCoutA1B1、UpdateBaseKParams 的取值方式一致)
        const uint64_t baseAl1Size = static_cast<uint64_t>(runInfo_.dedy_w) * kernelSplitPara_.curStrideW *
                                     tilingRunInfo_.k0 * dtypeByteL0a_;
        const uint64_t minAl1Size = baseAl1Size *
                                    CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH);
        const uint64_t minBl1Size = tilingRunInfo_.lenHkWkC0 * dtypeByteL0b_ * l0Params.baseN;
        if (minAl1Size == 0ULL || minBl1Size == 0ULL) {
            return;
        }
        uint64_t maxCout1 = std::min(platformInfo_.l1_size / TWO / minBl1Size,
                                     platformInfo_.l1_size / TWO / minAl1Size);
        maxCout1 = std::min(maxCout1, static_cast<uint64_t>(runInfo_.dedy_cout1_g));
        if (maxCout1 > ONE_U64) {
            maxCout1 /= DB_ON;
        }
        maxCout1 = std::max(maxCout1, ONE_U64);
        for (uint32_t cand = maxBaseK; cand > baseKOld; cand -= k0) {
            if (tilingRunInfo_.kValue % cand != 0ULL) {
                continue;
            }
            if (!CheckL0Size(l0Params.baseM, l0Params.baseN, cand, l0Params.al0Pbuffer)) {
                continue;
            }
            bool alignOk = false;
            for (uint64_t cout1 = 1; cout1 <= std::min<uint64_t>(cand, maxCout1); ++cout1) {
                if ((cout1 * kernelSplitPara_.splitHkWkC0) % cand == 0 &&
                    (cout1 * kernelSplitPara_.subSplitHkWkC0) % cand == 0) {
                    alignOk = true;
                    break;
                }
            }
            if (!alignOk) {
                continue;
            }
            l0Params.baseK = cand;
            OP_LOGD(opName_, "KernelSplit boost baseK: %u -> %u (baseM=%u, baseN=%u, kValue=%lu)", baseKOld,
                    l0Params.baseK, l0Params.baseM, l0Params.baseN, tilingRunInfo_.kValue);
            return;
        }
        return;
    }
    // 只取原 baseK 的整数倍, 且必须整除 kValue(尾块为 0), 同时再过一次 L0 容量校验
    uint32_t cand = (maxBaseK / baseKOld) * baseKOld;
    for (; cand > baseKOld; cand -= baseKOld) {
        if (tilingRunInfo_.kValue % cand != 0ULL) {
            continue;
        }
        if (!CheckL0Size(l0Params.baseM, l0Params.baseN, cand, l0Params.al0Pbuffer)) {
            continue;
        }
        l0Params.baseK = cand;
        OP_LOGD(opName_, "KernelSplit boost baseK: %u -> %u (baseM=%u, baseN=%u, kValue=%lu)", baseKOld, l0Params.baseK,
                l0Params.baseM, l0Params.baseN, tilingRunInfo_.kValue);
        return;
    }
}

constexpr uint32_t BASE_M_SHRINK_DIV = 4; // baseM 候选下界 = master baseM / 4
constexpr uint32_t BASE_M_GROW_MUL = 2;   // baseM 候选上界 = master baseM * 2

// 跑一遍 master 的 K 参数链路(含 Lever A 的 baseK 放大与 L1/L0 合法性兜底), 用于候选评估。
// 全部在传入的(l0/l1/core)副本上操作, 不污染外层状态。
bool Conv3DDXV2KernelSplitTiling::ApplyKernelSplitKParamChain(L0TilingParams& l0Params, L1TilingParams& l1Params,
                                                              CoreTilingParams& coreParams)
{
    kernelSplitTailSafeFailed_ = false; // 候选评估复用 tailSafe 失败标志，每次调用前复位
    SetSingleCoreInfo(coreParams, l0Params);
    if (kernelSplitTailSafeFailed_) {
        return false;
    }
    BoostBaseKForKernelSplit(l0Params); // Lever A
    Conv3DBackpropInputV2BaseTiling::CalStepK(l1Params, l0Params);
    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params);
        if (!IsL1ParamsValid(l1Params, l0Params)) {
            return false;
        }
        SetSingleCoreInfo(coreParams, l0Params);
        if (kernelSplitTailSafeFailed_) {
            return false;
        }
    }
    if (tilingRunInfo_.lenHkWkC0 != kernelSplitPara_.subSplitHkWkC0 && l0Params.baseK != tilingRunInfo_.k0) {
        uint32_t cout1A1 = l1Params.stepKa * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        uint32_t cout1B1 = l1Params.stepKb * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        ShrinkBaseKForKernelSplit(l1Params, l0Params, cout1A1, cout1B1);
    }
    // 关键约束: L0 放得下 + 无 K 尾块(Lever A 的前提) + stepK 非 0
    if (!CheckL0Size(l0Params.baseM, l0Params.baseN, l0Params.baseK, l0Params.al0Pbuffer)) {
        return false;
    }
    // L0C 容量校验(补缺口): 与 SetSingleCoreInfo 的 M 细分分支同口径 —— C 矩阵按 L0C 元素宽
    // (fp32 累加; 取 max(DT_FLOAT, 输出 dtype) 以兼容 8bit 输出) 占 baseM×baseN；
    // cl0Pbuffer 按 UpdateL0CBufferMode 同款规则由 baseM/baseN 推导, 双缓冲时容量需求 ×2。
    const uint32_t l0cByte = std::max(static_cast<uint32_t>(ge::GetSizeByDataType(ge::DT_FLOAT)),
                                      static_cast<uint32_t>(dtypeByteL0c_));
    const uint64_t l0cFrame = static_cast<uint64_t>(l0Params.baseM) * l0Params.baseN * l0cByte;
    const uint32_t l0cPb = (l0cFrame * DB_ON < static_cast<uint64_t>(platformInfo_.l0_c_size) ||
                            (kernelSplitMode_ == KERNEL_SPLIT_HW &&
                             l0cFrame * DB_ON == static_cast<uint64_t>(platformInfo_.l0_c_size))) ?
                               DB_ON :
                               DB_OFF;
    if (l0cFrame * l0cPb > static_cast<uint64_t>(platformInfo_.l0_c_size)) {
        return false;
    }
    if (tilingRunInfo_.kValue % static_cast<uint64_t>(l0Params.baseK) != 0ULL) {
        return false;
    }
    if (l1Params.stepKa == 0 || l1Params.stepKb == 0) {
        return false;
    }
    return true;
}

// 复刻 kernel 侧 CalBasicBlockCnt 的块数/轮数(仅用于挑选 baseM 的代理指标)
bool Conv3DDXV2KernelSplitTiling::CalcKernelSplitBlockAndWave(const L0TilingParams& l0Params,
                                                              const CoreTilingParams& coreParams, uint64_t& blocks,
                                                              uint64_t& waves) const
{
    if (coreParams.singleCoreM == 0 || coreParams.singleCoreCin == 0) {
        return false;
    }
    const uint64_t hi = static_cast<uint64_t>(runInfo_.dedx_h);
    const uint64_t wi = static_cast<uint64_t>(runInfo_.dedx_w);
    uint64_t kSCnt = static_cast<uint64_t>(runInfo_.stride_h);
    uint64_t kSM = 0;
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        kSCnt = 1;
        kSM = Ops::Base::CeilDiv(hi, static_cast<uint64_t>(runInfo_.stride_h)) *
              Ops::Base::CeilDiv(wi, static_cast<uint64_t>(runInfo_.stride_w));
    } else {
        kSM = Ops::Base::CeilDiv(hi, static_cast<uint64_t>(runInfo_.stride_h)) * wi;
    }
    const uint64_t mCnt = Ops::Base::CeilDiv(kSM, coreParams.singleCoreM);
    const uint64_t dinCnt = (coreParams.singleCoreDin > 1) ?
                                Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_d),
                                                   static_cast<uint64_t>(coreParams.singleCoreDin)) :
                                static_cast<uint64_t>(runInfo_.dedx_d);
    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(coreParams.singleCoreCin));
    blocks = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) * dinCnt * mCnt * nCnt *
             kSCnt;
    if (blocks == 0) {
        return false;
    }
    waves = Ops::Base::CeilDiv(blocks, static_cast<uint64_t>(coreNum_));
    return true;
}

// Lever B: baseM 均衡搜索
// 代理目标: 每核工作量 ∝ waves * baseM(每核 M 行数), 越小越好; 平手时取块数更少(更大 baseM, 每 kIdx 开销摊得更好)。
// 只接受"完整链路合法(含 Lever A 的 baseK 放大、L1 兜底、L0/kValue 校验)"的候选, 且必须严格优于 master 选择。
void Conv3DDXV2KernelSplitTiling::BalanceBaseMForKernelSplit(L0TilingParams& l0Params, L1TilingParams& l1Params,
                                                             CoreTilingParams& coreParams)
{
    if (tilingRunInfo_.tilingHkWkMode != 0U || tilingRunInfo_.enableC04Flag) { // 0 == NO_TILING_HWK
        return;
    }
    const L0TilingParams l0Init = l0Params;
    const L1TilingParams l1Init = l1Params;
    const CoreTilingParams coreInit = coreParams;

    // 基准(master)候选
    uint64_t baseBlocks = 0;
    uint64_t baseWaves = 0;
    if (!CalcKernelSplitBlockAndWave(l0Init, coreInit, baseBlocks, baseWaves)) {
        return;
    }
    const uint64_t baseScore = baseWaves * static_cast<uint64_t>(l0Init.baseM);

    const uint32_t m0 = tilingRunInfo_.m0;
    uint64_t kSM = 0;
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        kSM = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_h), static_cast<uint64_t>(runInfo_.stride_h)) *
              Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), static_cast<uint64_t>(runInfo_.stride_w));
    } else {
        kSM = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_h), static_cast<uint64_t>(runInfo_.stride_h)) *
              static_cast<uint64_t>(runInfo_.dedx_w);
    }
    const uint32_t baseMCap = static_cast<uint32_t>(
        std::min<uint64_t>(Ops::Base::CeilAlign(kSM, static_cast<uint64_t>(m0)), static_cast<uint64_t>(MAX_BASE_MN)));

    // 候选 baseM: master 值 + 逐档折半 + 逐档加倍(覆盖"核吃不满"与"waves>=2"两类场景)
    std::vector<uint32_t> cands;
    auto addCand = [m0, baseMCap, &cands](uint64_t v) {
        if (v < m0 || v > baseMCap || (v % m0) != 0) {
            return;
        }
        uint32_t vv = static_cast<uint32_t>(v);
        if (std::find(cands.begin(), cands.end(), vv) == cands.end()) {
            cands.push_back(vv);
        }
    };
    addCand(l0Init.baseM);
    // 在 [baseM/4, baseM*2] ∩ [m0, baseMCap] 内取 m0 的全网格:
    // 下限防止 baseM 过小导致块数爆炸(每块固定 kIdx 开销翻倍), 上限防止 baseM 膨胀浪费;
    // 全网格(而非幂次倍数)是为了覆盖"使 mCnt 跨档"的非幂次 baseM(如 48->64)。
    const uint64_t lo = std::max<uint64_t>(static_cast<uint64_t>(m0),
                                           static_cast<uint64_t>(l0Init.baseM) / BASE_M_SHRINK_DIV);
    const uint64_t hi = std::min<uint64_t>(static_cast<uint64_t>(baseMCap),
                                           static_cast<uint64_t>(l0Init.baseM) * BASE_M_GROW_MUL);
    for (uint64_t v = (lo / m0) * m0; v <= hi; v += m0) {
        addCand(v);
    }

    // 择优(字典序, 实测驱动): ①waves 更小 ②每核 M 行数 waves*baseM 更小 ③块数更少(每块固定开销摊得更好)。
    // waves 优先是因为 KS 模板每核开销 ≈ waves × (α·baseM + β·kIdxPerBlock), 而 β 项(每 kIdx 固定 scalar)
    // 与 baseM 无关, 少一轮就少一整套 kIdx; 实测 ks_hw_bf16_big waves 2→1 得到 1.38×(kIter 同时 8→4)。
    uint64_t bestScore = baseScore;
    uint32_t bestBaseM = l0Init.baseM;
    uint64_t bestBlocks = baseBlocks;
    uint64_t bestWaves = baseWaves;
    for (const uint32_t candM : cands) {
        L0TilingParams l0 = l0Init;
        L1TilingParams l1 = l1Init;
        CoreTilingParams core = coreInit;
        l0.baseM = candM;
        // M 在 KS 模板里按 wiUsed = AlignUp(wi, strideW) 的行宽排布(见 CalcCutInWIndex 的 wiUsed/baseUseM 语义);
        // baseM 不是行宽整数倍时最后一个 M 行残缺, cube/搬运效率下降 —— 实测 dx33(wi=124) baseM 496→592
        // 反而慢到 0.74x, 故候选必须与行宽对齐(master 既有值不受此约束, 只在候选择优时生效)。
        const uint64_t wiUsed = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_w),
                                                     static_cast<uint64_t>(runInfo_.stride_w));
        if (wiUsed > 0 && (static_cast<uint64_t>(candM) % wiUsed) != 0ULL) {
            continue;
        }
        if (!ApplyKernelSplitKParamChain(l0, l1, core)) {
            OP_LOGD(opName_, "KernelSplit baseM balance: cand baseM=%u rejected by chain check", candM);
            continue;
        }
        uint64_t blocks = 0;
        uint64_t waves = 0;
        if (!CalcKernelSplitBlockAndWave(l0, core, blocks, waves)) {
            continue;
        }
        // 显式守住的语义约束: baseM 不超过核内 M 上界, 且 M 尾块逻辑(kSM%baseM)可用
        if (l0.baseM > core.singleCoreM) {
            continue;
        }
        const uint64_t score = waves * static_cast<uint64_t>(l0.baseM);
        OP_LOGD(opName_, "KernelSplit baseM balance: cand baseM=%u -> baseM=%u baseK=%u blocks=%lu waves=%lu score=%lu",
                candM, l0.baseM, l0.baseK, blocks, waves, score);
        const bool better = (waves < bestWaves) ||
                            (waves == bestWaves && (score < bestScore || (score == bestScore && blocks < bestBlocks)));
        if (better) {
            bestScore = score;
            bestBaseM = candM;
            bestBlocks = blocks;
            bestWaves = waves;
        }
    }

    const bool masterBetter = (bestWaves < baseWaves) || (bestWaves == baseWaves && bestScore < baseScore);
    if (bestBaseM != l0Init.baseM && masterBetter) {
        l0Params.baseM = bestBaseM;
        SetSingleCoreInfo(coreParams, l0Params);
        // baseM/baseN 变了要复核 L0C 乒乓预算: 候选链里推导的 l0cPb 只用于准入、不落参,
        // 否则 cl0Pbuffer 可能仍是旧(更小) baseM 判出的 DB_ON, 而新 baseM 下 ×2 已超 L0C
        // (kernel 侧按 TOTAL_L0C_SIZE>>1 建 ping/pong 帧, 超订会静默越界)。
        // 只做"安全降级"(DB_ON -> DB_OFF), 不主动把 DB_OFF 抬成 DB_ON, 以免改变既有合法路径的行为。
        if (static_cast<uint64_t>(l0Params.baseM) * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON >
            static_cast<uint64_t>(platformInfo_.l0_c_size)) {
            l0Params.cl0Pbuffer = DB_OFF;
        }
        OP_LOGD(opName_,
                "KernelSplit baseM balance applied: baseM %u -> %u (blocks %lu->%lu, waves %lu->%lu, score %lu->%lu)",
                l0Init.baseM, bestBaseM, baseBlocks, bestBlocks, baseWaves, bestWaves, baseScore, bestScore);
    } else {
        OP_LOGD(opName_, "KernelSplit baseM balance keep master: baseM=%u blocks=%lu waves=%lu score=%lu", l0Init.baseM,
                baseBlocks, baseWaves, baseScore);
    }
}

void Conv3DDXV2KernelSplitTiling::UpdateBaseKParams(L1TilingParams& l1Params, L0TilingParams& l0Params, uint32_t coutA1,
                                                    uint32_t coutB1)
{
    if (coutA1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        coutA1 = runInfo_.dedy_cout1_g;
    }
    if (coutA1 > ONE_U32) {
        coutA1 /= DB_ON;
        l1Params.al1Pbuffer = DB_ON;
    }

    if (coutB1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        coutB1 = runInfo_.dedy_cout1_g;
    }
    if (coutB1 > ONE_U32) {
        coutB1 /= DB_ON;
        l1Params.bl1Pbuffer = DB_ON;
    }
    AlignCout1(coutA1, coutB1, false);

    uint32_t l0MaxKNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ /
                         std::max(l0Params.baseM, l0Params.baseN);
    l0Params.baseK = std::min(
        static_cast<uint64_t>(std::max(l0MaxKNum / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0),
        tilingRunInfo_.kValue);
    ShrinkBaseKForKernelSplit(l1Params, l0Params, coutA1, coutB1);
}

void Conv3DDXV2KernelSplitTiling::ShrinkCoutA1B1(L1TilingParams& l1Params, L0TilingParams& l0Params,
                                                 const uint64_t minAl1Size, const uint64_t minBl1Size)
{
    if (minAl1Size + minBl1Size > platformInfo_.l1_size) {
        return; // 找不到需要的baseM baseN, shape太大，直接返回
    }

    uint32_t coutA1 = ONE_U32;
    uint32_t coutB1 = ONE_U32;
    bool isKbstep = (minBl1Size >= minAl1Size); // 此时L1B所需空间更大，需要先减少L1B大小
    if (isKbstep) {
        coutB1 = std::max(platformInfo_.l1_size / TWO / minBl1Size, ONE_U64);
        coutA1 = std::max((platformInfo_.l1_size - coutB1 * minBl1Size) / minAl1Size, ONE_U64);
    } else {
        coutA1 = std::max(platformInfo_.l1_size / TWO / minAl1Size, ONE_U64);
        coutB1 = std::max((platformInfo_.l1_size - coutA1 * minAl1Size) / minBl1Size, ONE_U64);
    }
    l1Params.al1Pbuffer = DB_OFF;
    l1Params.bl1Pbuffer = DB_OFF;

    while (coutA1 * minAl1Size + coutB1 * minBl1Size > platformInfo_.l1_size) { // coutA1 B1=1时，一定可以满足条件
        if (isKbstep && coutB1 > ONE_U32) {
            coutB1--;
        } else if (coutA1 > ONE_U32) {
            coutA1--;
        }
    }

    if (coutB1 == ONE_U32 && isKbstep) {
        coutA1 = (platformInfo_.l1_size - minBl1Size) / minAl1Size;
    } else if (coutA1 == ONE_U32 && !isKbstep) {
        coutB1 = (platformInfo_.l1_size - minAl1Size) / minBl1Size;
    }
    UpdateBaseKParams(l1Params, l0Params, coutA1, coutB1);
}

void Conv3DDXV2KernelSplitTiling::LegalProtection(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    /* 1.如果超L1 Size 先关闭L1A L1B db, 确定当前coutA1 coutB1，A B矩阵最小值大小减小coutA1和coutB1，看是否可以放的下
     * 2.若合法，则基于计算的coutA1 coutB1确定baseK以及L1A L1B DB及新的stepka stepkb
     * 3.仍超L1 Size，根据 A B矩阵最小值大小减小baseM 或者BaseN
     * 4.合法后，基于计算的coutA1 coutB1确定baseK以及L1A L1B DB及新的stepka stepkb（baseM baseN减完后看能否回调coutA1
     * coutB1） 5.入口条件处已保证kenrel拆分一定可以满足L1合法条件，因此上述3个条件执行万一定可以找到使得L1 Size合法
     */
    uint64_t baseAl1Size = static_cast<uint64_t>(runInfo_.dedy_w) * kernelSplitPara_.curStrideW * tilingRunInfo_.k0 *
                           dtypeByteL0a_;
    uint64_t minAl1Size = baseAl1Size * CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH);
    uint64_t baseBl1Size = tilingRunInfo_.lenHkWkC0 * dtypeByteL0b_;
    uint64_t minBl1Size = baseBl1Size * l0Params.baseN;
    if (minAl1Size + minBl1Size > platformInfo_.l1_size) {
        // 当cout1最小时仍不满足要求，先减小baseM baseN，使cout1为1时L1Size合法
        if (ShrinkBaseMN(l1Params, l0Params)) {
            CalStepK(l1Params, l0Params); // 确定新的baseM baseN后，重新计算stepk
            if (l0Params.baseM * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON <=
                platformInfo_.l0_c_size) {
                l0Params.cl0Pbuffer = DB_ON;
            } else {
                l0Params.cl0Pbuffer = DB_OFF;
            }
            if (IsL1ParamsValid(l1Params, l0Params)) {
                return;
            }
        }
        minAl1Size = baseAl1Size * CalFmapHForKernelSplit(l0Params.baseM, kernelSplitPara_.isKernelSplitOnlyH);
        minBl1Size = baseBl1Size * l0Params.baseN;
    }

    // 进入此函数，baseM 和baseN不会再改变，仅改变baseK和stepka,stepkb
    ShrinkCoutA1B1(l1Params, l0Params, minAl1Size, minBl1Size);
}

void Conv3DDXV2KernelSplitTiling::SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    // 内积模板不切K，stepM和stepN固定为1
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreCout = runInfo_.dedy_cout_g;

    uint32_t kernelDHW = static_cast<uint32_t>(runInfo_.kernel_d) * kernelSplitPara_.maxSplitKh *
                         kernelSplitPara_.maxSplitKw;
    uint64_t kSCnt = kernelSplitPara_.isKernelSplitOnlyH ? static_cast<uint64_t>(runInfo_.stride_h) :
                                                           1; // kernel拆分H循环
    if (kernelSplitPara_.isKernelSplitOnlyH) {
        Conv3DBackpropInputV2BaseTiling::SetSingleCoreInfoCore(coreParams, l0Params, kernelSplitPara_.splitHiWi,
                                                               kernelDHW, kSCnt);
    } else {
        uint64_t groupCnt = static_cast<uint64_t>(runInfo_.real_g);
        uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
        uint64_t mCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(l0Params.baseM));
        uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
        uint64_t totalCnt = batchDepth * groupCnt * mCnt * nCnt;
        uint32_t splitWi = Ops::Base::CeilDiv(runInfo_.dedx_w, runInfo_.stride_w);

        // KernelSplit(SPLIT_HW) 下 cube 侧总块数不足核数时, 核间并行度不足导致 cube 利用率≈块数/核数较低。
        // 通过细分 M 基本块提升并行度: baseM 按 splitWi 与 m0 的公倍数(LCM)缩小, 保证子窗输出重排完整。
        // 仅命中 totalCnt<coreNum 的用例, 分核充分的场景不进入, 不改变其它用例行为。
        // 仅当cube侧是真正瓶颈(核间并行度不足)时才扩核。1x1 kernel无vector transpose必然安全;
        // kernel>1且cout较大(如1280)时走vector/workspace路径,扩核收益被AIV掩盖且会扰动tiling, 不处理。
        // 该策略基于独立(非耦合)arch35平台实测调参; 耦合(fuse)平台分核极小时下方已有独立的 baseM 回缩逻辑,
        // 为避免两套策略叠加扰动tiling, 此处仅对非耦合平台生效, 其余芯片版本经实测后再放开。
        // 准入收紧: 原提交同时按 n0 细分 baseN(产生 nCnt>1 的 N 分块形态), 但 SPLIT_HW 模板 kernel 侧
        // 尚未完成 nCnt>1 的正确性适配(输出通道后段 n 块计算错误), 故此处仅保留安全的 M 方向细分,
        // 不再缩小 baseN, 保持 nCnt==1 旧形态以确保正确性。
        // 准入收紧: batch×D×G 已提供足够并行度时不做 M 细分。比较的是 batchDepth*groupCnt
        // (batchDepth=batch_n*d、groupCnt=real_g), 达到或超过 KERNEL_SPLIT_M_SPLIT_BATCH_GROUP_LIMIT 即跳过。
        // batchDepth*groupCnt 较大时目标块数 targetMNCnt=ceil(coreNum/(batchDepth*groupCnt)) 很小, 循环会把 baseM
        // 压得过低, 块数成倍膨胀且每块开销上升, 反而劣化; 仅在 batchDepth*groupCnt 不足以填满核时(小 batch 场景)
        // 保留原细分收益。
        if (!IsSocVersionFuse(context_) && kernelSplitMode_ == KERNEL_SPLIT_HW &&
            batchDepth * groupCnt < KERNEL_SPLIT_M_SPLIT_BATCH_GROUP_LIMIT &&
            totalCnt < static_cast<uint64_t>(coreNum_) && runInfo_.dedx_w > 0 && runInfo_.stride_w > 0 &&
            (kernelSplitPara_.maxSplitKw == 1U || runInfo_.dedy_cout_g <= BASIC_BLOCK_SIZE_512)) {
            const uint64_t targetMNCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(coreNum_), batchDepth * groupCnt);
            const uint32_t m0 = static_cast<uint32_t>(tilingRunInfo_.m0);
            // 记录细分前基准, 用于下方最慢核负载校验与回退
            const uint32_t origBaseM = l0Params.baseM;
            const uint64_t origMCnt = mCnt;
            // M方向: 保证 baseM 同时是 splitWi 与 m0 的倍数, 以 LCM 为步进递减(仅当 baseM 有下调空间, 绝不增大 baseM)
            const uint32_t stepM = static_cast<uint32_t>(
                MathUtil::Lcm(static_cast<int32_t>(splitWi), static_cast<int32_t>(m0)));
            if (l0Params.baseM > stepM) {
                uint32_t alignedBaseM = static_cast<uint32_t>((l0Params.baseM / stepM) * stepM);
                alignedBaseM = std::max(alignedBaseM, stepM);
                l0Params.baseM = alignedBaseM;
                mCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(l0Params.baseM));
                while (mCnt * nCnt < targetMNCnt && l0Params.baseM > stepM) {
                    l0Params.baseM -= stepM;
                    mCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(l0Params.baseM));
                }
                totalCnt = batchDepth * groupCnt * mCnt * nCnt;
            }

            // 仅按块数凑足核数可能使最慢核分到「整块+尾块」, M 负载反而升高(如 splitHiWi=208 细分后
            // 最忙核由 1 个 208 块变为 2 个 192 块)。以「每核最多分到的块数 × baseM」作为最慢核 M 负载
            // 上界, 细分后上界超过细分前即回退, 保证不劣化最慢核。
            const uint64_t coreU = static_cast<uint64_t>(coreNum_);
            const uint64_t worstMCntBefore = Ops::Base::CeilDiv(batchDepth * groupCnt * origMCnt * nCnt, coreU);
            const uint64_t worstMCntAfter = Ops::Base::CeilDiv(totalCnt, coreU);
            if (worstMCntAfter * static_cast<uint64_t>(l0Params.baseM) >
                worstMCntBefore * static_cast<uint64_t>(origBaseM)) {
                l0Params.baseM = origBaseM;
                mCnt = origMCnt;
                totalCnt = batchDepth * groupCnt * mCnt * nCnt;
            }
        }

        if ((totalCnt <= static_cast<uint64_t>(coreNum_)) || nCnt % coreNum_ == 0U || coreNum_ % nCnt == 0U ||
            (kernelDHW == 1 && l0Params.baseN > BASIC_BLOCK_SIZE_256) ||
            (kernelDHW > 1 && l0Params.baseN > BASIC_BLOCK_SIZE_128)) {
            l0Params.baseN = Ops::Base::CeilAlign(tilingRunInfo_.nValue / nCnt,
                                                  static_cast<uint64_t>(tilingRunInfo_.n0));
        }
        coreParams.singleCoreCin = l0Params.baseN;

        if (IsSocVersionFuse(context_) && totalCnt <= static_cast<uint64_t>(coreNum_) / TWO) {
            // 耦合架构下，分核非常小时调整baseM大小
            l0Params.baseM = std::min(BASIC_BLOCK_SIZE_128, l0Params.baseM);
            mCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, static_cast<uint64_t>(l0Params.baseM));
            totalCnt = batchDepth * mCnt * nCnt;
        }
        coreParams.singleCoreM = l0Params.baseM;
        if (totalCnt <= static_cast<uint64_t>(coreNum_)) {
            // 未分满核：优先向下对齐 singleCoreM（按 splitWi）以切出更多核参与计算；
            // 若向下对齐后 totalCnt 超过 coreNum_（轮次由 1 增为 2），则改为在合法范围内向上对齐。
            // kernel侧RecalcBaseUseMForKernelSplit：hi不对齐strideH时，M分块起点(含块内baseM细份起点)
            // >= (hi/strideH)*splitWi 的分块会走needComputeFlag_=false跳过路径，
            // 候选singleCoreM须保证所有M分块起点均落入sh=1子kernel网格内
            // kernel侧RecalcBaseUseMForKernelSplit仅在strideH>=1且hi不对齐strideH时存在sh=0/sh=1子kernel拆分；
            // strideH==0(如UT直填runInfo未初始化)时无该场景，令subKernelM=splitHiWi直接短路为安全，避免除零。
            uint64_t subKernelM = (runInfo_.stride_h > 0) ?
                                      static_cast<uint64_t>(runInfo_.dedx_h) / runInfo_.stride_h * splitWi :
                                      kernelSplitPara_.splitHiWi;
            auto kernelSplitTailSafe = [&](uint64_t candScM) -> bool {
                if (subKernelM >= kernelSplitPara_.splitHiWi) {
                    return true;
                }
                // estBaseM 须与 kernel 侧最终下发的 baseM 一致，避免块内细份步长偏大导致漏扫落在
                // subKernelM 及以外的起点。candScM < baseM 时最终 baseM = CeilAlign(candScM, m0)；
                // candScM >= baseM 且 singleCoreM > baseM 时，若 L0 容量不满足，baseM 会按
                // FloorAlign(baseM, m0) 缩小，故此处取该向下对齐值作为保守下界（与下方 downBaseM
                // 分支同规则；baseM 已 m0 对齐时结果不变）。
                uint64_t estBaseM;
                if (candScM < static_cast<uint64_t>(l0Params.baseM)) {
                    estBaseM = Ops::Base::CeilAlign(candScM, static_cast<uint64_t>(tilingRunInfo_.m0));
                } else {
                    uint64_t downBaseM = Ops::Base::FloorAlign(static_cast<uint64_t>(l0Params.baseM),
                                                               static_cast<uint64_t>(tilingRunInfo_.m0));
                    estBaseM = (downBaseM > 0) ? downBaseM : static_cast<uint64_t>(l0Params.baseM);
                }
                uint64_t candCnt = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, candScM);
                for (uint64_t blockIdx = 0; blockIdx < candCnt; blockIdx++) {
                    uint64_t blockStart = blockIdx * candScM;
                    uint64_t mCoreUse = (blockIdx + 1 == candCnt) ? kernelSplitPara_.splitHiWi - blockStart : candScM;
                    uint64_t mIter = Ops::Base::CeilDiv(mCoreUse, estBaseM);
                    for (uint64_t tileIdx = 0; tileIdx < mIter; tileIdx++) {
                        if (blockStart + tileIdx * estBaseM >= subKernelM) {
                            return false;
                        }
                    }
                }
                return true;
            };
            uint64_t origSingleCoreM = Ops::Base::CeilAlign(kernelSplitPara_.splitHiWi / mCnt,
                                                            static_cast<uint64_t>(splitWi));
            // 向下对齐候选：以未向上对齐的原始商为基准按 splitWi 向下对齐，
            // 才能真正缩小跨度切出更多核参与计算（对已对齐值再向下取整恒等于原值）
            uint64_t downBySplitWi = std::max((kernelSplitPara_.splitHiWi / mCnt) / splitWi, ONE_U64) * splitWi;
            // 评估向下对齐后的分核数：若仍 <= coreNum_ 则采用（切出更多核参与计算）
            uint64_t batchDepthDn = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
            uint64_t nCntDn = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
            uint64_t mCntDn = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, downBySplitWi);
            uint64_t totalCntDn = batchDepthDn * groupCnt * mCntDn * nCntDn;
            bool downAlignFeasible = (totalCntDn <= static_cast<uint64_t>(coreNum_)) &&
                                     kernelSplitTailSafe(downBySplitWi);
            if (downAlignFeasible) {
                coreParams.singleCoreM = downBySplitWi;
            } else {
                // 向下对齐导致轮次增加（1轮变2轮）：改为在合法范围内向上对齐。
                // 以 origSingleCoreM 为基准，按 splitWi 递增寻找 > origSingleCoreM 且 <= splitHiWi 的最小值，
                // 要求该值对应的 totalCnt 仍 <= coreNum_（保持 1 轮）。
                uint64_t splitHiWi = kernelSplitPara_.splitHiWi;
                uint64_t bestUp = origSingleCoreM;
                for (uint64_t upCandidate = origSingleCoreM + splitWi; upCandidate <= splitHiWi;
                     upCandidate += splitWi) {
                    uint64_t mCntUp = Ops::Base::CeilDiv(splitHiWi, upCandidate);
                    uint64_t totalCntUp = batchDepthDn * groupCnt * mCntUp * nCntDn;
                    if (totalCntUp > static_cast<uint64_t>(coreNum_) || !kernelSplitTailSafe(upCandidate)) {
                        continue;
                    }
                    bestUp = upCandidate;
                    break;
                }
                // 兜底：向上搜索未找到安全候选时沿用 origSingleCoreM，但该值本身也可能使末块起点越界，
                // 故再按 splitWi 向下收缩直至安全或收缩到 splitWi 下限；下限仍不安全时（estBaseM<=splitWi
                // 且 hi 不对齐 strideH 时不存在安全候选）属 kernel 侧跳过路径缺陷，host 侧无法再规避，
                // 置位失败标志交由 DoLibApiTiling 返回失败，避免静默下发越界 singleCoreM 产生精度缺陷。
                while (bestUp > splitWi && !kernelSplitTailSafe(bestUp)) {
                    bestUp -= splitWi;
                }
                if (!kernelSplitTailSafe(bestUp)) {
                    kernelSplitTailSafeFailed_ = true;
                    CUBE_INNER_ERR_REPORT(
                        context_->GetNodeName(),
                        "KernelSplit tailSafe fallback: no safe singleCoreM (subKernelM=%lu splitHiWi=%lu "
                        "baseM=%u splitWi=%u singleCoreM=%lu)",
                        subKernelM, kernelSplitPara_.splitHiWi, l0Params.baseM, splitWi, bestUp);
                }
                coreParams.singleCoreM = bestUp;
            }
            // singleCoreM > baseM 时尝试把 baseM 按 m0 向上对齐到 singleCoreM；
            // 若向上对齐后超出 L0A/L0B 或 L1 容量，则优先把 singleCoreM 按 splitWi 向下对齐一步（与上方
            // “切出更多核参与计算”的意图一致），但要求 candBaseM = CeilAlign(shrunkScM, m0) 不超过原 baseM
            // （原 baseM 已通过上游容量校验，保证不超容量），且分核数不超过 coreNum（不增加轮次）；
            // 不满足时兜底：singleCoreM 保持不变（保持分核决策），baseM 回退为 ≤ 原 baseM 的最大 m0 倍数
            // （原 baseM < m0 时保留原值）。
            if (coreParams.singleCoreM > l0Params.baseM) {
                uint32_t alignedBaseM = static_cast<uint32_t>(
                    Ops::Base::CeilAlign(coreParams.singleCoreM, static_cast<uint64_t>(tilingRunInfo_.m0)));
                // L0 容量检查：baseM 增大后是否仍可放下（沿用现有 CheckL0Size，pb 取 al0Pbuffer）
                bool l0Fit = CheckL0Size(alignedBaseM, l0Params.baseN, l0Params.baseK, l0Params.al0Pbuffer);
                // L0C 容量检查：C 矩阵按 fp32 累加占用 baseM×baseN×4B，CheckL0Size 不含此项
                bool l0cFit = static_cast<uint64_t>(alignedBaseM) * l0Params.baseN *
                                  ge::GetSizeByDataType(ge::DT_FLOAT) <=
                              platformInfo_.l0_c_size;
                // L1 容量检查：用满足 hkwk 周期对齐的最小 stepK 单缓冲配置构造临时参数，调用 IsL1ParamsValid。
                // stepK=1 在 baseK%lenHkWkC0!=0（kernel>stride 场景）时会被 IsHkWkAligned 对齐门禁误拒，
                // 取 lenHkWkC0/gcd(baseK, lenHkWkC0) 作为最小合法装载步长
                L1TilingParams tmpL1Params;
                uint32_t minAlignedStepK = static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0) /
                                           std::gcd(l0Params.baseK, static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0));
                tmpL1Params.stepKa = minAlignedStepK;
                tmpL1Params.stepKb = minAlignedStepK;
                L0TilingParams tmpL0Params = l0Params;
                tmpL0Params.baseM = alignedBaseM;
                bool l1Fit = IsL1ParamsValid(tmpL1Params, tmpL0Params);
                if (l0Fit && l0cFit && l1Fit) {
                    l0Params.baseM = alignedBaseM;
                } else {
                    uint64_t shrunkScM = std::max(coreParams.singleCoreM / splitWi - ONE_U64, ONE_U64) * splitWi;
                    uint32_t candBaseM = static_cast<uint32_t>(
                        Ops::Base::CeilAlign(shrunkScM, static_cast<uint64_t>(tilingRunInfo_.m0)));
                    uint64_t mCntCand = Ops::Base::CeilDiv(kernelSplitPara_.splitHiWi, shrunkScM);
                    uint64_t totalCntCand = batchDepthDn * groupCnt * mCntCand * nCntDn;
                    // shrunkScM 是 singleCoreM 向下收缩一步的候选（更小分块、更多核），同样可能使末块
                    // 起点落在 sh=1 子 kernel 网格外触发 kernel 侧跳过路径，故复用 kernelSplitTailSafe 校验。
                    if (shrunkScM < coreParams.singleCoreM && candBaseM <= l0Params.baseM &&
                        totalCntCand <= static_cast<uint64_t>(coreNum_) && kernelSplitTailSafe(shrunkScM)) {
                        coreParams.singleCoreM = shrunkScM;
                        l0Params.baseM = candBaseM;
                    } else {
                        uint32_t downBaseM = static_cast<uint32_t>(Ops::Base::FloorAlign(
                            static_cast<uint64_t>(l0Params.baseM), static_cast<uint64_t>(tilingRunInfo_.m0)));
                        if (downBaseM > 0) {
                            l0Params.baseM = downBaseM;
                        }
                    }
                }
            }
        } else {
            coreParams.singleCoreM = std::max(coreParams.singleCoreM / splitWi, ONE_U64) * splitWi;
        }

        if (coreParams.singleCoreM < l0Params.baseM) {
            l0Params.baseM = Ops::Base::CeilAlign(coreParams.singleCoreM, static_cast<uint64_t>(tilingRunInfo_.m0));
        }
    }
}

bool Conv3DDXV2KernelSplitTiling::GetTilingFromRepo()
{
    std::shared_ptr<tuningtiling::TuningTilingDef> tuningTiling = Conv3DDXV2KernelSplitTiling::GetKnowledgeTiling();
    if (tuningTiling == nullptr) {
        return false;
    }

    auto tunerTiling = std::static_pointer_cast<tuningtiling::Conv3DBackpropInputTunerTiling>(tuningTiling);
    if (tunerTiling == nullptr) {
        return false;
    }

    Conv3DDXV2KernelSplitTiling::TranslateRunInfoData();
    Conv3DDXV2KernelSplitTiling::TranslateTilingData(tunerTiling);
    Conv3DDXV2KernelSplitTiling::TranslateTilingRunInfo(tunerTiling);
    if (tilingData_.get_enlarge() == 1) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
    return true;
}

void Conv3DDXV2KernelSplitTiling::TranslateTilingRunInfo(
    std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling)
{
    loadB1Condition_ = tunerTiling->loadB1Condition;
    loadB2Condition_ = tunerTiling->loadB2Condition;
    kernelSplitMode_ = tunerTiling->kernelSplitMode;
    usrSpaceSize = tunerTiling->usrSpaceSize;
    tilingRunInfo_.enableC04Flag = tunerTiling->enableC04Flag;
    tilingRunInfo_.enableFullLoadTiling = tunerTiling->enableFullLoadTiling;
    tilingRunInfo_.enableVecTransFlag = tunerTiling->enableVecTransFlag;
    tilingRunInfo_.enableSplitKernelFlag = tunerTiling->enableSplitKernelFlag;
    tilingRunInfo_.tilingHkWkMode = tunerTiling->tilingHkWkMode;
    kSCoutFullLoad_ = tunerTiling->kSCoutFullLoad;
}

void Conv3DDXV2KernelSplitTiling::PrintTilingRunInfo()
{
    std::stringstream ss;
    ss << "enableC04Flag: " << tilingRunInfo_.enableC04Flag
       << " enableFullLoadTiling: " << tilingRunInfo_.enableFullLoadTiling
       << " enableVecTransFlag: " << tilingRunInfo_.enableVecTransFlag
       << " enableSplitKernelFlag: " << tilingRunInfo_.enableSplitKernelFlag
       << " tilingHkWkMode: " << static_cast<uint32_t>(tilingRunInfo_.tilingHkWkMode);
    OP_LOGD(opName_, "TilingRunInfo: %s", ss.str().c_str());
}

void Conv3DDXV2KernelSplitTiling::PrintTilingSummary()
{
    PrintRunInfoData();
    Conv3DDXV2KernelSplitTiling::PrintTilingRunInfo();
    PrintTilingData();
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2KernelSplitTiling, 98);

} // namespace Conv
} // namespace NN
} // namespace Ops
