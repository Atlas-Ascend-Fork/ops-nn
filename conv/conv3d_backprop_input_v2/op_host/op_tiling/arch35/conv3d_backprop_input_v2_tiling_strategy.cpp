/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_tiling_strategy.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_tiling_base.h"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include <platform/platform_infos_def.h>
#include "op_common/op_host/util/platform_util.h"

namespace {

// 平台信息缺少核数或带宽参数时的默认值, 取 960 族 64 核的规格: 每核每周期 HBM 65 字节、L2 122 字节
// (1.8GHz 下为 7.5TB/s、14TB/s)
constexpr double DEFAULT_AI_CORE_CNT = 64;
constexpr double DEFAULT_DDR_BYTES_PER_CYCLE = 65;
constexpr double DEFAULT_L2_BYTES_PER_CYCLE = 122;
constexpr uint64_t VEC_TRANS_CIN_FULL_CORE_NUM = 10;
constexpr uint64_t VEC_TRANS_METRIC_THRESHOLD = 131072;
constexpr uint64_t VEC_TRANS_BASEK_8_MAX_BASEN = 320;
constexpr uint64_t VEC_TRANS_BASEK_8 = 8;
constexpr uint64_t VEC_TRANS_HKWK_MAX_WITH_DK1 = 4;
constexpr uint64_t MAX_UINT16 = 65535;
constexpr uint32_t USE_UB_SIZE = 32 * 1024;
constexpr uint32_t NO_SPLIT_KERNEL = 0;
constexpr uint64_t SMALL_BLOCK_SIZE_LIMIT = static_cast<int64_t>(256 * 256); // 最优基本块限制
constexpr uint64_t BIG_BLOCK_SIZE_LIMIT = static_cast<int64_t>(2 * 256 * 256);
constexpr uint8_t KERNEL_SPLIT_HW = 1;
constexpr uint8_t KERNEL_SPLIT_H = 2;
// localW g1 分支：提供者每 n 块重扫一次 A1 窗口，大 cin
// shape 需要较小的 n 块数，或足够宽的 W 来摊销重载开销（每轮重扫
// 对应两个 baseM 块的 W）。
constexpr uint32_t LOCAL_W_G1_MAX_N_BLOCK = 6;
constexpr uint32_t LOCAL_W_G1_MAX_N_BLOCK_WIDE = 48;
constexpr int32_t LOCAL_W_G1_WIDE_MIN_W = 2 * 1024;
constexpr uint32_t LOCAL_W_BASE_N_CAP = 128;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

// ============================== 六、L1 装载策略(stepKa/stepKb/双缓冲) ==============================
bool Conv3DBackpropInputV2BaseTiling::InitL1Params(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    l1Params.iterateOrder = 1U; // 默认orderN, 暂无左矩阵全载逻辑
    return UpdateIsBiasFullLoad(l1Params, l0Params);
}

bool Conv3DBackpropInputV2BaseTiling::UpdateIsBiasFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                     ge::GetSizeByDataType(ge::DT_INT32) :
                                     ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t biasSize = l0Params.baseN * dtypeByteBtBuffer;
    if (biasSize > BT_BUFFER_SIZE) {
        l1Params.isBiasFullLoad = 0U;
        OP_LOGD(opName_, "biasSize: %lu bytes, BT_BUFFER_SIZE: %lu bytes, isBiasFullLoad: false", biasSize,
                BT_BUFFER_SIZE);
        if (hasBiasFlag_ && IsArchAfter35(context_)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName_, "bias", std::to_string(biasSize).c_str(),
                ("The bias size[" + std::to_string(biasSize) + "] exceeds the BT buffer limit[" +
                 std::to_string(BT_BUFFER_SIZE) + "] and is not supported.")
                    .c_str());
            return false;
        }
    } else {
        l1Params.isBiasFullLoad = 1U;
        OP_LOGD(opName_, "biasSize: %lu bytes, BT_BUFFER_SIZE: %lu bytes, isBiasFullLoad: true", biasSize,
                BT_BUFFER_SIZE);
    }
    return true;
}

static inline uint32_t GetMaxDivisor(uint32_t a, uint32_t b, uint32_t step)
{
    while (b >= step) {
        if (a % b == 0U) {
            return b;
        }
        b -= step;
    }
    return 0;
}

void Conv3DBackpropInputV2BaseTiling::AlignCout1(uint32_t& cout1A, uint32_t& cout1B, bool adaptFP32)
{
    if (cout1A == cout1B) {
        return;
    } else if (cout1B > cout1A) {
        cout1A = GetMaxDivisor(cout1B, cout1A, ONE_U32);
        return;
    }

    if (!adaptFP32) {
        cout1B = GetMaxDivisor(cout1A, cout1B, ONE_U32);
        return;
    }

    uint32_t tempCout1A = cout1A;
    while (tempCout1A % cout1B > 0U) {
        tempCout1A--;
    }
    uint64_t cout1AB = static_cast<uint64_t>(tempCout1A) * cout1B;
    uint32_t step = BLOCK_CUBE / tilingRunInfo_.k0;
    uint32_t tempCout1B = GetMaxDivisor(cout1A, cout1B, step);
    if (tempCout1B == 0U) {
        cout1A = tempCout1A;
        return;
    }

    uint64_t cout1ABSmallerB = static_cast<uint64_t>(tempCout1B) * cout1A;
    if (cout1ABSmallerB > cout1AB) {
        cout1B = tempCout1B;
    } else {
        cout1A = tempCout1A;
    }
}

void Conv3DBackpropInputV2BaseTiling::EqualL1MatchStepMNKCore(L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                                              uint64_t curHiWiSize, bool isNeedShrinkStepKa)
{
    uint64_t baseNHkWkC0Size = tilingRunInfo_.lenHkWkC0 * l0Params.baseN * dtypeByteL0b_;
    uint64_t l1BSize = platformInfo_.l1_size / TWO / l1Params.bl1Pbuffer;
    uint64_t l1ASize = platformInfo_.l1_size / TWO / l1Params.al1Pbuffer;

    // fp32场景下Cout0为16，c0为8，而tiling中的Cout1是以C0对其，因此需保证加载的cout1要为2的倍数
    uint32_t cout1B1 = std::max(ONE_U64, l1BSize / baseNHkWkC0Size);
    uint32_t cout1A1 = std::max(ONE_U64, l1ASize / curHiWiSize);
    if (cout1A1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1A1 = runInfo_.dedy_cout1_g;
    }
    if (cout1A1 * l1Params.al1Pbuffer >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1A1 = Ops::Base::CeilDiv(runInfo_.dedy_cout1_g, static_cast<int32_t>(l1Params.al1Pbuffer));
    } // 负载均衡，防止AL1 Ping启动过慢
    if (isNeedShrinkStepKa && cout1A1 != ONE_U32) {
        uint32_t minCoutA1 = l0Params.baseK / tilingRunInfo_.k0;
        if (cout1A1 > minCoutA1) {
            cout1A1 = (cout1A1 / minCoutA1) * minCoutA1;
        }
    }

    if (cout1B1 >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1B1 = runInfo_.dedy_cout1_g;
    }
    if (cout1B1 * l1Params.bl1Pbuffer >= static_cast<uint32_t>(runInfo_.dedy_cout1_g)) {
        cout1B1 = Ops::Base::CeilDiv(runInfo_.dedy_cout1_g, static_cast<int32_t>(l1Params.bl1Pbuffer));
    } // 负载均衡，防止BL1 Ping启动过慢
    AlignCout1(cout1A1, cout1B1, false);

    uint32_t stepKa = std::max(ONE_U64, Ops::Base::CeilDiv(static_cast<uint64_t>(cout1A1) * tilingRunInfo_.lenHkWkC0,
                                                           static_cast<uint64_t>(l0Params.baseK)));
    stepKa = std::min(stepKa, UINT16_MAX / l0Params.baseK);
    uint32_t stepKb = std::max(ONE_U64, Ops::Base::CeilDiv(static_cast<uint64_t>(cout1B1) * tilingRunInfo_.lenHkWkC0,
                                                           static_cast<uint64_t>(l0Params.baseK)));
    // 960 族不拆分且不切 Hk/Wk 时, 每次装载需覆盖完整的核分组: stepK 向上取整到对齐粒度
    // (核分组长度除以其与 baseK 的最大公约数); 单次装载已覆盖全部 K 时不需对齐。
    // 向上取整在 stepK × baseK 的 16 位上限之后执行, 取整后的乘积可能略超该上限; kernel 侧 stepK 为 64 位, 该上限
    // 在此不是硬约束
    if (kernelSplitMode_ == 0 && IsSocVersion960() && tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK &&
        tilingRunInfo_.lenHkWkC0 > 0) {
        const uint64_t granularity = tilingRunInfo_.lenHkWkC0 /
                                     std::gcd(static_cast<uint64_t>(l0Params.baseK), tilingRunInfo_.lenHkWkC0);
        if (granularity > 1) {
            auto alignStepK = [this, &l0Params, &granularity](uint32_t stepK) -> uint32_t {
                if (static_cast<uint64_t>(stepK) * l0Params.baseK >= tilingRunInfo_.kValue) {
                    return stepK;
                }
                return static_cast<uint32_t>(Ops::Base::CeilDiv(static_cast<uint64_t>(stepK), granularity) *
                                             granularity);
            };
            stepKa = alignStepK(stepKa);
            stepKb = alignStepK(stepKb);
        }
    }
    if (stepKa > stepKb) {
        stepKa = Ops::Base::FloorAlign(stepKa, stepKb);
    } else {
        stepKb = Ops::Base::FloorAlign(stepKb, stepKa);
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // fp32场景下需单独适配，以符合fp32场景要求
}

void Conv3DBackpropInputV2BaseTiling::EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    bool isL1SplitHk = tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK;
    uint32_t hoCal = CalFmapH(l0Params.baseM, isL1SplitHk); // 此处默认stepM=1
    uint64_t curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) * hoCal * runInfo_.dedy_w * runInfo_.stride_w *
                           tilingRunInfo_.m0;
    if (enableLocalWSplit_) {
        const uint64_t localL1W = GetLocalWSplitL1Width(l0Params.baseM);
        if (localL1W != 0) {
            curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) * localL1W * tilingRunInfo_.m0;
        }
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK ||
               (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w == 1)) {
        curHiWiSize = static_cast<uint64_t>(dtypeByteL0a_) *
                      BASIC_BLOCK_SIZE_256; // 切hkwk时, 无需加载完整wo, 且此时最大baseM为256
    }

    EqualL1MatchStepMNKCore(l1Params, l0Params, curHiWiSize);
}

void Conv3DBackpropInputV2BaseTiling::LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    uint32_t maxKL1 = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedy_cout1_g), static_cast<uint64_t>(l1Params.al1Pbuffer)) *
        tilingRunInfo_.lenHkWkC0);
    maxKL1 = std::min(maxKL1, Ops::Base::CeilDiv(static_cast<uint32_t>(platformInfo_.l1_size) / dtypeByteL0a_,
                                                 l0Params.baseN * l1Params.al1Pbuffer));
    uint32_t stepKa = Ops::Base::CeilDiv(maxKL1, l0Params.baseK);
    uint32_t stepKb = stepKa;
    while (stepKa > ONE_U32 && stepKb > ONE_U32) {
        L1TilingParams params = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, stepKa, stepKb, l1Params.iterateOrder};
        if (IsL1ParamsValid(params, l0Params)) {
            break;
        }
        --stepKa;
        --stepKb;
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // 待kernel支持不对齐, 对齐HkWkC0的策略如果找不到，预期要按照再找一次
}

void Conv3DBackpropInputV2BaseTiling::LadderMatchStepKWithFullLoad(L1TilingParams& l1Params,
                                                                   const L0TilingParams& l0Params)
{
    uint32_t stepKb = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(l0Params.baseK));
    uint32_t stepKa = stepKb;
    while (stepKa > ONE_U32) {
        L1TilingParams params = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, stepKa, stepKb, l1Params.iterateOrder};
        if (IsL1ParamsValid(params, l0Params) && stepKb % stepKa == 0U) {
            break;
        }
        --stepKa;
    }
    l1Params.stepKa = stepKa;
    l1Params.stepKb = stepKb;
    // 待kernel支持不对齐, 对齐HkWkC0的策略如果找不到，预期要按照再找一次
}

void Conv3DBackpropInputV2BaseTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    l1Params.al1Pbuffer = DB_ON;
    l1Params.bl1Pbuffer = DB_ON;

    // 960 族只用 stepKa 与 stepKb 相等的方案: 两者不等时 A1、B1 的装载窗口不同, 随着 K 迭代推进两个缓冲
    // 在 L1 中的相对位置发生变化, L1 到 L0 的装载会被阻塞
    if (IsSocVersion960()) {
        L1TilingParams ladderParams = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, 1, 1, l1Params.iterateOrder};
        LadderMatchStepMNK(ladderParams, l0Params);
        l1Params.stepKa = ladderParams.stepKa;
        l1Params.stepKb = ladderParams.stepKb;
        return;
    }

    L1TilingParams params1 = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, 1, 1, l1Params.iterateOrder};
    EqualL1MatchStepMNK(params1, l0Params);

    L1TilingParams params2 = {l1Params.al1Pbuffer, l1Params.bl1Pbuffer, 1, 1, l1Params.iterateOrder};
    LadderMatchStepMNK(params2, l0Params);

    // 优选基本块个数多的，载入一次尽可能多算
    bool preferParams1 = IsL1ParamsValid(params1, l0Params) &&
                         (params1.stepKa + params1.stepKb > params2.stepKa + params2.stepKb);
    if (preferParams1) {
        l1Params.stepKa = params1.stepKa;
        l1Params.stepKb = params1.stepKb;
    } else {
        l1Params.stepKa = params2.stepKa;
        l1Params.stepKb = params2.stepKb;
    }
}

// ============================== 七、L1 合法性校验与兜底 ==============================
bool Conv3DBackpropInputV2BaseTiling::IsHkWkAligned(const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    bool isAL1Aligned = (l1Params.stepKa * l0Params.baseK) % tilingRunInfo_.lenHkWkC0 == 0U;
    bool isBL1Aligned = (l1Params.stepKb * l0Params.baseK) % tilingRunInfo_.lenHkWkC0 == 0U;
    bool isHkWkAligned = (l1Params.stepKa * l0Params.baseK >= tilingRunInfo_.kValue || isAL1Aligned) &&
                         (l1Params.stepKb * l0Params.baseK >= tilingRunInfo_.kValue || isBL1Aligned);
    if (!isHkWkAligned) {
        return false;
    }

    return true;
}

void Conv3DBackpropInputV2BaseTiling::CalcBL1Size(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                                  uint64_t& bL1Size)
{
    uint64_t kBl1Size = l1Params.stepKb * l0Params.baseK;
    uint64_t copyLine = 0;
    if (kBl1Size % tilingRunInfo_.lenHkWkC0 == 0U || tilingRunInfo_.lenHkWkC0 % kBl1Size == 0U) {
        copyLine = Ops::Base::CeilDiv(kBl1Size, tilingRunInfo_.lenHkWkC0);
    } else if (kBl1Size > tilingRunInfo_.lenHkWkC0) {
        copyLine = kBl1Size / tilingRunInfo_.lenHkWkC0 + TWO;
    } else {
        copyLine = TWO;
    }

    bL1Size = l1Params.bl1Pbuffer * dtypeByteL0b_ * l0Params.baseN * copyLine * tilingRunInfo_.lenHkWkC0;
}

bool Conv3DBackpropInputV2BaseTiling::ValidateLoadB1Copy(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                                         uint64_t& bMatrixByteSize) const
{
    constexpr uint64_t dataCopyAlignBytes = ONE_BLOCK_SIZE;

    const uint64_t cinG = static_cast<uint64_t>(runInfo_.dedx_cin_g);
    const uint64_t c0 = static_cast<uint64_t>(blockSize_);
    const uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    const uint64_t plannedKbL1Size = static_cast<uint64_t>(l1Params.stepKb) * l0Params.baseK;

    bMatrixByteSize = static_cast<uint64_t>(l0Params.baseN) * plannedKbL1Size * dtypeByteL0b_;
    if (bMatrixByteSize > UINT32_MAX) {
        return false;
    }

    const uint64_t cinFractalZG = Ops::Base::CeilAlign(cinG, static_cast<uint64_t>(BLOCK_CUBE));
    const uint64_t coutFractalZG = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g), c0);
    const uint64_t maxCout = std::min(plannedKbL1Size / kernelHW, coutFractalZG);
    const uint64_t alignedMaxCout = Ops::Base::CeilAlign(maxCout, c0);
    const uint64_t blockCount = Ops::Base::CeilDiv(alignedMaxCout * kernelHW, c0);
    const uint64_t blockLen = Ops::Base::CeilAlign(std::min(static_cast<uint64_t>(l0Params.baseN), cinG),
                                                   static_cast<uint64_t>(BLOCK_CUBE)) *
                              c0 * dtypeByteL0b_;
    const uint64_t srcStride = (cinFractalZG - static_cast<uint64_t>(BLOCK_CUBE)) * c0 * dtypeByteL0b_;
    const uint64_t copyDstBytes = blockCount * Ops::Base::CeilAlign(blockLen, dataCopyAlignBytes);
    if (blockCount > MAX_DATA_COPY_BLOCK_COUNT || blockLen > MAX_DATA_COPY_BLOCK_LEN ||
        srcStride > MAX_DATA_COPY_SRC_STRIDE || copyDstBytes > bMatrixByteSize) {
        OP_LOGD(context_->GetNodeName(),
                "LoadB1FractalZ DataCopyPad invalid: blockCount=%lu (max=%lu), blockLen=%lu (max=%lu), "
                "srcStride=%lu (max=%lu), copyDstBytes=%lu (limit=%lu)",
                blockCount, MAX_DATA_COPY_BLOCK_COUNT, blockLen, MAX_DATA_COPY_BLOCK_LEN, srcStride,
                MAX_DATA_COPY_SRC_STRIDE, copyDstBytes, bMatrixByteSize);
        return false;
    }
    return true;
}

bool Conv3DBackpropInputV2BaseTiling::IsL1ParamsValid(const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    if (!IsHkWkAligned(l1Params, l0Params)) {
        return false;
    }

    uint64_t bL1Size = 0;
    if (IsLoadB1FractalZ()) {
        uint64_t bMatrixByteSize = 0;
        if (!ValidateLoadB1Copy(l1Params, l0Params, bMatrixByteSize)) {
            return false;
        }
        bL1Size = bMatrixByteSize * l1Params.bl1Pbuffer;
    } else {
        CalcBL1Size(l1Params, l0Params, bL1Size);
    }
    uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        kernelHW = runInfo_.kernel_w;
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        kernelHW = ONE_U64;
    }
    bool isL1SplitHk = tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK;
    const uint64_t coutNum = std::max(static_cast<uint64_t>(l1Params.stepKa) * l0Params.baseK / kernelHW, ONE_U64);
    // A1 实际展开宽度为 (dedy_w-1)*stride_w+1
    const uint64_t a1WoExpand = static_cast<uint64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1;
    uint64_t a1PixelNum = static_cast<uint64_t>(CalFmapH(l0Params.baseM, isL1SplitHk)) * a1WoExpand * coutNum;
    if (enableLocalWSplit_) {
        const uint64_t localL1W = GetLocalWSplitL1Width(l0Params.baseM);
        if (localL1W == 0) {
            return false;
        }
        a1PixelNum = localL1W * coutNum;
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        // 切hkwk时无需加载完整wo；按真实baseM校验L1仅960启用
        a1PixelNum = IsSocVersion960() ? static_cast<uint64_t>(l0Params.baseM) * coutNum :
                                         static_cast<uint64_t>(BASIC_BLOCK_SIZE_256) * coutNum;
    }
    uint64_t aL1Size = a1PixelNum * dtypeByteL0a_ * l1Params.al1Pbuffer;

    uint64_t biasSize = 0;
    uint64_t scaleSize = 0;
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        scaleSize = Ops::Base::CeilAlign(static_cast<uint64_t>(ge::GetSizeByDataType(ge::DT_INT64)) * l0Params.baseN,
                                         static_cast<uint64_t>(ONE_BLOCK_SIZE)) *
                    vectorScaleCount;
    }
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT);
        biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * l0Params.baseN, static_cast<uint64_t>(BYTE_64));
    }
    // 移除 IsSocVersionFuse 条件，统一在所有场景下计算
    return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
}

void Conv3DBackpropInputV2BaseTiling::ShrinkBasicBlock(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    // 合法性保护主要从减少基本块层大小来入手, L1跟着基本块适应
    uint32_t baseMOri = l0Params.baseM;
    uint32_t baseNOri = l0Params.baseN;
    uint32_t baseKOri = l0Params.baseK;

    // 有K减K，没K减MN
    if (ShrinkBaseK(l1Params, l0Params, l0Params.baseK)) {
        return;
    }

    if (ShrinkBaseMN(l1Params, l0Params)) {
        // MN合法了，适当回调K
        uint32_t l0MaxKNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ /
                             std::max(l0Params.baseM, l0Params.baseN);
        uint32_t maxBaseK = std::min(
            static_cast<uint64_t>(std::max(l0MaxKNum / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0),
            tilingRunInfo_.kValue);
        if (maxBaseK == l0Params.baseK) {
            return; // 当前basek已经最大，无需回调
        }
        if (ShrinkBaseK(l1Params, l0Params, maxBaseK)) {
            return;
        }
    }

    l0Params.baseM = baseMOri;
    l0Params.baseN = baseNOri;
    l0Params.baseK = baseKOri;
}

bool Conv3DBackpropInputV2BaseTiling::ShrinkBaseK(L1TilingParams& l1Params, L0TilingParams& l0Params,
                                                  const uint32_t maxBaseK)
{
    uint32_t baseKOri = l0Params.baseK;
    uint32_t baseKStart = maxBaseK;

    while (baseKStart > static_cast<uint32_t>(tilingRunInfo_.k0)) {
        baseKStart = std::max(baseKStart - tilingRunInfo_.k0, static_cast<uint32_t>(tilingRunInfo_.k0));
        l0Params.baseK = baseKStart;

        LadderMatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
        EqualL1MatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
    }
    l0Params.baseK = baseKOri;
    return false;
}

bool Conv3DBackpropInputV2BaseTiling::ShrinkBaseMN(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    uint32_t baseMOri = l0Params.baseM;
    uint32_t baseNOri = l0Params.baseN;
    uint32_t baseMStart = l0Params.baseM;
    uint32_t baseNStart = l0Params.baseN;
    l0Params.baseK = tilingRunInfo_.k0; // 先将basek降到最小, 找到能够小于L1 Size的baseM和baseN

    uint32_t minBaseM = enableLocalWSplit_ ?
                            static_cast<uint32_t>(tilingRunInfo_.m0) :
                            std::max(static_cast<uint32_t>(runInfo_.dedx_w), static_cast<uint32_t>(tilingRunInfo_.m0));
    while (baseMStart > minBaseM || baseNStart > static_cast<uint32_t>(tilingRunInfo_.m0)) {
        if (baseMStart > minBaseM && baseMStart > baseNStart) {
            baseMStart = std::max(baseMStart - tilingRunInfo_.m0, static_cast<uint32_t>(tilingRunInfo_.m0));
        } else {
            baseNStart = std::max(baseNStart - tilingRunInfo_.n0, static_cast<uint32_t>(tilingRunInfo_.n0));
        }
        l0Params.baseM = baseMStart;
        l0Params.baseN = baseNStart;

        LadderMatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }

        EqualL1MatchStepMNK(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            return true;
        }
    }
    l0Params.baseM = baseMOri;
    l0Params.baseN = baseNOri;
    return false;
}

void Conv3DBackpropInputV2BaseTiling::LegalProtection(L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    // L1合法，直接结束
    if (IsL1ParamsValid(l1Params, l0Params)) {
        return;
    }

    // 减小基本块，L1合法，直接结束
    ShrinkBasicBlock(l1Params, l0Params);
    if (IsL1ParamsValid(l1Params, l0Params)) {
        return;
    }

    // 从右往左依次关闭DB，再次尝试
    if (l1Params.al1Pbuffer == DB_ON && l1Params.bl1Pbuffer == DB_ON) {
        l1Params.bl1Pbuffer = DB_OFF;
        LegalProtection(l1Params, l0Params);
    }

    if (l1Params.al1Pbuffer == DB_ON && l1Params.bl1Pbuffer == DB_OFF) {
        l1Params.al1Pbuffer = DB_OFF;
        l1Params.bl1Pbuffer = DB_ON;
        LegalProtection(l1Params, l0Params);
    }

    if (l1Params.al1Pbuffer == DB_OFF && l1Params.bl1Pbuffer == DB_ON) {
        l1Params.bl1Pbuffer = DB_OFF;
        LegalProtection(l1Params, l0Params);
    }
}

// ============================== 八、装载条件与前置转置判定 ==============================
void Conv3DBackpropInputV2BaseTiling::SetTilingCondition(const CoreTilingParams& coreParams,
                                                         const L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    tilingRunInfo_.enableVecTransFlag = CheckVecTransEnable(coreParams, l1Params, l0Params);
    loadB1Condition_ = GetLoadB1Condition();
    loadB2Condition_ = GetLoadB2Condition(l1Params, l0Params);
}

uint32_t Conv3DBackpropInputV2BaseTiling::GetLoadB1Condition()
{
    if (enableLocalWSplit_) {
        return ENABLE_LOCAL_W;
    } else if (tilingRunInfo_.enableC04Flag) {
        return ENABLE_C04;
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK) {
        return ENABLE_TILING_HK; // 表示load2b1时只加载wk
    } else if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) {
        return ENABLE_TILING_HK_WK; // 表示load2b1时hk wk均不加载，每次只加载hkwk=1的数据
    } else if (tilingRunInfo_.enableSmallKernel) {
        return ENABLE_SMALL_KERNEL;
    }
    return 0;
}

uint32_t Conv3DBackpropInputV2BaseTiling::GetLoadB2Condition(const L1TilingParams& l1Params,
                                                             const L0TilingParams& l0Params)
{
    if (IsSocVersionFuse(context_) &&
        static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_FRACTAL_Z) {
        // A16W8场景支持前置转置逆序(fussion pass)，格式为fractal_z
        return B2_NO_TRANSPOSE_NO_REVERSE;
    }

    a1DbFlag_ = l1Params.al1Pbuffer == DB_ON;
    b1DbFlag_ = l1Params.bl1Pbuffer == DB_ON;
    if (tilingRunInfo_.enableC04Flag) {
        return B2_NO_TRANSPOSE_NO_REVERSE; // 功能约束, 不转置不逆序
    }

    if (runInfo_.filterFormat == ge::FORMAT_DHWCN) {
        return B2_REVERSE_ONLY; // DHWCN只逆序不转置
    }

    if (groupConvMode_ == TILING_GROUP_MODE_ENLARGE || tilingRunInfo_.enableVecTransFlag ||
        static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT) ||
        static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8)) {
        return B2_REVERSE_ONLY; // 功能约束, 只逆序不转置
    }

    return GetLoadB2ConditionByFormatAndKernel(l0Params);
}

uint32_t Conv3DBackpropInputV2BaseTiling::GetLoadB2ConditionByFormatAndKernel(const L0TilingParams& l0Params)
{
    uint32_t kernelHW = runInfo_.kernel_h * runInfo_.kernel_w;
    uint64_t kernelDHW = static_cast<uint64_t>(runInfo_.kernel_d) * kernelHW;
    if (kernelDHW == ONE_U64 && tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK &&
        groupConvMode_ == TILING_GROUP_MODE_ORIGIN) {
        // kernel为1时逆序为恒等操作，复用 TRANSPOSE_AND_REVERSE 模板；kernel 侧按 dkHkWk==1 走专用搬运
        return B2_TRANSPOSE_AND_REVERSE;
    }

    if (runInfo_.filterFormat == ge::FORMAT_NDHWC && l0Params.baseN >= kernelHW) {
        return B2_REVERSE_ONLY; // 性能优化分支，加快格式转换效率
    } else if (runInfo_.filterFormat == ge::FORMAT_NCDHW && kernelDHW * runInfo_.dedx_cin * dtypeByteL0b_ <= BYTE_64) {
        return B2_REVERSE_ONLY; // 性能优化分支，加快逆序效率
    } else {
        return B2_TRANSPOSE_AND_REVERSE;
    }
}

bool Conv3DBackpropInputV2BaseTiling::CheckVecTrans16bitPlus(const CoreTilingParams& coreParams,
                                                             const L0TilingParams& l0Params)
{
    // 16bit暂时只支持Dk>1且Din>1
    if (runInfo_.kernel_d <= 1 || runInfo_.dedx_d <= 1) {
        return false;
    }
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t cubeTotalCnt = static_cast<uint64_t>(runInfo_.batch_n) *
                            Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                            Ops::Base::CeilDiv(hwI, coreParams.singleCoreM) *
                            Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    cubeTotalCnt = std::min(cubeTotalCnt, static_cast<uint64_t>(coreNum_));
    uint64_t filterCubeLoadRepeats = static_cast<uint64_t>(runInfo_.batch_n) * // 基本块tiling每个核固定只分一个batch
                                     Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_d),
                                                        static_cast<uint64_t>(coreParams.singleCoreDin)) *
                                     Ops::Base::CeilDiv(hwI, coreParams.singleCoreM);
    if (filterCubeLoadRepeats < cubeTotalCnt) { // 经验公式，B矩阵重复加载的次数越多回本的概率越大
        return false;
    }
    uint64_t cntCoutCin1 = static_cast<uint64_t>(runInfo_.dedy_cout) *
                           Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin),
                                              static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t vecLoopTime = Ops::Base::CeilDiv(cntCoutCin1, static_cast<uint64_t>(coreNum_) * GetCVRation());
    bool isVecLoopTimeSatisfy = vecLoopTime <= 1U; // 此时前置transpose的开销基本被scalar掩盖
    if (!isVecLoopTimeSatisfy && !(Ops::Base::CeilDiv(filterCubeLoadRepeats, cubeTotalCnt) > 1) &&
        !(l0Params.baseM * NUM_FIVE <=
          l0Params
              .baseN)) { // NUM_FIVE = 5: 经验值，此时LoadToB1是主要矛盾。该经验值来自于实测，精确值需要后续做理论建模
        return false;
    }
    return true;
}

bool Conv3DBackpropInputV2BaseTiling::CheckVecTransEnable(const CoreTilingParams& coreParams,
                                                          const L1TilingParams& l1Params,
                                                          const L0TilingParams& l0Params)
{
    if ((unlikely(runInfo_.groups) > 1) || (runInfo_.filterFormat != ge::FORMAT_NCDHW) ||
        (runInfo_.dedx_cin > MAX_UINT16)) { // cin太大会导致超datacopy指令限制
        return false;
    }
    if (tilingRunInfo_.enableC04Flag || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK) {
        return false; // 与C04特性及切hkwk互斥
    }

    if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16)) {
        if (!CheckVecTrans16bitPlus(coreParams, l0Params)) {
            return false;
        }
    }
    // Dk=Hk=Wk=1时走特定的优化分支
    uint64_t kernelDHW = static_cast<uint64_t>(runInfo_.kernel_d) * runInfo_.kernel_h * runInfo_.kernel_w;
    if (kernelDHW == ONE_U64) {
        return false;
    }
    bool cinSizeFlag = runInfo_.dedx_cin == 16 || runInfo_.dedx_cin >= 32; // 16和32均为经验值
    if (!cinSizeFlag) {
        return false; // cin太小没有必要前置transpose
    }
    if (runInfo_.dedx_cin <= runInfo_.kernel_h * runInfo_.kernel_w) {
        return false; // DN2NZ的效率判定条件
    }
    // 当前UB vecin、vecout上需要完整加载Cin0*Dk*Hk*Wk, Cin0即n0固定是16, 8bit时则为32
    uint64_t vecUseSize = tilingRunInfo_.n0 * runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w *
                          dtypeByteL0b_ * TWO;
    if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8)) {
        return vecUseSize * TWO <= platformInfo_.ub_size; // 8bit时cin0会变成32，因此n需要再乘2
    }
    if (vecUseSize > platformInfo_.ub_size) {
        return false;
    }
    // fp32/hf32 走新准入条件，16bit由于存在 CheckVecTrans16bitPlus 的准入条件，限制条件较多，故只准入fp32/hf32类型。
    if (static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT)) {
        return CheckVecTransBoundary(coreParams, l1Params, l0Params);
    } else {
        // 核内切K，一轮任务内多次LoadToB1
        bool isMultiLoadToB1 = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(l1Params.stepKb) *
                                                                             static_cast<uint64_t>(l0Params.baseK)) >
                                   1 ||
                               (runInfo_.kernel_d > 1 && runInfo_.dedx_d > 1);
        // 正常数据类型，baseM>=512时MMAD基本能掩盖MTE2
        bool isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_512;
        if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16) &&
            runInfo_.kernel_h <= NUM_THREE &&
            runInfo_.kernel_w <= NUM_THREE) { // NUM_THREE = 3: loadToB1的效率与kernel大小有关
            // 16bit的loadToB1不需要transpose，MTE2带宽压力相对较小，实测baseM>=384时MMAD基本能掩盖MTE2
            isMmadCoverMte2 = l0Params.baseM >= (BASIC_BLOCK_SIZE_256 + BASIC_BLOCK_SIZE_128);
        }
        if (static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT) && !runInfo_.hf32_flag) {
            // fp32 Cube计算慢8倍，baseM阈值取256。
            isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_256;
        }
        if (isMultiLoadToB1 && isMmadCoverMte2) {
            return false;
        }
        return true;
    }
}

bool Conv3DBackpropInputV2BaseTiling::CheckVecTransBoundary(const CoreTilingParams& coreParams,
                                                            const L1TilingParams& l1Params,
                                                            const L0TilingParams& l0Params) const
{
    if (tilingRunInfo_.enableSplitK) {
        return true;
    }
    if (coreParams.singleCoreCin == 0 || l0Params.baseN == 0 || runInfo_.dedx_d == 0 || runInfo_.dedx_cin_g == 0 ||
        runInfo_.dedy_cout_g == 0) {
        return false;
    }
    // hwI 表示 hi * wi 的大小
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t TotalCntDivNcnt = static_cast<uint64_t>(runInfo_.batch_n) * static_cast<uint64_t>(runInfo_.real_g) *
                               Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedx_d), coreParams.singleCoreDin) *
                               Ops::Base::CeilDiv(hwI, coreParams.singleCoreM);
    uint64_t cubeCnt = TotalCntDivNcnt *
                       Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    uint64_t coreNumNoTrans = std::min(cubeCnt, static_cast<uint64_t>(coreNum_));
    uint64_t cinCoreCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    if (TotalCntDivNcnt >= coreNumNoTrans) {
        return true; // 此时N无分核效果，开启前置转置更佳
    } else {
        if (coreNumNoTrans / TotalCntDivNcnt >= VEC_TRANS_CIN_FULL_CORE_NUM) {
            return false;
        } else {
            // 这时候N分核效果不太够，又没有 TotalCntDivNcnt 的重复加载 B
            // 矩阵次数，就需要综合考虑cout、Cin、TotalCntDivNcnt等因子 核内切K，一轮任务内多次LoadToB1 baseK == 8 &&
            // baseN不大 -> load2d/3d/MMAD 粒度太薄 -> MTE1/CUBE Bound 能够掩盖MTE2 -> 前置转置无收益
            if (l0Params.baseK == VEC_TRANS_BASEK_8 && l0Params.baseN < VEC_TRANS_BASEK_8_MAX_BASEN) { // 320是经验值
                return false;
            }
            // dk==1 && kh*kw<=4 -> 前置转置在dkhkwk维padding占比过高，有效带宽太低（带宽利用率低）
            if (runInfo_.kernel_d == ONE_U64 && runInfo_.kernel_h * runInfo_.kernel_w <= VEC_TRANS_HKWK_MAX_WITH_DK1) {
                return false;
            }
            bool isMultiLoadToB1 = Ops::Base::CeilDiv(tilingRunInfo_.kValue,
                                                      static_cast<uint64_t>(l1Params.stepKb) *
                                                          static_cast<uint64_t>(l0Params.baseK)) > 1 ||
                                   (runInfo_.kernel_d > 1 && runInfo_.dedx_d > 1);
            // 正常数据类型，baseM>=512时MMAD基本能掩盖MTE2
            bool isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_512;
            if (static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_BF16) &&
                runInfo_.kernel_h <= NUM_THREE &&
                runInfo_.kernel_w <= NUM_THREE) { // NUM_THREE = 3: loadToB1的效率与kernel大小有关
                // 16bit的loadToB1不需要transpose，MTE2带宽压力相对较小，实测baseM>=384时MMAD基本能掩盖MTE2
                isMmadCoverMte2 = l0Params.baseM >= (BASIC_BLOCK_SIZE_256 + BASIC_BLOCK_SIZE_128);
            }
            if (static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT) && !runInfo_.hf32_flag) {
                // fp32 Cube计算慢8倍，baseM阈值取256。
                isMmadCoverMte2 = l0Params.baseM >= BASIC_BLOCK_SIZE_256;
            }
            if (isMultiLoadToB1 && isMmadCoverMte2) {
                return false;
            }
            uint64_t metric = static_cast<uint64_t>(runInfo_.dedy_cout_g) * TotalCntDivNcnt * l0Params.baseN *
                              coreNumNoTrans * runInfo_.kernel_d * runInfo_.dedx_d * runInfo_.kernel_h *
                              runInfo_.kernel_w / (cinCoreCnt * cinCoreCnt);
            return metric > VEC_TRANS_METRIC_THRESHOLD;
        }
    }
}

// ============================== 九、L0 基本块(baseM/baseN/baseK)策略 ==============================
void Conv3DBackpropInputV2BaseTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;
    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params); // 耦合架构scalar bound严重，pingpong性能无收益，关闭pingpong可以掩盖scalar时间
    }

    if (enableLocalWSplit_) {
        InitLocalWBaseMNK(l0Params);
        return;
    }

    // Kernel大于1时格式转换Bound, baseM大，baseN小, 方便掩盖右矩阵转换
    // Kernel为1时带宽需求高使用计算访存比最高的256*256基本块
    uint32_t bestBaseM = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseN = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseK = BASIC_BLOCK_SIZE_128 / dtypeByteL0b_;
    if (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w > 1 &&
        (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK ||
         (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w > 1))) {
        // 切hk时，wi=1特殊场景
        bestBaseM = BASIC_BLOCK_SIZE_512;
        bestBaseN = BASIC_BLOCK_SIZE_128;
        bestBaseK = BASIC_BLOCK_SIZE_64 / dtypeByteL0b_;
    }
    l0Params.baseM = bestBaseM;
    l0Params.baseN = bestBaseN;
    l0Params.baseK = bestBaseK;

    // HKWK=3,BaseM=512，totalCnt在coreNum10-45倍之间调整为256
    uint64_t hwi = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t mCnt = Ops::Base::CeilDiv(hwi, static_cast<uint64_t>(l0Params.baseM));
    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
    uint64_t totalCnt = static_cast<uint64_t>(runInfo_.real_g) * batchDepth * mCnt * nCnt;
    uint64_t alignedWiAl1 = std::max(static_cast<uint64_t>(l0Params.baseM) / runInfo_.dedx_w, ONE_U64) *
                            runInfo_.dedx_w;
    if (runInfo_.kernel_h == ENABLE_TILING_HK_WK && runInfo_.kernel_w == ENABLE_TILING_HK_WK &&
        l0Params.baseM == BASIC_BLOCK_SIZE_512 && l0Params.baseK <= BASIC_BLOCK_SIZE_16 &&
        totalCnt >= coreNum_ * TOTAL_CNT_LOWER_RATIO && totalCnt <= coreNum_ * TOTAL_CNT_UPPER_RATIO) {
        if ((opType_ != optiling::OpTypeV2::kConv3DTransposeV2 && opType_ != optiling::OpTypeV2::kExtendConvTranspose &&
             opType_ != optiling::OpTypeV2::kExtendConvTransposeV2) &&
            hwi >= BASIC_BLOCK_SIZE_512 &&
            (alignedWiAl1 * mCnt < tilingRunInfo_.mValue || alignedWiAl1 >= BASIC_BLOCK_SIZE_512)) {
            l0Params.baseM = BASIC_BLOCK_SIZE_256;
            OP_LOGD(opName_, "Special adjust: totalCnt=%lu, baseM=%u, alignedWiAl1=%lu", totalCnt, l0Params.baseM,
                    alignedWiAl1);
        }
    }

    AdjustBaseMNK(l0Params, tilingRunInfo_);
    AdjustBaseKForSplitK(l0Params, tilingRunInfo_);
}

void Conv3DBackpropInputV2BaseTiling::InitLocalWBaseMNK(L0TilingParams& l0Params)
{
    // 局部 A1 窗口解除了整行 W 的 L1 限制，M 块取满足 L0A/L0C 的最大值。
    const uint64_t widenedBaseN = Ops::Base::CeilAlign(tilingRunInfo_.nValue, static_cast<uint64_t>(tilingRunInfo_.n0));
    l0Params.baseM = MAX_BASE_MN;
    l0Params.baseN = static_cast<uint32_t>(std::min(widenedBaseN, static_cast<uint64_t>(LOCAL_W_BASE_N_CAP)));
    uint32_t l0cMaxNum = platformInfo_.l0_c_size / ge::GetSizeByDataType(ge::DT_FLOAT);
    uint32_t maxL0CBaseM = std::max(l0cMaxNum / l0Params.baseN / tilingRunInfo_.n0, ONE_U32) * tilingRunInfo_.n0;
    l0Params.baseM = std::min(l0Params.baseM, maxL0CBaseM);
    l0Params.baseK = tilingRunInfo_.k0;
    AdjustBaseMNK(l0Params, tilingRunInfo_);
    UpdateL0CBufferMode(l0Params);
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseMNAndSearch(L0TilingParams& l0Params, uint32_t& baseM, uint32_t& baseN,
                                                            uint32_t& baseK)
{
    AdjustBaseMNCommon(l0Params, tilingRunInfo_, baseM, baseN, baseK);
    if (tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK && !enableLocalWSplit_ && !tilingRunInfo_.enableC04Flag) {
        SearchOptimalBaseMN(baseM, baseN, l0Params);
    }
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    uint32_t baseM = l0Params.baseM;
    uint32_t baseN = l0Params.baseN;
    uint32_t baseK = l0Params.baseK;

    AdjustBaseMNCommon(l0Params, tilingRunInfo, baseM, baseN, baseK);

    if (IsSocVersion960() && tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK && !enableLocalWSplit_ &&
        !tilingRunInfo_.enableC04Flag) {
        SearchOptimalBaseMN(baseM, baseN, l0Params);
    }

    baseK = CalculateOptimalBaseK(baseM, baseN, l0Params, tilingRunInfo);

    l0Params.baseM = baseM;
    l0Params.baseN = baseN;
    l0Params.baseK = baseK;

    UpdateL0CBufferMode(l0Params);
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseMNCommon(L0TilingParams& l0Params, const TilingRunInfo& tilingRunInfo,
                                                         uint32_t& baseM, uint32_t& baseN, uint32_t& baseK)
{
    // 重新检查L0约束，确保baseM/baseN仍然合法
    uint32_t maxL0ABaseM = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.al0Pbuffer * dtypeByteL0a_);
    baseM = std::min(baseM, maxL0ABaseM); // L0A_SIZE的上界保护
    uint64_t alingedMValue = Ops::Base::CeilAlign(tilingRunInfo.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    // K对齐约束大，优先做调整, 从最优基本块往下找到能满足搬运对齐的块
    baseN = std::min(static_cast<uint64_t>(baseN), tilingRunInfo.nValue);
    baseM = std::min(static_cast<uint64_t>(baseM), alingedMValue);
    baseK = std::min(static_cast<uint64_t>(baseK), tilingRunInfo.kValue);

    // N和K方向如果都比较小，M方向优化满足搬运对齐，而且做边界保护
    if (baseN < l0Params.baseN) {
        AdjustBaseMWhenSmallN(baseM, baseN, l0Params, tilingRunInfo);
    }

    // M和K方向如果都比较小，N方向优化满足搬运对齐，而且做边界保护
    if (baseM < l0Params.baseM) {
        AdjustBaseNWhenSmallM(baseN, baseM, l0Params, tilingRunInfo);
    }
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseMWhenSmallN(uint32_t& baseM, uint32_t baseN,
                                                            const L0TilingParams& l0Params,
                                                            const TilingRunInfo& tilingRunInfo)
{
    uint32_t l0cMaxNum = std::min(platformInfo_.l0_c_size / l0Params.cl0Pbuffer / ge::GetSizeByDataType(ge::DT_FLOAT),
                                  SMALL_BLOCK_SIZE_LIMIT);
    uint64_t alignedMValue = Ops::Base::CeilAlign(tilingRunInfo.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    uint32_t maxBaseM = CalculateMaxBaseM(baseN, l0Params);
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    int64_t bpPadDown = runInfo_.dedx_h - (static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1) +
                        (runInfo_.kernel_h - 1) * runInfo_.dilation_h - runInfo_.backprop_pad_u;
    if ((runInfo_.backprop_pad_l > PAD_DIM_UP || runInfo_.backprop_pad_u > PAD_DIM_UP || bpPadRight > PAD_DIM_UP ||
         bpPadDown > PAD_DIM_UP) &&
        maxBaseM > BASIC_BLOCK_SIZE_512) {
        maxBaseM = BASIC_BLOCK_SIZE_512;
    }
    uint32_t mL0cMax = ONE_U32;
    if (baseN > 0 && tilingRunInfo_.n0 > 0) {
        mL0cMax = std::max(l0cMaxNum / baseN / tilingRunInfo_.n0, ONE_U32) * tilingRunInfo_.n0;
    }
    baseM = std::min(maxBaseM, mL0cMax);
    baseM = std::min(static_cast<uint64_t>(baseM), alignedMValue);
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseNWhenSmallM(uint32_t& baseN, uint32_t baseM,
                                                            const L0TilingParams& l0Params,
                                                            const TilingRunInfo& tilingRunInfo)
{
    uint32_t l0cMaxNum = std::min(platformInfo_.l0_c_size / l0Params.cl0Pbuffer / ge::GetSizeByDataType(ge::DT_FLOAT),
                                  SMALL_BLOCK_SIZE_LIMIT);
    uint32_t nL0cMax = ONE_U32;
    if (baseM > 0 && tilingRunInfo_.m0 > 0) {
        nL0cMax = std::max(l0cMaxNum / baseM / tilingRunInfo_.m0, ONE_U32) * tilingRunInfo_.m0;
    }
    baseN = std::min(MAX_BASE_MN, nL0cMax);
    baseN = std::min(static_cast<uint64_t>(baseN), tilingRunInfo.nValue);
}

void Conv3DBackpropInputV2BaseTiling::AdjustBaseKForSplitK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    // 如果未启用SplitK，则直接返回
    if (!tilingRunInfo_.enableSplitK) {
        return;
    }

    uint32_t baseM = l0Params.baseM;
    uint32_t baseN = l0Params.baseN;
    uint32_t baseK = l0Params.baseK;
    uint32_t l0aMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t l0bMaxNum = platformInfo_.l0_ab_size / l0Params.bl0Pbuffer / dtypeByteL0b_;
    uint32_t maxBaseKForMinBlock = std::min(l0aMaxNum / tilingRunInfo_.m0, l0bMaxNum / tilingRunInfo_.n0);

    if (baseK > tilingRunInfo_.kValueSegment) {
        // kValueSegment是k0对齐的
        baseK = tilingRunInfo_.kValueSegment;
    } else if (l0Params.baseK > tilingRunInfo_.lenHkWkC0 && l0Params.baseK % tilingRunInfo_.lenHkWkC0 != 0) {
        // 对于只切Cout需要baseK是hkWkK0的倍数。优先向上对齐；若越界则下调。
        uint32_t alignedUpBaseK = Ops::Base::CeilAlign(l0Params.baseK, static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0));
        if (alignedUpBaseK <= maxBaseKForMinBlock) {
            baseK = alignedUpBaseK;
        } else {
            baseK = Ops::Base::FloorAlign(l0Params.baseK, static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0));
        }
    }
    // 确保baseK不小于k0
    baseK = std::max(baseK, tilingRunInfo_.k0);

    // 重新调整baseM/baseN大小
    AdjustBaseMNCommon(l0Params, tilingRunInfo, baseM, baseN, baseK);

    // 重新校验M,N大小
    uint32_t maxBaseMByL0a = std::max(l0aMaxNum / std::max(baseK, ONE_U32) / tilingRunInfo_.m0, ONE_U32) *
                             tilingRunInfo_.m0;
    uint32_t maxBaseNByL0b = std::max(l0bMaxNum / std::max(baseK, ONE_U32) / tilingRunInfo_.n0, ONE_U32) *
                             tilingRunInfo_.n0;
    baseM = std::min(baseM, maxBaseMByL0a);
    baseN = std::min(baseN, maxBaseNByL0b);

    l0Params.baseM = baseM;
    l0Params.baseN = baseN;
    l0Params.baseK = baseK;

    UpdateL0CBufferMode(l0Params);

    OP_LOGD(opName_, "Split K AdjustBaseMNK: after baseM=%u, baseN=%u, baseK=%u", l0Params.baseM, l0Params.baseN,
            l0Params.baseK);
}

uint32_t Conv3DBackpropInputV2BaseTiling::CalculateMaxBaseM(uint32_t baseN, const L0TilingParams& l0Params)
{
    if (enableLocalWSplit_) {
        return MAX_BASE_MN;
    }
    if (IsSocVersionFuse(context_) && tilingRunInfo_.enableSplitKernelFlag) {
        return Ops::Base::CeilDiv(USE_UB_SIZE, baseN);
    }
    if (baseN <= tilingRunInfo_.n0) {
        // 海量M + 小N(in) 标量长杆: 放宽 baseM 的 512 上限, 减少 M 块数以缓解标量开销
        if (IsHugeMTinyNBaseMExpand(l0Params)) {
            return MAX_BASE_MN;
        }
        return BASIC_BLOCK_SIZE_512;
    }
    return MAX_BASE_MN;
}

bool Conv3DBackpropInputV2BaseTiling::IsHugeMTinyNBaseMExpand(const L0TilingParams& l0Params) const
{
    // 仅在纯 InnerProduct 主路径触发, 其余路径/形状返回 false, 保持原 512 行为。
    // KernelSplit/SmallKernel 走独立 tiling 不经过此处; FullLoad/SmallShape 复用本路径,
    // 显式排除以保持原 512 行为(纯 InnerProduct 下 enableFullLoadTiling 恒为 false)。
    if (tilingRunInfo_.enableSplitKernelFlag || tilingRunInfo_.enableFullLoadTiling) {
        return false;
    }
    // 小N: cin 对齐后仍只有单 n0 块 (决定 baseN == n0, 原 512 cap 的触发条件)
    if (static_cast<uint64_t>(runInfo_.dedx_cin) > tilingRunInfo_.n0) {
        return false;
    }
    // 海量M: 默认 baseM=512 时 M 块数远超核数, 标量长杆才会形成
    const uint64_t hwi = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    const uint64_t hugeMThreshold = static_cast<uint64_t>(BASIC_BLOCK_SIZE_512) * HUGE_M_MIN_BLOCK_PER_CORE *
                                    static_cast<uint64_t>(coreNum_);
    if (hwi < hugeMThreshold) {
        return false;
    }
    // 准入收紧: 放宽 baseM 到 MAX_BASE_MN 后 L1 兜底有两条救援链——
    //   1) ShrinkBaseK: 需 baseK > k0 才有"16→8"降档重算空间, 若 baseK 已跌至 k0 则该链失效;
    //   2) ShrinkBaseMN: 下缩 baseM 的下限为 minBaseM=max(dedx_w, m0), 若 dedx_w >= MAX_BASE_MN
    //      (即不小于放宽后的 baseM), 则该链同样无 M 可缩。
    // 两条救援链同时断裂时(CalculateOptimalBaseK 推导的 baseK 已到 k0, 且 dedx_w 不小于放宽后的
    // baseM), 对齐的 stepK 解(如 (9,9)+pbufA=1)无法被搜索到, 最终报 L1 超限。仅此类组合不放宽,
    // 其余海量M用例(baseK 仍有再缩余量, 或 dedx_w < MAX_BASE_MN 可由 ShrinkBaseMN 下缩救援)仍放宽,
    // 性能不回退。
    const uint32_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    const bool baseKNoShrinkRoom = (l0abMaxNum / MAX_BASE_MN / tilingRunInfo_.k0 <= ONE_U32);
    const bool mnNoShrinkRoom = (static_cast<uint64_t>(runInfo_.dedx_w) >= static_cast<uint64_t>(MAX_BASE_MN));
    if (baseKNoShrinkRoom && mnNoShrinkRoom) {
        return false;
    }
    return true;
}

uint32_t Conv3DBackpropInputV2BaseTiling::CalculateOptimalBaseK(uint32_t baseM, uint32_t baseN,
                                                                const L0TilingParams& l0Params,
                                                                const TilingRunInfo& tilingRunInfo)
{
    // only support al0Pbuffer == bl0Pbuffer = 2
    uint32_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t maxBaseK = std::max(l0abMaxNum / std::max(baseM, baseN) / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0;
    maxBaseK = std::min(static_cast<uint64_t>(maxBaseK), tilingRunInfo.kValue);
    const uint32_t capacityBaseK = maxBaseK;

    uint32_t baseK = maxBaseK < l0Params.baseK ? maxBaseK : l0Params.baseK;

    // 优先采用大于1个分形且满足KHW搬运对齐的baseK
    while (maxBaseK > static_cast<uint32_t>(tilingRunInfo_.k0)) {
        if (runInfo_.kernel_w > ONE_S32 && maxBaseK % (runInfo_.kernel_w * tilingRunInfo_.k0) == 0U) {
            baseK = maxBaseK;
            break;
        }
        if (runInfo_.kernel_h > ONE_S32 && maxBaseK % (runInfo_.kernel_h * tilingRunInfo_.k0) == 0U) {
            baseK = maxBaseK;
            break;
        }
        if (tilingRunInfo.lenHkWkC0 > 0 && maxBaseK > 0) {
            if (maxBaseK % tilingRunInfo.lenHkWkC0 == 0U || tilingRunInfo.lenHkWkC0 % maxBaseK == 0U) {
                baseK = maxBaseK;
                break;
            }
        }
        maxBaseK = std::max(maxBaseK - tilingRunInfo_.k0, static_cast<uint32_t>(tilingRunInfo_.k0));
    }
    // 960 族不切 Hk/Wk 时 baseK 不必自身与核分组长度成倍数: 在 L0 容量上限内取能找到合法 L1 装载方案的最大值,
    // 核分组的对齐由 stepK 满足(见 EqualL1MatchStepMNKCore)
    if (IsSocVersion960() && tilingRunInfo.tilingHkWkMode == NO_TILING_HWK) {
        return std::max(baseK, CalcMaxBaseKWithValidL1(l0Params, baseM, baseN, capacityBaseK));
    }

    return baseK;
}

// 按 baseM、baseN 从 capacityBaseK 起按 k0 递减, 返回第一个存在合法 L1 装载方案的 baseK; 都不合法时返回 0。
// 装载方案取 CalStepK 选定的阶梯装载方案(960 族恒选该方案), 合法性判断与后续流程一致
// (stepK 满足核分组对齐且 A1/B1 放得进 L1)。基本块由参数传入: 调用方在调整或搜索基本块之后才把结果写回 l0Params
uint32_t Conv3DBackpropInputV2BaseTiling::CalcMaxBaseKWithValidL1(const L0TilingParams& l0Params, uint32_t baseM,
                                                                  uint32_t baseN, uint32_t capacityBaseK)
{
    // L1 装载的匹配与合法性判断都以核分组长度为除数, 长度为 0 时无法匹配, 保持传入的 baseK
    if (tilingRunInfo_.lenHkWkC0 == 0ULL) {
        return 0;
    }
    L0TilingParams l0Try = l0Params;
    l0Try.baseM = baseM;
    l0Try.baseN = baseN;
    for (l0Try.baseK = capacityBaseK; l0Try.baseK > tilingRunInfo_.k0; l0Try.baseK -= tilingRunInfo_.k0) {
        L1TilingParams ladderParams = {DB_ON, DB_ON, 1, 1, 1};
        LadderMatchStepMNK(ladderParams, l0Try);
        if (IsL1ParamsValid(ladderParams, l0Try)) {
            return l0Try.baseK;
        }
    }
    return 0;
}

void Conv3DBackpropInputV2BaseTiling::CloseL0PingPong(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_OFF;
}

void Conv3DBackpropInputV2BaseTiling::UpdateL0CBufferMode(L0TilingParams& l0Params)
{
    if (l0Params.baseM * l0Params.baseN * ge::GetSizeByDataType(ge::DT_FLOAT) * DB_ON <= platformInfo_.l0_c_size) {
        l0Params.cl0Pbuffer = DB_ON;
    } else {
        l0Params.cl0Pbuffer = DB_OFF;
    }
}

void Conv3DBackpropInputV2BaseTiling::OptimizeL0CBufferMode(CoreTilingParams& coreParams,
                                                            const L1TilingParams& l1Params, L0TilingParams& l0Params)
{
    // L0C双缓冲压缩baseM导致mIter过大时，关闭双缓冲换取更大baseM
    constexpr uint64_t l0cDbToSingleMIterThreshold = 8UL;
    if (l0Params.cl0Pbuffer != DB_ON || l0Params.baseM == 0U || l0Params.baseN == 0U || l0Params.baseK == 0U ||
        coreParams.singleCoreM == 0U || tilingRunInfo_.m0 == 0U || tilingRunInfo_.n0 == 0U) {
        return;
    }
    // 仅覆盖普通卷积（group=1、无splitK/kernelSplit）
    // split/分组路径的分段与缓冲布局均按原baseM规划，事后改baseM/cl0PP会破坏内核布局假设
    if (tilingRunInfo_.enableSplitK || tilingRunInfo_.enableSplitKernelFlag ||
        kernelSplitMode_ != static_cast<uint8_t>(NO_SPLIT_KERNEL) || groupConvMode_ != TILING_GROUP_MODE_ORIGIN) {
        return;
    }
    // fp32/hifloat32下C0搬运字节翻倍，关闭cl0双缓冲后fixpipe串行代价主导
    size_t outputBackpropIndex = OUTPUT_BP_INDEX;
    size_t filterIndex = FILTER_INDEX;
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2 || opType_ == optiling::OpTypeV2::kExtendConvTranspose ||
        opType_ == optiling::OpTypeV2::kExtendConvTransposeV2) {
        outputBackpropIndex = FILTER_INDEX;
        filterIndex = OUTPUT_BP_INDEX;
    }
    if (context_->GetInputDesc(outputBackpropIndex) == nullptr || context_->GetInputDesc(filterIndex) == nullptr ||
        context_->GetOutputDesc(Y_INDEX) == nullptr) {
        return;
    }
    const DtypeFlags dtypeFlags = ComputeDtypeFlags(context_->GetInputDesc(outputBackpropIndex)->GetDataType(),
                                                    context_->GetInputDesc(filterIndex)->GetDataType(),
                                                    context_->GetOutputDesc(Y_INDEX)->GetDataType());
    if (!dtypeFlags.f16flag && !dtypeFlags.bf16flag && !dtypeFlags.hif8flag && !dtypeFlags.fp8e4m3flag) {
        return;
    }
    const uint64_t mIter = Ops::Base::CeilDiv(static_cast<uint64_t>(coreParams.singleCoreM),
                                              static_cast<uint64_t>(l0Params.baseM));
    if (mIter < l0cDbToSingleMIterThreshold) {
        return;
    }

    const uint64_t snappedSM = static_cast<uint64_t>(MAX_BASE_MN);
    const uint64_t groupMUpper = Ops::Base::CeilAlign(tilingRunInfo_.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    // 与SetSingleCoreInfoCore的封顶保持一致：切hkwk（或切hk且wi=1）时baseM上限256，
    // 超限会导致load3d pad超出指令域，且设备侧A1缓冲按baseM分配会引发L1越界
    const bool isBaseMCappedMode = tilingRunInfo_.tilingHkWkMode == TILING_HK_WK ||
                                   (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w == 1U);
    // 对齐目标固定MAX_BASE_MN，仅当整组M不小于该值时允许，保持singleCoreM不超过mValue的既有不变量
    const bool snapSM = !isBaseMCappedMode && snappedSM <= groupMUpper && coreParams.singleCoreM > snappedSM / 2UL &&
                        coreParams.singleCoreM <= snappedSM * 2UL && coreParams.singleCoreM != snappedSM;
    const uint64_t effSingleCoreM = snapSM ? snappedSM : static_cast<uint64_t>(coreParams.singleCoreM);

    // 单缓冲下按L0C/L0A上限取最大baseM，对齐到m0/n0
    const uint64_t l0cMaxNum = platformInfo_.l0_c_size / ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t newBaseM = l0cMaxNum / l0Params.baseN;
    const uint64_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    newBaseM = std::min(newBaseM, l0abMaxNum / l0Params.baseK);
    newBaseM = std::min(newBaseM, static_cast<uint64_t>(MAX_BASE_MN));
    newBaseM = std::min(newBaseM,
                        Ops::Base::CeilAlign(tilingRunInfo_.mValue, static_cast<uint64_t>(tilingRunInfo_.m0)));
    newBaseM = std::min(newBaseM, effSingleCoreM);
    newBaseM = Ops::Base::FloorAlign(newBaseM, static_cast<uint64_t>(tilingRunInfo_.m0));
    newBaseM = Ops::Base::FloorAlign(newBaseM, static_cast<uint64_t>(tilingRunInfo_.n0));
    if (isBaseMCappedMode) {
        newBaseM = std::min(newBaseM, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    }
    if (newBaseM <= static_cast<uint64_t>(l0Params.baseM)) {
        return;
    }
    const uint64_t newMIter = Ops::Base::CeilDiv(effSingleCoreM, newBaseM);
    // mIter缩减不足1/3时（L1/L0A上限把newBaseM压回，如mIter 10->9），迭代收益无法覆盖C0双缓冲损失，保持原tiling
    constexpr uint64_t l0cDbMIterRetainRatioNumer = 2UL;
    constexpr uint64_t l0cDbMIterRetainRatioDenom = 3UL;
    if (newMIter * l0cDbMIterRetainRatioDenom > mIter * l0cDbMIterRetainRatioNumer) {
        return;
    }
    L0TilingParams trial = l0Params;
    trial.cl0Pbuffer = DB_OFF;
    trial.baseM = static_cast<uint32_t>(newBaseM);
    if (!IsL1ParamsValid(l1Params, trial)) {
        return;
    }
    OP_LOGI(opName_, "L0C buffer tradeoff: baseM %u->%u, cl0Pbuffer %u->%u, mIter %lu->%lu", l0Params.baseM,
            trial.baseM, l0Params.cl0Pbuffer, trial.cl0Pbuffer, mIter, newMIter);
    l0Params = trial;
    if (snapSM) {
        OP_LOGI(opName_, "Snap singleCoreM %lu->%lu for A1 load alignment",
                static_cast<uint64_t>(coreParams.singleCoreM), snappedSM);
        coreParams.singleCoreM = snappedSM;
    }
}

void Conv3DBackpropInputV2BaseTiling::OptimizeL1BufferMode(const CoreTilingParams& coreParams, L1TilingParams& l1Params,
                                                           const L0TilingParams& l0Params)
{
    // k/m/n迭代轴均为单次迭代时，A1双缓冲无法掩盖任何加载，关闭以减少L1占用
    if (l1Params.al1Pbuffer != DB_ON || l0Params.baseM == 0U || l0Params.baseN == 0U || l0Params.baseK == 0U ||
        l1Params.stepKa == 0U || coreParams.singleCoreM == 0U || coreParams.singleCoreCin == 0U) {
        return;
    }
    // 同OptimizeL0CBufferMode：仅覆盖普通卷积，split/分组路径缓冲布局不受本模板干预
    if (tilingRunInfo_.enableSplitK || tilingRunInfo_.enableSplitKernelFlag ||
        kernelSplitMode_ != static_cast<uint8_t>(NO_SPLIT_KERNEL) || groupConvMode_ != TILING_GROUP_MODE_ORIGIN) {
        return;
    }
    const uint64_t kIter = Ops::Base::CeilDiv(tilingRunInfo_.kValue,
                                              static_cast<uint64_t>(l1Params.stepKa) * l0Params.baseK);
    const uint64_t mIter = Ops::Base::CeilDiv(static_cast<uint64_t>(coreParams.singleCoreM),
                                              static_cast<uint64_t>(l0Params.baseM));
    const uint64_t nIter = Ops::Base::CeilDiv(static_cast<uint64_t>(coreParams.singleCoreCin),
                                              static_cast<uint64_t>(l0Params.baseN));
    if (kIter == 1UL && mIter == 1UL && nIter == 1UL) {
        OP_LOGI(opName_, "Single k/m/n iter, disable al1 pingpong, kIter=1 mIter=1 nIter=1");
        l1Params.al1Pbuffer = DB_OFF;
    }
}

// InitSearchMemBandwidth: 从平台信息读取基本块搜索所需的带宽与 L2 容量, 填入搜索上下文 ctx。
// 平台信息中未配置核数、HBM/L2 带宽时使用默认值; 未配置 L1 到 L0 的装载速率时使用默认值;
// 未配置 L2 容量时取 0, 装载代价按全部从 HBM 读取估算
void Conv3DBackpropInputV2BaseTiling::InitSearchMemBandwidth(SearchMNContext& ctx) const
{
    std::string aiCoreCntStr;
    std::string ddrRateStr;
    std::string l2RateStr;
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        (void)platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", aiCoreCntStr);
        (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
        (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    }
    // 整个字符串都要被解析为数值, 否则视为无效
    auto toDouble = [](const std::string& str) -> double {
        std::istringstream stream(str);
        double value = 0.0;
        stream >> value;
        return stream.eof() && !stream.fail() ? value : 0.0;
    };
    // 平台信息中缺少核数或带宽时使用默认值, 默认值取 960 族 64 核的规格:
    // 每核每周期 HBM 65 字节、L2 122 字节(1.8GHz 下为 7.5TB/s、14TB/s)
    const double aiCoreCnt = toDouble(aiCoreCntStr);
    const double ddrRate = toDouble(ddrRateStr);
    const double l2Rate = toDouble(l2RateStr);
    if (aiCoreCnt <= 0.0 || ddrRate <= 0.0 || l2Rate <= 0.0) {
        OP_LOGD(opName_, "search bandwidth rates are missing in platform info, default values are used");
    }
    ctx.hbmTotalBytesPerCycle = (aiCoreCnt > 0.0 ? aiCoreCnt : DEFAULT_AI_CORE_CNT) *
                                (ddrRate > 0.0 ? ddrRate : DEFAULT_DDR_BYTES_PER_CYCLE);
    ctx.l2BytesPerCyclePerCore = l2Rate > 0.0 ? l2Rate : DEFAULT_L2_BYTES_PER_CYCLE;
    // L2 容量从平台信息读取(与卷积算子解析阶段的读取方式相同)
    uint64_t l2Size = 0;
    if (platformInfo != nullptr) {
        platformInfo->GetLocalMemSize(fe::LocalMemType::L2, l2Size);
    }
    ctx.l2Size = l2Size;
    std::string l0aRateStr;
    std::string l0bRateStr;
    if (platformInfo != nullptr) {
        (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "l1_to_l0_a_rate", l0aRateStr);
        (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "l1_to_l0_b_rate", l0bRateStr);
    }
    ctx.l0aLoadBytesPerCycle = toDouble(l0aRateStr);
    ctx.l0bLoadBytesPerCycle = toDouble(l0bRateStr);
    if (ctx.l0aLoadBytesPerCycle <= 0.0 || ctx.l0bLoadBytesPerCycle <= 0.0) {
        OP_LOGD(opName_, "l1_to_l0 rates are missing in platform info, default value is used");
        ctx.l0aLoadBytesPerCycle = L0_LOAD_BYTES_PER_CYCLE_DEFAULT;
        ctx.l0bLoadBytesPerCycle = L0_LOAD_BYTES_PER_CYCLE_DEFAULT;
    }
}

// 计算单个任务 (schemeM, schemeN) 从 GM 装入 L1 的 A、B 字节数
void Conv3DBackpropInputV2BaseTiling::CalcSearchTaskBytes(const SearchMNContext& ctx, uint32_t schemeM,
                                                          uint32_t schemeN, uint64_t& aTaskBytes,
                                                          uint64_t& bTaskBytes) const
{
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        // kernel 按 W 内层、H 外层逐个子核处理一个任务, 每个子核的每个 K 分步各自从 GM 搬运一块 A:
        // 行数为该子核 H 方向覆盖的 dedy 行数(每核行数按每行的位置数向下对齐, 与 CalcSearchTotalIter 一致;
        // 子核高大于 1 时多出对应的滑窗重叠行), 列数为 dedy 一整行, 通道数为本次分步的 K 折合的通道数;
        // 对全部 K 分步求和后通道数即为全部 cout
        const uint64_t rowsVirtual = std::max(static_cast<uint64_t>(schemeM) / ctx.splitWi, ONE_U64);
        // 核不小于步长时 H 方向分为两组子核, 否则只有一组(splitHk[1] 为回退值, 不对应真实的子核)
        const uint64_t subKernelNumH = runInfo_.kernel_h > runInfo_.stride_h ?
                                           static_cast<uint64_t>(MAX_SUB_KERNEL_GROUPS_PER_AXIS) :
                                           1U;
        uint64_t subKernelRows = 0;
        for (uint64_t hIdx = 0; hIdx < subKernelNumH; ++hIdx) {
            subKernelRows += rowsVirtual + (ctx.splitHk[hIdx] - 1) * runInfo_.dilation_h;
        }
        const uint64_t coutAlign = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.k0;
        aTaskBytes = runInfo_.stride_w * subKernelRows * runInfo_.dedy_w * coutAlign * dtypeByteL0a_;
    } else {
        // A 为 M 分块切片: 按 dedy 整行向上取整, 每个分步装入部分通道, 全部分步合计为全部 cout
        aTaskBytes = Ops::Base::CeilDiv(static_cast<uint64_t>(schemeM), static_cast<uint64_t>(runInfo_.dedy_w)) *
                     runInfo_.dedy_w * runInfo_.dedy_cout_g * dtypeByteL0a_;
    }
    // B 为 N 分块的全部 K
    bTaskBytes = static_cast<uint64_t>(schemeN) * ctx.kTotal * dtypeByteL0b_;
}

// 计算按 HW 拆分时单个任务的 K 轴计算长度与 K 分步数: K 轴长度为各子核的 K 之和,
// 分步数为各子核的 K 按 baseK 向上取整后求和
uint64_t Conv3DBackpropInputV2BaseTiling::CalcSearchTaskKAxis(const SearchMNContext& ctx, uint32_t baseK,
                                                              uint64_t& subKIterCnt) const
{
    const uint64_t coutAlign = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.k0;
    // 核不小于步长时 H、W 方向各分为两组子核, 否则该方向只有一组(splitHk[1]、splitWk[1] 为回退值)
    const uint64_t subKernelNumH = runInfo_.kernel_h > runInfo_.stride_h ?
                                       static_cast<uint64_t>(MAX_SUB_KERNEL_GROUPS_PER_AXIS) :
                                       1U;
    const uint64_t subKernelNumW = runInfo_.kernel_w > runInfo_.stride_w ?
                                       static_cast<uint64_t>(MAX_SUB_KERNEL_GROUPS_PER_AXIS) :
                                       1U;
    uint64_t kAxis = 0;
    subKIterCnt = 0;
    for (uint64_t hIdx = 0; hIdx < subKernelNumH; ++hIdx) {
        for (uint64_t wIdx = 0; wIdx < subKernelNumW; ++wIdx) {
            const uint64_t subK = coutAlign * ctx.splitHk[hIdx] * ctx.splitWk[wIdx];
            subKIterCnt += Ops::Base::CeilDiv(subK, static_cast<uint64_t>(baseK));
            kAxis += subK;
        }
    }
    return kAxis;
}

// 计算按 HW 拆分时单个任务的输出经 workspace 重排时 AIV 读回的字节数, 不经 workspace 时为 0
uint64_t Conv3DBackpropInputV2BaseTiling::CalcKernelSplitWorkspaceReadBytes(uint32_t baseM, uint32_t baseN) const
{
    // 输出重排需要 UB 同时容纳 4 块"行数 × 对齐后的宽度 × baseN"的数据; 放不下, 或 dx 宽度不是 16 的倍数时,
    // 改为经 workspace 分块重排(判断条件与 UpdateWorkSpaceSize 一致), AIV 需把中间结果从 workspace 读回
    constexpr uint64_t rearrangeBlocks = 4;
    // dx 宽度未按步长对齐时, 每个重排行按步长向上对齐
    const bool isWiUnaligned = runInfo_.dedx_w % runInfo_.stride_w != 0;
    const uint64_t curWi = static_cast<uint64_t>(runInfo_.dedx_w) + (isWiUnaligned ? 1 : 0);
    const uint64_t dtypeRatio = dtypeByteL0c_ == 1 ? TWO_U32 : 1;
    const uint64_t evenWi = Ops::Base::CeilDiv(curWi, static_cast<uint64_t>(runInfo_.stride_w));
    const uint64_t alignWi = Ops::Base::CeilAlign(evenWi, BLOCK_CUBE * dtypeRatio);
    uint64_t hi = Ops::Base::CeilDiv(static_cast<uint64_t>(baseM), evenWi);
    if (isWiUnaligned) {
        ++hi;
    }
    const uint64_t readBytes = hi * alignWi * dtypeByteL0c_ * dtypeRatio * baseN * rearrangeBlocks;
    if (readBytes > platformInfo_.ub_size || curWi % BLOCK_CUBE != 0) {
        return readBytes;
    }
    return 0;
}

// 计算候选方案每核的 MTE2 周期。每类字节的有效速率取其通路上各环节的上限与来源带宽的最小值,
// 周期为字节数除以有效速率; 首读的来源为 HBM, 重读的来源为 L2
uint64_t Conv3DBackpropInputV2BaseTiling::CalcSearchMte2Cycles(const CandidateScheme& cand, const SearchMNContext& ctx,
                                                               uint64_t aTaskBytes, uint64_t bTaskBytes) const
{
    if (ctx.hbmTotalBytesPerCycle <= 0 || ctx.l2BytesPerCyclePerCore <= 0 || cand.schemeTotalIter == 0) {
        return 0;
    }
    const uint64_t layers = ctx.batchDepth * ctx.groupCnt;
    const uint64_t mTiles = Ops::Base::CeilDiv(ctx.hwI, static_cast<uint64_t>(cand.schemeM));
    const uint64_t nTiles = Ops::Base::CeilDiv(ctx.nVal, static_cast<uint64_t>(cand.schemeN));
    // B 每组一份, 组内被各层与各 M 分块共用, 每组首读一次; A 对每个 (batch, group, din, M 分块) 首读一次
    uint64_t bHbmTiles = ctx.groupCnt * nTiles;
    uint64_t aHbmTiles = layers * mTiles;
    uint64_t aL2Tiles = cand.schemeTotalIter > aHbmTiles ? cand.schemeTotalIter - aHbmTiles : 0;
    uint64_t bL2Tiles = cand.schemeTotalIter > bHbmTiles ? cand.schemeTotalIter - bHbmTiles : 0;
    // 与 kernel 的任务遍历顺序一致: 深度方向大于 1、(按 HW 拆分时 H 方向子核数大于 1, 否则核高大于 1)
    // 或 M 分块数多于 N 分块数时 N 在最内层, 否则 M 在最内层
    const bool nInnerLoop = kernelSplitMode_ == KERNEL_SPLIT_HW ?
                                (runInfo_.kernel_d > 1 || runInfo_.kernel_h / runInfo_.stride_h > 1 ||
                                 mTiles > nTiles) :
                                !(runInfo_.kernel_d <= 1 && runInfo_.kernel_h <= 1 && mTiles <= nTiles);
    if (nInnerLoop) {
        // N 在最内层时每处理完一个 M 分块会读遍该组的 B, 要求该组的 B 切片常驻 L2
        if (ctx.nVal * ctx.kTotal * dtypeByteL0b_ > ctx.l2Size) {
            bHbmTiles = cand.schemeTotalIter;
            bL2Tiles = 0;
        }
    } else if (mTiles * aTaskBytes > ctx.l2Size) {
        // M 在最内层时每处理完一个 N 分块会读遍该层的 A, 要求该层的 A 分块常驻 L2
        aHbmTiles = cand.schemeTotalIter;
        aL2Tiles = 0;
    }
    const double engineRate = static_cast<double>(MTE2_ENGINE_BYTES_PER_CYCLE);
    // HBM 带宽按参与计算的核数均分
    const double hbmRate = ctx.hbmTotalBytesPerCycle /
                           static_cast<double>(std::min<uint64_t>(coreNum_, cand.schemeTotalIter));
    const double l2Rate = ctx.l2BytesPerCyclePerCore;
    const double aCycles = static_cast<double>(aHbmTiles) * aTaskBytes / std::min(engineRate, hbmRate) +
                           static_cast<double>(aL2Tiles) * aTaskBytes / std::min(engineRate, l2Rate);

    // 搜索不在 C04 模式下进行。group 扩维时 B 由 AIV 从 GM 搬到 UB、再从 UB 连续写入 L1;
    // 其余情况 B 由 MTE2 直接写入 L1
    const bool isBUbStaged = groupConvMode_ == TILING_GROUP_MODE_ENLARGE;
    const double bLastStageRate = static_cast<double>(isBUbStaged ? UB_TO_L1_BYTES_PER_CYCLE :
                                                                    MTE2_ENGINE_BYTES_PER_CYCLE);
    // B 未经 UB 中转时, L1 写入分两种: 相邻 C0 块在目标地址中连续时每个源行整段写入, 受来源带宽约束;
    // 否则每个源行被拆成多个 32 字节块跨步写入 L1, 由 L1 跨步写入吞吐决定(与 kernel 的 LoadGmDataToB1
    // 分发一致)。整段写入的路径: 权重为 fractal 格式, 输入为 FRACTAL_Z 格式且未开前置转置, 开启前置转置,
    // 卷积核为 1x1x1, 或权重为 NDHWC 且处于 kernel 拆分模式 / B2 为只逆序模式(fp32/hf32、group 扩维,
    // 或 baseN 不小于卷积核平面大小)
    const bool isNdFilter = static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_NDHWC;
    const uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    const bool isB2ReverseOnly = groupConvMode_ == TILING_GROUP_MODE_ENLARGE || tilingRunInfo_.enableVecTransFlag ||
                                 static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT) ||
                                 static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8) ||
                                 (isNdFilter && cand.schemeN >= kernelHW);
    const bool isBContiguous = !isBUbStaged &&
                               (IsLoadB1FractalZ() ||
                                (!tilingRunInfo_.enableVecTransFlag &&
                                 static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.outBackpropFormat)) ==
                                     ge::FORMAT_FRACTAL_Z) ||
                                tilingRunInfo_.enableVecTransFlag ||
                                static_cast<uint64_t>(runInfo_.kernel_d) * kernelHW == 1 ||
                                (isNdFilter && (kernelSplitMode_ != 0 || isB2ReverseOnly)));
    double bCycles = 0.0;
    if (!isBUbStaged && !isBContiguous) {
        bCycles = static_cast<double>(cand.schemeTotalIter) * bTaskBytes /
                  static_cast<double>(L1_STRIDED_WRITE_BYTES_PER_CYCLE);
    } else {
        bCycles = static_cast<double>(bHbmTiles) * bTaskBytes / std::min({engineRate, hbmRate, bLastStageRate}) +
                  static_cast<double>(bL2Tiles) * bTaskBytes / std::min({engineRate, l2Rate, bLastStageRate});
    }
    // B 不经 UB 中转时与 A 同由 AIC 的 MTE2 串行搬运, 周期相加; 经 UB 中转时由 AIV 搬运, 与 A 并行, 取较大者
    const double totalCycles = isBUbStaged ? std::max(aCycles, bCycles) : aCycles + bCycles;
    // 按负载最多的核计算: 任务数不是核数的整数倍时各核任务数不等, 平均值会低估任务多的核
    const uint64_t tasksPerCore = Ops::Base::CeilDiv(cand.schemeTotalIter, static_cast<uint64_t>(coreNum_));
    const double cyclesPerTask = totalCycles / static_cast<double>(cand.schemeTotalIter);
    const double perCoreCycles = std::ceil(cyclesPerTask * static_cast<double>(tasksPerCore));
    // 结果为非负的有限值; 超出 uint64 表示范围时取可表示的最大值
    const double maxCycles = static_cast<double>(std::numeric_limits<int64_t>::max());
    return static_cast<uint64_t>(std::clamp(perCoreCycles, 0.0, maxCycles));
}

/*
 * SearchOptimalBaseMN —— 搜索最优的 (baseM, baseN) 组合
 *
 * 整体思路：
 *   1. 计算搜索上下文（hwI / nVal / batchDepth 等）和自适应 blockLimit
 *   2. 判断是否需要搜索：
 *      - B 矩阵全载时直接返回
 *      - 初始方案完美分核（totalIter % coreNum == 0，按真实任务数）时直接返回
 *   3. 在 BIG_BLOCK_SIZE_LIMIT 约束下遍历 baseM×baseN（按 m0/n0 步长），
 *      通过 IsBetterSearchScheme 选出最优方案
 */
void Conv3DBackpropInputV2BaseTiling::SearchOptimalBaseMN(uint32_t& baseM, uint32_t& baseN,
                                                          const L0TilingParams& l0Params)
{
    // B矩阵全载时不搜索
    if (tilingRunInfo_.enableFullLoadTiling) {
        return;
    }
    SearchMNContext ctx;
    ctx.preferLargeM = (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w > 1);
    ctx.hwI = Ops::Base::CeilAlign(tilingRunInfo_.mValue, static_cast<uint64_t>(tilingRunInfo_.m0));
    ctx.nVal = tilingRunInfo_.nValue;
    ctx.batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    ctx.groupCnt = static_cast<uint64_t>(runInfo_.real_g);
    ctx.dedxW = static_cast<uint64_t>(runInfo_.dedx_w);
    ctx.splitWi = (kernelSplitMode_ == KERNEL_SPLIT_HW) ?
                      static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_w, runInfo_.stride_w)) :
                      0;
    InitSearchMemBandwidth(ctx);
    ctx.kTotal = tilingRunInfo_.kValue;
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        // KERNEL_SPLIT_HW: hwI 为按步长折算后的虚拟 M 轴
        uint64_t splitHiWi = static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_h, runInfo_.stride_h)) *
                             Ops::Base::CeilDiv(runInfo_.dedx_w, runInfo_.stride_w);
        ctx.hwI = splitHiWi;
        // 子核尺寸与 kernel 侧一致: 每个方向按步长分成两组, 第二组不足一个步长时取第一组的尺寸
        const uint64_t hkUp = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.kernel_h),
                                                 static_cast<uint64_t>(runInfo_.stride_h));
        const uint64_t wkUp = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.kernel_w),
                                                 static_cast<uint64_t>(runInfo_.stride_w));
        const uint64_t hkDown = static_cast<uint64_t>(runInfo_.kernel_h) - hkUp;
        const uint64_t wkDown = static_cast<uint64_t>(runInfo_.kernel_w) - wkUp;
        ctx.splitHk[0] = hkUp;
        ctx.splitHk[1] = hkDown == 0 ? hkUp : hkDown;
        ctx.splitWk[0] = wkUp;
        ctx.splitWk[1] = wkDown == 0 ? wkUp : wkDown;
        // 一个任务沿 N 方向的全部 K: 各子核的权重 tap 之和乘以 cout, 即卷积核的 tap 总数乘以 cout
        const uint64_t coutAlign = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * tilingRunInfo_.k0;
        ctx.kTotal = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * coutAlign;
    } else if (kernelSplitMode_ == KERNEL_SPLIT_H) {
        // KERNEL_SPLIT_H: hwI 为 H 切分后的虚拟视图(仅按 stride_h 切, W 不切)
        ctx.hwI = static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_h, runInfo_.stride_h)) * runInfo_.dedx_w;
    }
    uint64_t initTotalIter = CalcSearchTotalIter(ctx, baseM, baseN);
    uint64_t initTasksPerCore = (initTotalIter + coreNum_ - 1) / coreNum_;
    // 完美分核：totalIter 是 coreNum 的整数倍且无尾块浪费，不进行后续搜索
    if (initTotalIter > 0 && initTotalIter % static_cast<uint64_t>(coreNum_) == 0) {
        return;
    }
    // mValue<256 且 nValue>256 时允许 initTasksPerCore+1，寻找更均衡的方案
    uint64_t maxTasksPerCore = initTasksPerCore;
    if (((tilingRunInfo_.mValue < BASIC_BLOCK_SIZE_256 && tilingRunInfo_.nValue > BASIC_BLOCK_SIZE_256)) ||
        (initTasksPerCore == 1 && kernelSplitMode_ != KERNEL_SPLIT_HW)) {
        maxTasksPerCore = initTasksPerCore + 1;
    }
    // 动态调整轮次上界：原轮次大于 1 且尾轮使用的核数小于等于总核数的一半时，轮次上界加一，
    // 允许搜索通过缩小基本块多跑一轮，换取更均衡的分核；单轮方案不拆分
    if (initTotalIter > 0 && initTasksPerCore > 1) {
        uint64_t tailRoundCores = initTotalIter - (initTasksPerCore - 1) * static_cast<uint64_t>(coreNum_);
        if (tailRoundCores <= static_cast<uint64_t>(coreNum_) / TAIL_ROUND_HALF_DIVISOR) {
            maxTasksPerCore = initTasksPerCore + 1;
        }
    }
    // 极端shape 不放宽轮次
    if (ctx.hwI <= tilingRunInfo_.m0 || ctx.nVal <= tilingRunInfo_.n0) {
        maxTasksPerCore = initTasksPerCore;
    }
    CandidateScheme best = DoSearchWithBlockLimit(ctx, baseM, baseN, BIG_BLOCK_SIZE_LIMIT, l0Params, maxTasksPerCore);
    // 搜索失败(两者任一为 0)时保留搜索前的 baseM/baseN,避免下发非法 tiling
    if (best.schemeM != 0 && best.schemeN != 0) {
        baseM = best.schemeM;
        baseN = best.schemeN;
    }
}

/*
 * CalcSearchTotalIter —— 计算给定 (tryM, tryN) 下的总迭代次数
 *
 * totalIter = batchDepth × groupCnt × ceilDiv(hwI, singleCoreM) × ceilDiv(nVal, tryN)
 *   - KernelSplit HW 模式下 singleCoreM 按 splitWi 向下对齐
 *   - 非 KernelSplit 且任务不足以填满所有核时，按 m0 对齐 singleCoreM 减少碎片搬运
 */
uint64_t Conv3DBackpropInputV2BaseTiling::CalcSearchTotalIter(const SearchMNContext& ctx, uint32_t tryM,
                                                              uint32_t tryN) const
{
    uint64_t singleCoreM = static_cast<uint64_t>(tryM);
    // KernelSplit HW: 参考 splitWi 将 singleCoreM 向下对齐到 splitWi 倍数
    if (ctx.splitWi > 0) {
        singleCoreM = (singleCoreM / ctx.splitWi) * ctx.splitWi;
        if (singleCoreM == 0) {
            singleCoreM = static_cast<uint64_t>(tilingRunInfo_.m0);
        }
    }
    uint64_t mCnt = Ops::Base::CeilDiv(ctx.hwI, singleCoreM);
    uint64_t nCnt = Ops::Base::CeilDiv(ctx.nVal, static_cast<uint64_t>(tryN));
    uint64_t rawTotal = ctx.batchDepth * ctx.groupCnt * mCnt * nCnt;
    // 总任务数不足以填满所有核时，按 m0 对齐 singleCoreM 以减少碎片
    if (ctx.splitWi == 0 && rawTotal <= static_cast<uint64_t>(coreNum_) && ctx.dedxW > 0) {
        uint64_t realSCM = Ops::Base::CeilAlign(ctx.hwI / mCnt, static_cast<uint64_t>(tilingRunInfo_.m0));
        mCnt = Ops::Base::CeilDiv(ctx.hwI, realSCM);
    }
    uint64_t total = ctx.batchDepth * ctx.groupCnt * mCnt * nCnt;
    return total;
}

/*
 * CheckSearchL0Constraint —— 检查候选 (tryM, tryN) 是否满足 L0 Buffer 空间约束
 *
 * 约束条件（任一不满足则返回 false）：
 *   1. tryM ≤ L0A 能容纳的最大 M（L0A_SIZE / (k0 × al0Pbuffer × dtypeByte)）
 *   2. tryN ≤ L0B 能容纳的最大 N（L0AB_SIZE / (k0 × bl0Pbuffer × dtypeByte)）
 *   3. tryM × tryN ≤ L0C 有效上限（物理容量 ≥ BIG_BLOCK 时直接用物理容量，否则扣除 ping-pong 帧数）
 *   4. tryM × tryN ≤ blockLimit（自适应或 BIG 分块约束）
 *   5. tryM ≤ CeilAlign(hwI, m0)（不超出按 m0 对齐后的 M 维范围）
 *   6. tryN ≤ nVal（不超出实际 N 维范围）
 */
bool Conv3DBackpropInputV2BaseTiling::CheckSearchL0Constraint(const SearchMNContext& ctx, uint32_t tryM, uint32_t tryN,
                                                              uint64_t blockLimit, const L0TilingParams& l0Params) const
{
    uint32_t l0cPhysicalMax = static_cast<uint32_t>(platformInfo_.l0_c_size / ge::GetSizeByDataType(ge::DT_FLOAT));
    // L0C 有效上限按 ping-pong 帧数折算, 与 AdjustBaseMWhenSmallN 等处的 l0_c_size/cl0Pbuffer 口径一致
    uint32_t l0cMaxNum = (l0cPhysicalMax >= BIG_BLOCK_SIZE_LIMIT * l0Params.cl0Pbuffer) ?
                             l0cPhysicalMax / l0Params.cl0Pbuffer :
                             std::min(l0cPhysicalMax / l0Params.cl0Pbuffer,
                                      static_cast<uint32_t>(SMALL_BLOCK_SIZE_LIMIT));
    uint32_t maxL0ABaseM = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.al0Pbuffer * dtypeByteL0a_);
    uint32_t maxL0BBaseN = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.bl0Pbuffer * dtypeByteL0b_);
    uint64_t tryMN = static_cast<uint64_t>(tryM) * tryN;
    if (tryM > maxL0ABaseM || tryN > maxL0BBaseN || tryMN > l0cMaxNum || tryMN > blockLimit ||
        tryM > Ops::Base::CeilAlign(ctx.hwI, static_cast<uint64_t>(tilingRunInfo_.m0)) || tryN > ctx.nVal) {
        return false;
    }
    return true;
}

/*
 * CalcMaxBaseK —— 计算 baseK：L0A/L0B 单 buffer 能容纳的最大 K 元素数（kValue 上限保护）
 */
uint32_t Conv3DBackpropInputV2BaseTiling::CalcMaxBaseK(uint32_t baseM, uint32_t baseN,
                                                       const L0TilingParams& l0Params) const
{
    // baseK 上限需同时满足 L0A(baseM 侧)与 L0B(baseN 侧)容量, 取两侧预算的较小者
    uint32_t l0aMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t l0bMaxNum = platformInfo_.l0_ab_size / l0Params.bl0Pbuffer / dtypeByteL0b_;
    uint32_t maxBaseK = std::max(std::min(l0aMaxNum / baseM, l0bMaxNum / baseN) / tilingRunInfo_.k0, ONE_U32) *
                        tilingRunInfo_.k0;
    maxBaseK = std::min(static_cast<uint64_t>(maxBaseK), tilingRunInfo_.kValue);
    uint32_t ret = maxBaseK < tilingRunInfo_.k0 ? tilingRunInfo_.k0 : maxBaseK;
    return ret;
}

/*
 * IsBetterSearchScheme —— 判断候选方案 cand 是否优于当前最优方案 best
 *
 * 优先级（从高到低）：
 *   (1) 轮次相同：waste → workload → KTaskCnt → baseM
 *       - waste 小者更优（尾块浪费少）
 *       - workload 小者更优（先粗算 baseM×baseN，再精算，翻转时回退粗算）
 *       - KTaskCnt×tasksPerCore 小者更优
 *       - baseM：fp32&!hf32 选更大；否则按 preferLargeM 取 512/256 阈值，
 *         一个≤阈值另一个不满足选满足的，都满足/都不满足选更大
 *   (2) 轮次不同：workload → KTaskCnt → waste → 轮次（少者更优）
 */
bool Conv3DBackpropInputV2BaseTiling::IsBetterSearchScheme(const CandidateScheme& cand, const CandidateScheme& best,
                                                           const SearchMNContext& ctx,
                                                           const L0TilingParams& l0Params) const
{
    uint64_t candTasksPerCore = (cand.schemeTotalIter + coreNum_ - 1) / coreNum_;
    uint64_t bestTasksPerCore = (best.schemeTotalIter + coreNum_ - 1) / coreNum_;

    // 公共计算
    uint64_t candWaste = candTasksPerCore * coreNum_ - cand.schemeTotalIter;
    uint64_t bestWaste = bestTasksPerCore * coreNum_ - best.schemeTotalIter;
    // 缓存 baseK，避免下游重复调用 CalcMaxBaseK
    uint32_t candBaseK = CalcMaxBaseK(cand.schemeM, cand.schemeN, l0Params);
    uint32_t bestBaseK = CalcMaxBaseK(best.schemeM, best.schemeN, l0Params);
    // K 轴任务数 = ceilDiv(kValue, baseK)
    uint64_t candKTaskCnt = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(candBaseK));
    uint64_t bestKTaskCnt = Ops::Base::CeilDiv(tilingRunInfo_.kValue, static_cast<uint64_t>(bestBaseK));
    // 每个任务的 K 分步数: 整块 K 按 baseK 向上取整
    uint64_t candSubKIterCnt = candKTaskCnt;
    uint64_t bestSubKIterCnt = bestKTaskCnt;
    // workload = tasksPerCore × blockCompute × kAxisCompute, kAxisCompute = min(kTaskCnt×baseK, kValue)
    uint64_t candKAxisCompute = std::min(candKTaskCnt * candBaseK, tilingRunInfo_.kValue);
    uint64_t bestKAxisCompute = std::min(bestKTaskCnt * bestBaseK, tilingRunInfo_.kValue);
    if (kernelSplitMode_ == KERNEL_SPLIT_HW) {
        candKAxisCompute = CalcSearchTaskKAxis(ctx, candBaseK, candSubKIterCnt);
        bestKAxisCompute = CalcSearchTaskKAxis(ctx, bestBaseK, bestSubKIterCnt);
    }
    uint64_t candWorkload = candTasksPerCore * cand.schemeM * cand.schemeN * candKAxisCompute;
    uint64_t bestWorkload = bestTasksPerCore * best.schemeM * best.schemeN * bestKAxisCompute;
    // 代价模型在常规模式与按 HW 拆分时生效: 代价为计算时间与 MTE2 装载时间折算为周期后的较大者
    // (两者重叠流水, 时长由较慢一侧决定), 装载周期的计算见 CalcSearchMte2Cycles;
    // 按 HW 拆分时向量核重排输出的时间也参与取较大者。
    // 装载速率的上限为芯片微架构属性, 各代不同; 搜索仅在 IsSocVersion960() 的
    // AdjustBaseMNK 门控下调用, 代价模型的作用范围即由此限定, 其余芯片不受影响。
    // 按 HW 拆分时任务数按虚拟 M 轴统计, 计算量与装载字节按各子核累加(见 CalcSearchTaskBytes);
    // 按 H 拆分的每核 M 轴与装载口径不同, 退化为 workload 比较。
    uint64_t candCost = candWorkload;
    uint64_t bestCost = bestWorkload;
    uint64_t candBTaskBytesForRule = 0;
    uint64_t bestBTaskBytesForRule = 0;
    const bool costModelActive = kernelSplitMode_ == 0 || kernelSplitMode_ == KERNEL_SPLIT_HW;
    if (costModelActive) {
        const uint64_t cubeMacsPerCycle = BLOCK_CUBE * BLOCK_CUBE * BLOCK_CUBE * 2 / dtypeByteL0b_;
        uint64_t candATaskBytes = 0;
        uint64_t candBTaskBytes = 0;
        uint64_t bestATaskBytes = 0;
        uint64_t bestBTaskBytes = 0;
        CalcSearchTaskBytes(ctx, cand.schemeM, cand.schemeN, candATaskBytes, candBTaskBytes);
        CalcSearchTaskBytes(ctx, best.schemeM, best.schemeN, bestATaskBytes, bestBTaskBytes);
        candBTaskBytesForRule = candBTaskBytes;
        bestBTaskBytesForRule = bestBTaskBytes;
        const uint64_t candMte2Cycles = CalcSearchMte2Cycles(cand, ctx, candATaskBytes, candBTaskBytes);
        const uint64_t bestMte2Cycles = CalcSearchMte2Cycles(best, ctx, bestATaskBytes, bestBTaskBytes);
        // 每个 K 分步的时长取三者的最大值: 矩阵乘时长、L0 搬运时长、分步时长下限。L0 双缓冲下本分步的 L0 搬运与
        // 上一分步的矩阵乘并行, L0A 与 L0B 两侧并行装载, 搬运时长取两侧的较大者; 分步时长下限用于避免选到
        // 矩阵乘过短的分步, 防止矩阵乘断流
        // 按负载最多的核估算, 该核上的每个任务都按整块的耗时计算: 尾块任务的矩阵乘、装载、标量准备和同步的耗时
        // 与整块接近, 不按尾块的行数、列数折算
        auto cubeCycles = [this, &ctx, &cubeMacsPerCycle](const CandidateScheme& scheme, uint64_t tasksPerCore,
                                                          uint64_t subKIterCnt, uint32_t baseK) -> uint64_t {
            const uint64_t alignedM = ctx.splitWi > 0 ?
                                          std::max(static_cast<uint64_t>(scheme.schemeM) / ctx.splitWi, ONE_U64) *
                                              ctx.splitWi :
                                          static_cast<uint64_t>(scheme.schemeM);
            const double blockM = static_cast<double>(alignedM);
            const double blockN = static_cast<double>(scheme.schemeN);
            const double l0LoadCycles = std::max(blockM * baseK * dtypeByteL0a_ / ctx.l0aLoadBytesPerCycle,
                                                 blockN * baseK * dtypeByteL0b_ / ctx.l0bLoadBytesPerCycle);
            const double stepCycles = std::max({blockM * blockN * baseK / cubeMacsPerCycle + K_ITER_ISSUE_CYCLES,
                                                l0LoadCycles, static_cast<double>(K_ITER_MIN_CYCLES)});
            return static_cast<uint64_t>(std::ceil(tasksPerCore * subKIterCnt * stepCycles));
        };
        const uint64_t candCubeCycles = cubeCycles(cand, candTasksPerCore, candSubKIterCnt, candBaseK);
        const uint64_t bestCubeCycles = cubeCycles(best, bestTasksPerCore, bestSubKIterCnt, bestBaseK);
        candCost = std::max(candCubeCycles, candMte2Cycles);
        bestCost = std::max(bestCubeCycles, bestMte2Cycles);
        if (kernelSplitMode_ == KERNEL_SPLIT_HW && ctx.kTotal > 0) {
            // 按 HW 拆分时每个任务的输出由向量核重排后写出, 与计算核的装载和计算并行, 每核耗时取三者的较大者。
            // 每次重排的耗时为固定开销与按有效速率搬运的字节数之和, 与 IsPreferKernelSplitHOverHW 的计算方式一致:
            // 不经过 workspace 时结果从 UB 写回; 经过 workspace 时先从 workspace 读回, 且各子核的结果交错写出,
            // 写回粒度更细, 有效速率更低。
            // 不经过 workspace 时每次重排的字节数按一块输出在各个子核之间均分计算
            const uint64_t subKernelNum = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.kernel_h),
                                                             static_cast<uint64_t>(runInfo_.stride_h)) *
                                          Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.kernel_w),
                                                             static_cast<uint64_t>(runInfo_.stride_w));
            const uint64_t realPositions = static_cast<uint64_t>(runInfo_.stride_h) * runInfo_.stride_w;
            auto vectorCycles = [this, &realPositions, &subKernelNum](const CandidateScheme& scheme,
                                                                      uint64_t tasksPerCore) -> uint64_t {
                const uint64_t workSpaceReadBytes = CalcKernelSplitWorkspaceReadBytes(scheme.schemeM, scheme.schemeN);
                const bool useWorkSpace = workSpaceReadBytes > 0;
                const uint64_t directRearrangeBytes = static_cast<uint64_t>(scheme.schemeM) * scheme.schemeN *
                                                      dtypeByteL0c_ * realPositions;
                const double unitBytes = static_cast<double>(useWorkSpace ? workSpaceReadBytes : directRearrangeBytes) /
                                         static_cast<double>(subKernelNum);
                const double rearrangeCycles = useWorkSpace ?
                                                   KSW_REARRANGE_FIXED_CYCLES + unitBytes / KSW_READ_BYTES_PER_CYCLE +
                                                       unitBytes / KSW_WRITE_BYTES_PER_CYCLE :
                                                   KS_REARRANGE_FIXED_CYCLES +
                                                       unitBytes / KS_REARRANGE_WRITE_BYTES_PER_CYCLE;
                return static_cast<uint64_t>(std::ceil(tasksPerCore * subKernelNum * rearrangeCycles));
            };
            candCost = std::max(candCost, vectorCycles(cand, candTasksPerCore));
            bestCost = std::max(bestCost, vectorCycles(best, bestTasksPerCore));
        }
    }
    bool isFp32NoHf32 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT) &&
                        !runInfo_.hf32_flag;
    // 代价比较(代价模型生效且两者代价不等时): 代价相近(相差不超过 2%)时优先空闲核位数少的方案, 因为代价的
    // 估算精度有限, 相近时任务分配更均衡的方案更可靠; 其余情况代价小者更优
    auto isBetterByCost = [this, &costModelActive, &candTasksPerCore, &bestTasksPerCore, &cand, &best,
                           &candBTaskBytesForRule, &bestBTaskBytesForRule, &candCost, &bestCost]() -> bool {
        if (!costModelActive) {
            return candCost < bestCost;
        }
        // 两个方案每个核的计算量与 B 搬运量都相同、只是任务的划分粒度不同时, 每核任务数少的方案更优:
        // 每个任务的装载与标量准备开销随任务数累加, 与带宽参数无关
        if (candTasksPerCore != bestTasksPerCore &&
            candTasksPerCore * cand.schemeM * cand.schemeN == bestTasksPerCore * best.schemeM * best.schemeN &&
            candTasksPerCore * candBTaskBytesForRule == bestTasksPerCore * bestBTaskBytesForRule) {
            return candTasksPerCore < bestTasksPerCore;
        }
        constexpr uint64_t nearCostDenom = 50;
        const uint64_t costDiff = candCost > bestCost ? candCost - bestCost : bestCost - candCost;
        if (costDiff * nearCostDenom > bestCost) {
            return candCost < bestCost;
        }
        const uint64_t candWaste = candTasksPerCore * coreNum_ - cand.schemeTotalIter;
        const uint64_t bestWaste = bestTasksPerCore * coreNum_ - best.schemeTotalIter;
        if (candWaste != bestWaste) {
            return candWaste < bestWaste;
        }
        return candCost < bestCost;
    };

    // (1) 轮次相同：代价(代价模型生效时) → waste → 极小块过滤 → workload → KTaskCnt → baseM
    if (candTasksPerCore == bestTasksPerCore) {
        // 代价模型已计入每核任务数与装载量, 空闲核位数与整除对齐只在代价相同时参与比较
        if (candCost != bestCost) {
            return isBetterByCost();
        }
        if (candWaste != bestWaste) {
            return candWaste < bestWaste;
        }
        // 优选 baseM 整除 hwI 且 baseN 整除 nVal 的方案（无尾部碎片）
        // 按 HW 拆分时每核行数先按 splitWi 向下对齐再切任务(与 CalcSearchTotalIter 一致), 整除判断用对齐后的行数
        auto rowsPerCore = [&ctx](uint32_t schemeM) -> uint64_t {
            return ctx.splitWi > 0 ? std::max(static_cast<uint64_t>(schemeM) / ctx.splitWi, ONE_U64) * ctx.splitWi :
                                     static_cast<uint64_t>(schemeM);
        };
        // 候选方案的 baseM、baseN 在搜索范围内不为 0, 取余前仍先判断, 避免除零
        const uint64_t candRows = rowsPerCore(cand.schemeM);
        const uint64_t bestRows = rowsPerCore(best.schemeM);
        const bool candAligned = candRows != 0 && cand.schemeN != 0 && ctx.hwI % candRows == 0 &&
                                 ctx.nVal % static_cast<uint64_t>(cand.schemeN) == 0;
        const bool bestAligned = bestRows != 0 && best.schemeN != 0 && ctx.hwI % bestRows == 0 &&
                                 ctx.nVal % static_cast<uint64_t>(best.schemeN) == 0;
        if (candAligned != bestAligned) {
            return candAligned;
        }
        // 极小块过滤：baseM*baseN*baseK ≤ 1024*64*k0 时受 scalar bound 限制，
        // 若仅一方极小则选另一方，都极小或都不极小则继续比较
        constexpr uint64_t tinyBlockVolLimit = 1024UL * 64UL;
        uint64_t tinyThreshold = tinyBlockVolLimit * static_cast<uint64_t>(tilingRunInfo_.k0);
        uint64_t candBlockVol = static_cast<uint64_t>(cand.schemeM) * cand.schemeN * candBaseK;
        uint64_t bestBlockVol = static_cast<uint64_t>(best.schemeM) * best.schemeN * bestBaseK;
        bool candTiny = (candBlockVol <= tinyThreshold);
        bool bestTiny = (bestBlockVol <= tinyThreshold);
        if (candTiny != bestTiny && candBaseK != bestBaseK && !isFp32NoHf32) {
            return !candTiny;
        }
        if (candKTaskCnt != bestKTaskCnt) {
            if (candKTaskCnt * candTasksPerCore < bestKTaskCnt * bestTasksPerCore) {
                return true;
            }
        }
        // KTaskCnt 相同：fp32&!hf32 选更大 baseM；非 fp32&!hf32 时，
        // preferLargeM 用 512 阈值，!preferLargeM 用 256 阈值：
        //   一个满足≤阈值另一个不满足 → 选满足的；都满足 → 选较大；都不满足 → 选较大
        if (cand.schemeM != best.schemeM) {
            if (isFp32NoHf32) {
                return cand.schemeM > best.schemeM;
            }
            constexpr uint32_t thresholdLarge = BASIC_BLOCK_SIZE_512;
            constexpr uint32_t thresholdSmall = BASIC_BLOCK_SIZE_256;
            uint32_t threshold = (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w > 1) ? thresholdLarge :
                                                                                                   thresholdSmall;
            bool candWithin = cand.schemeM <= threshold;
            bool bestWithin = best.schemeM <= threshold;
            if (candWithin != bestWithin) {
                return candWithin;
            }
            return cand.schemeM > best.schemeM;
        }
        return false;
    }

    // (2) 轮次不同：代价(相近时优先空闲核位数少者) → waste → KTaskCnt → 轮次
    // waste(空闲核槽数)优先于 KTaskCnt: 多轮方案若尾轮利用率更差, 不应仅凭 K 迭代次数少而胜出
    if (candCost != bestCost) {
        return isBetterByCost();
    }
    if (candWaste != bestWaste) {
        return candWaste < bestWaste;
    }
    if (candBaseK != bestBaseK) {
        if (candKTaskCnt * candTasksPerCore < bestKTaskCnt * bestTasksPerCore) {
            return true;
        }
    }
    return candTasksPerCore < bestTasksPerCore;
}

/*
 * DoSearchWithBlockLimit —— 在 blockLimit 约束下搜索最优 (baseM, baseN)
 *
 * baseM/baseN 按 m0/n0 步长在 [minBaseM, maxBaseM] × [minBaseN, maxBaseN] 范围内
 * 从大到小遍历，通过 IsBetterSearchScheme 选出最优方案。
 * splitWi 对齐在 CalcSearchTotalIter 内部处理，搜索覆盖所有可切出的 baseM。
 */
Conv3DBackpropInputV2BaseTiling::CandidateScheme Conv3DBackpropInputV2BaseTiling::DoSearchWithBlockLimit(
    const SearchMNContext& ctx, uint32_t baseM, uint32_t baseN, uint64_t blockLimit, const L0TilingParams& l0Params,
    uint64_t maxTasksPerCore) const
{
    constexpr uint32_t searchMinBlock = 64;
    uint32_t m0 = tilingRunInfo_.m0;
    uint32_t n0 = tilingRunInfo_.n0;
    uint32_t minBaseM = (ctx.hwI < searchMinBlock) ?
                            static_cast<uint32_t>(Ops::Base::CeilAlign(ctx.hwI, static_cast<uint64_t>(m0))) :
                            searchMinBlock;
    uint32_t minBaseN = (ctx.nVal < searchMinBlock) ?
                            static_cast<uint32_t>(Ops::Base::CeilAlign(ctx.nVal, static_cast<uint64_t>(n0))) :
                            searchMinBlock;
    // baseM/baseN 搜索范围上界，按 m0/n0 对齐
    uint32_t maxBaseM = static_cast<uint32_t>(Ops::Base::CeilAlign(ctx.hwI, static_cast<uint64_t>(m0)));
    uint32_t maxBaseN = static_cast<uint32_t>(Ops::Base::CeilAlign(ctx.nVal, static_cast<uint64_t>(n0)));
    // DAV_9201 且 cin 超过门限值时限制搜索上界 baseM<=512，避免 baseM 过大导致 baseK 被压低
    constexpr uint32_t largeCinLimit = 64;
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch == NpuArch::DAV_9201 &&
        runInfo_.dedx_cin > largeCinLimit) {
        maxBaseM = std::min(maxBaseM, BASIC_BLOCK_SIZE_512);
    }

    // 预计算 L0 约束不变量，避免内层循环重复调用 CheckSearchL0Constraint
    uint32_t l0cPhysicalMax = static_cast<uint32_t>(platformInfo_.l0_c_size / ge::GetSizeByDataType(ge::DT_FLOAT));
    uint32_t l0cMaxNum = (l0cPhysicalMax >= BIG_BLOCK_SIZE_LIMIT * l0Params.cl0Pbuffer) ?
                             l0cPhysicalMax / l0Params.cl0Pbuffer :
                             std::min(l0cPhysicalMax / l0Params.cl0Pbuffer,
                                      static_cast<uint32_t>(SMALL_BLOCK_SIZE_LIMIT));
    uint32_t maxL0BBaseN = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.bl0Pbuffer * dtypeByteL0b_);
    // L0A 单帧能容纳的最大 baseM：baseM 超过该值时 baseK×baseM×dtypeA×al0Pbuffer 放不进 L0A，
    // 搜索候选必须显式受限（L0C/blockLimit 口径的上界可大于它，不能互相替代）
    uint32_t maxL0ABaseM = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.al0Pbuffer * dtypeByteL0a_);

    CandidateScheme initScheme{baseM, baseN, CalcSearchTotalIter(ctx, baseM, baseN)};
    bool limitBaseN256Init = (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w == 1) &&
                             (baseN > BASIC_BLOCK_SIZE_256);
    bool initSchemeValid = (static_cast<uint64_t>(baseM) * baseN <= blockLimit) && !limitBaseN256Init &&
                           CheckSearchL0Constraint(ctx, baseM, baseN, blockLimit, l0Params);
    CandidateScheme best = initSchemeValid ? initScheme : CandidateScheme{0, 0, UINT64_MAX};
    bool bestInitialized = initSchemeValid;
    // hkwkdk=1 时约束 baseN <= 256
    bool limitBaseN256 = (runInfo_.kernel_d * runInfo_.kernel_h * runInfo_.kernel_w == 1);
    if (limitBaseN256) {
        maxBaseN = std::min(maxBaseN, BASIC_BLOCK_SIZE_256);
    }
    // baseN 按 n0 步长从大到小搜索
    for (uint32_t candBaseN = maxBaseN; candBaseN >= minBaseN; candBaseN -= n0) {
        // L0B 容量约束 + nVal 上界
        if (candBaseN > maxL0BBaseN || candBaseN > ctx.nVal) {
            continue;
        }
        // preferLargeM 时跳过 baseN >= hwI 的候选(希望 M 方向更大);
        // 但 hwI 较小(小 M shape)时该条件会误杀全部候选,仅对 hwI >= 128 启用
        if (ctx.preferLargeM && candBaseN >= ctx.hwI && ctx.hwI >= BASIC_BLOCK_SIZE_128) {
            continue;
        }

        // 预算内层 baseM 上界: L0C 容量(l0cMaxNum/candBaseN) + blockLimit/candBaseN，向下对齐 m0
        uint32_t innerMaxBaseM = std::min({maxBaseM, maxL0ABaseM, static_cast<uint32_t>(l0cMaxNum / candBaseN),
                                           static_cast<uint32_t>(blockLimit / candBaseN)});
        innerMaxBaseM = (innerMaxBaseM / m0) * m0;
        if (innerMaxBaseM < minBaseM) {
            continue;
        }

        // baseM 按 m0 步长从大到小搜索
        for (uint32_t candBaseM = innerMaxBaseM; candBaseM >= minBaseM; candBaseM -= m0) {
            // 除非用例M太小，否则不允许切出来BaseN比BaseM大1.5倍以上的基本块
            constexpr uint32_t aspectRatioNum = 3;
            constexpr uint32_t aspectRatioDen = 2;
            if (ctx.preferLargeM && candBaseM * aspectRatioNum < candBaseN * aspectRatioDen &&
                ctx.hwI >= BASIC_BLOCK_SIZE_128) {
                continue;
            }
            // 跳过 baseM 或 baseN < 64 的候选，除非 mValue 或 nValue < 64
            if ((candBaseM < BASIC_BLOCK_SIZE_64 || candBaseN < BASIC_BLOCK_SIZE_64) &&
                tilingRunInfo_.mValue >= BASIC_BLOCK_SIZE_64 && tilingRunInfo_.nValue >= BASIC_BLOCK_SIZE_64) {
                continue;
            }

            uint64_t candTotalIter = CalcSearchTotalIter(ctx, candBaseM, candBaseN);
            CandidateScheme cand{candBaseM, candBaseN, candTotalIter};
            if (maxTasksPerCore > 0) {
                uint64_t candTasksPerCore = (candTotalIter + coreNum_ - 1) / coreNum_;
                if (candTasksPerCore > maxTasksPerCore) {
                    continue;
                }
            }
            if (!bestInitialized) {
                best = cand;
                bestInitialized = true;
            } else if (IsBetterSearchScheme(cand, best, ctx, l0Params)) {
                best = cand;
            }
        }
    }

    // MTE2 带宽保护：初始方案有效且搜索结果的 baseN×baseK 乘积较初始方案缩减超过 30% 时回退初始方案。
    // 乘积大幅缩减意味着 B 矩阵单次装载量（baseN×baseK）与 K 轴覆盖能力的乘积下降，
    // memory bound 用例会导致 B 重复装载次数增加而恶化。
    // baseK 放大 / coreNum 提升的优化路径乘积不缩减，不受影响；初始方案无效时（如 1x1 kernel
    // 限制 baseN<=256 导致初始方案超界）无回退基准，保持搜索结果。
    // KERNEL_SPLIT_HW 不生效：搜索在 splitWi 虚拟视图上运行，(M,N) 语义与真实 M 轴不同，乘积判据
    // 不可靠；split 用例的搜索结果多为轮次/均衡的真实改善，盲回退会丢失收益
    if (initSchemeValid && best.schemeM != 0 && best.schemeN != 0 && kernelSplitMode_ != KERNEL_SPLIT_HW) {
        uint32_t searchBaseK = CalcMaxBaseK(best.schemeM, best.schemeN, l0Params);
        uint32_t initBaseK = CalcMaxBaseK(initScheme.schemeM, initScheme.schemeN, l0Params);
        constexpr uint32_t retreatRatioNum = 10;
        constexpr uint32_t retreatRatioDen = 7;
        if (static_cast<uint64_t>(best.schemeN) * searchBaseK * retreatRatioNum <
            static_cast<uint64_t>(initScheme.schemeN) * initBaseK * retreatRatioDen) {
            best = initScheme;
        }
    }
    return best;
}

// ============================== 十、核间切分 ==============================
void Conv3DBackpropInputV2BaseTiling::SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    // 内积模板不切K，stepM和stepN固定为1
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreCout = runInfo_.dedy_cout_g;
    if (tilingRunInfo_.enableC04Flag) {
        coreParams.singleCoreCout = C04_COUT_SIZE;
    }

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint32_t kernelDHW = static_cast<uint32_t>(runInfo_.kernel_d) * runInfo_.kernel_h * runInfo_.kernel_w;
    uint64_t kSCnt = ONE_U64; // 1 : 非kernel拆分不需要kernel拆分循环
    SetSingleCoreInfoCore(coreParams, l0Params, hwI, kernelDHW, kSCnt);
}

void Conv3DBackpropInputV2BaseTiling::SetSingleCoreInfoCore(CoreTilingParams& coreParams, L0TilingParams& l0Params,
                                                            uint64_t hwI, uint32_t kernelDHW, uint64_t kSCnt)
{
    if (enableLocalWSplit_) {
        coreParams.singleCoreCin = l0Params.baseN;
        coreParams.singleCoreM = localWSplitTileW_;
        if (coreParams.singleCoreM < l0Params.baseM) {
            l0Params.baseM = Ops::Base::CeilAlign(coreParams.singleCoreM, static_cast<uint64_t>(tilingRunInfo_.m0));
        }
        return;
    }

    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t groupCnt = static_cast<uint64_t>(runInfo_.real_g);
    uint64_t mCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(l0Params.baseM));
    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
    uint64_t totalCnt = batchDepth * groupCnt * mCnt * nCnt * kSCnt;

    // 内积模板跨核负载均衡增强（1x1 / 大通道 / 小空间场景），仅 A6(Ascend960) 生效：
    // 当基块N不细分(nCnt==1)或nCnt与核数coreNum不相容，导致 totalCnt 并非 coreNum 的
    // 整数倍、末核间空转显著，按 n0 粒度细分 baseN/singleCoreCin，
    // 使 totalCnt = batchDepth*groupCnt*mCnt*nCnt 更接近 coreNum 整数倍，减小尾块损耗。
    // 仅限有效 mCnt==1（空间维单块可容纳）场景生效。
    // 该逻辑在部分小 batch/转置场景收益有限、且会放大尾块开销，故按芯片版本隔离，A5 跳过该逻辑。
    if (IsSocVersion960()) {
        const uint64_t nValueU = static_cast<uint64_t>(tilingRunInfo_.nValue);
        const uint64_t n0U = static_cast<uint64_t>(tilingRunInfo_.n0);
        const uint64_t coreU = static_cast<uint64_t>(coreNum_);
        const bool isHkWk = tilingRunInfo_.tilingHkWkMode == TILING_HK_WK;
        if (isHkWk) {
            // TILING_HK_WK 模式下 singleCoreM 将折叠为整条 dedx_w(空间维不可再切), mCnt 随之坍缩为
            // CeilDiv(hwI, dedx_w); 用坍缩后的有效 mCnt/totalCnt 评估与均衡, 否则该模式永远绕过本块
            const uint64_t effMCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(runInfo_.dedx_w));
            const uint64_t effTotalCnt = batchDepth * groupCnt * effMCnt * nCnt * kSCnt;
            // 后续按 totalCnt 判断是否均分 baseN，需与折叠后的块数保持一致
            totalCnt = effTotalCnt;
            if (effMCnt == 1 && n0U > 0 && l0Params.baseN > n0U && nCnt > 0 && nCnt < coreU) {
                const uint64_t waveEffNum = Ops::Base::CeilDiv(effTotalCnt, coreU) * coreU;
                const uint64_t idleBlocksNow = waveEffNum > effTotalCnt ? waveEffNum - effTotalCnt : 0;
                // 1x1/小kernel 用 5% 阈值，较大 kernel 用 10%(避免误伤标量/访存主导场景)
                const uint64_t idleThreshold = (kernelDHW == 1) ? (waveEffNum / N_BALANCE_TRIGGER_IDLE_DENOM_1X1) :
                                                                  (waveEffNum / N_BALANCE_TRIGGER_IDLE_DENOM_GENERAL);
                if (idleThreshold > 0 && idleBlocksNow >= idleThreshold) {
                    // 从当前块数往上枚举目标 nCnt(desiredNCnt), 对应候选 baseN(alignedBaseN) 按 n0 对齐后逐档下降,
                    // 直至找到核间空转足够小(利用率>=95%)的最小细分粒度。
                    for (uint64_t desiredNCnt = nCnt + 1; desiredNCnt * n0U <= nValueU; ++desiredNCnt) {
                        uint64_t alignedBaseN = Ops::Base::CeilAlign(Ops::Base::CeilDiv(nValueU, desiredNCnt), n0U);
                        if (alignedBaseN < n0U) {
                            continue;
                        }
                        uint64_t actualNCnt = Ops::Base::CeilDiv(nValueU, alignedBaseN);
                        uint64_t newTotalCnt = batchDepth * groupCnt * effMCnt * actualNCnt * kSCnt;
                        if (newTotalCnt == 0) {
                            continue;
                        }
                        uint64_t newWaveEffNum = Ops::Base::CeilDiv(newTotalCnt, coreU) * coreU;
                        uint64_t newIdleBlocks = newWaveEffNum > newTotalCnt ? newWaveEffNum - newTotalCnt : 0;
                        // 均衡足够好(eff >= 95%)即采纳(与KB验证一致), 避免 baseN 缩得过小损害tile效率;
                        // 当前严重欠利用(有效块数不足核数一半)时放宽为 eff >= 90%, 以tile粒度换核利用率
                        const uint32_t acceptDenom = (effTotalCnt * TWO <= coreU) ?
                                                         N_BALANCE_ACCEPT_IDLE_DENOM_LOW_UTIL :
                                                         N_BALANCE_ACCEPT_IDLE_DENOM;
                        if (newIdleBlocks * acceptDenom <= newWaveEffNum) {
                            l0Params.baseN = alignedBaseN;
                            nCnt = actualNCnt;
                            totalCnt = newTotalCnt;
                            OP_LOGD(context_->GetNodeName(),
                                    "InnerProduct N-balance refined: baseN=%u nCnt=%lu totalCnt=%lu", l0Params.baseN,
                                    nCnt, totalCnt);
                            break;
                        }
                    }
                }
            }
        }
    }

    // 负载均衡微调场景一：分不满核或者分核时是核数因子，防止沿着N方向做顺序分核有AIC永远分到尾块
    // 负载均衡微调场景一：baseN大于最优基本块说明m很小，防止baseN膨胀后核间严重不均衡
    if ((totalCnt <= static_cast<uint64_t>(coreNum_)) || nCnt % coreNum_ == 0U || coreNum_ % nCnt == 0U ||
        (kernelDHW == 1 && l0Params.baseN > BASIC_BLOCK_SIZE_256) ||
        (kernelDHW > 1 && l0Params.baseN > BASIC_BLOCK_SIZE_128)) {
        l0Params.baseN = Ops::Base::CeilAlign(tilingRunInfo_.nValue / nCnt, static_cast<uint64_t>(tilingRunInfo_.n0));
    }
    coreParams.singleCoreCin = l0Params.baseN;

    // 分不满核时直接均分, 能分满且大于等于最优基本块时，做负载均衡的微调
    coreParams.singleCoreM = l0Params.baseM;
    if (totalCnt <= static_cast<uint64_t>(coreNum_)) {
        coreParams.singleCoreM = Ops::Base::CeilAlign(hwI / mCnt, static_cast<uint64_t>(runInfo_.dedx_w));
    } else if ((kernelDHW == 1 && l0Params.baseM >= BASIC_BLOCK_SIZE_256) ||
               (kernelDHW > 1 && l0Params.baseM >= BASIC_BLOCK_SIZE_512)) {
        uint64_t alignedWiAl1 = std::max(coreParams.singleCoreM / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
        if (alignedWiAl1 * mCnt >= tilingRunInfo_.mValue) {
            coreParams.singleCoreM = alignedWiAl1;
        }
    }

    if (tilingRunInfo_.tilingHkWkMode == TILING_HK_WK) { // 超过256时，切hkwk或导致load3d pad上限超过255，超出指令范围
        coreParams.singleCoreM = runInfo_.dedx_w;
        l0Params.baseM = std::min(l0Params.baseM, BASIC_BLOCK_SIZE_256);
    }
    if (tilingRunInfo_.tilingHkWkMode == TILING_HK && runInfo_.dedx_w == 1) { // 切hk且wi=1特殊场景
        l0Params.baseM = std::min(l0Params.baseM, BASIC_BLOCK_SIZE_256);
    }

    if (coreParams.singleCoreM < l0Params.baseM) {
        l0Params.baseM = Ops::Base::CeilAlign(coreParams.singleCoreM, static_cast<uint64_t>(tilingRunInfo_.m0));
    }
}

// ============================== 十一、切分准入判定(localW / balanceM 共用) ==============================
bool Conv3DBackpropInputV2BaseTiling::IsStrictOneDimShape(const Conv3dBpInputV2RunInfo& runInfo)
{
    return runInfo.dedx_d == 1 && runInfo.dedy_d == 1 && runInfo.kernel_d == 1 && runInfo.stride_d == 1 &&
           runInfo.dilation_d == 1 && runInfo.backprop_pad_h == 0 && runInfo.backprop_pad_t == 0 &&
           runInfo.dedx_h == 1 && runInfo.dedy_h == 1 && runInfo.kernel_h == 1 && runInfo.stride_h == 1 &&
           runInfo.dilation_h == 1 && runInfo.backprop_pad_u == 0 && runInfo.backprop_pad_d == 0;
}

bool Conv3DBackpropInputV2BaseTiling::IsNcdhwOnly(const Conv3dBpInputV2RunInfo& runInfo)
{
    return runInfo.outBackpropFormat == ge::FORMAT_NCDHW && runInfo.filterFormat == ge::FORMAT_NCDHW &&
           runInfo.yFormat == ge::FORMAT_NCDHW;
}

bool Conv3DBackpropInputV2BaseTiling::IsExclusiveProviderActive(const TilingRunInfo& tilingRunInfo,
                                                                uint8_t kernelSplitMode)
{
    return tilingRunInfo.enableC04Flag || tilingRunInfo.enableFullLoadTiling || tilingRunInfo.enableVecTransFlag ||
           tilingRunInfo.enableSplitKernelFlag || tilingRunInfo.enableSplitK ||
           kernelSplitMode != static_cast<uint8_t>(NO_SPLIT_KERNEL);
}

uint64_t Conv3DBackpropInputV2BaseTiling::GetLocalWSplitL1Width(uint64_t baseM) const
{
    if (baseM == 0 || runInfo_.kernel_w <= 0 || runInfo_.dilation_w <= 0) {
        return 0;
    }
    uint64_t kwDilation = static_cast<uint64_t>(runInfo_.kernel_w - 1) * static_cast<uint64_t>(runInfo_.dilation_w);
    ++kwDilation;
    // localW 加载baseM和Kw
    return baseM + kwDilation - 1;
}

bool Conv3DBackpropInputV2BaseTiling::IsLocalWWAxisBoundsValid() const
{
    const uint64_t kwDilation = static_cast<uint64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const int64_t bpPadRight = static_cast<int64_t>(runInfo_.dedx_w) -
                               (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                               static_cast<int64_t>(kwDilation - 1) - runInfo_.backprop_pad_l;
    return runInfo_.backprop_pad_l >= 0 && runInfo_.backprop_pad_l <= PAD_DIM_UP && bpPadRight >= 0 &&
           bpPadRight <= PAD_DIM_UP && static_cast<uint64_t>(runInfo_.backprop_pad_l) < kwDilation &&
           static_cast<uint64_t>(bpPadRight) < kwDilation && kwDilation <= PAD_DIM_UP &&
           kwDilation >= static_cast<uint64_t>(runInfo_.stride_w);
}

bool Conv3DBackpropInputV2BaseTiling::IsLocalWDepthwiseAdmitted() const
{
    return runInfo_.groups > 1 && runInfo_.real_g == runInfo_.groups && runInfo_.dedy_cout == runInfo_.groups &&
           runInfo_.dedy_cout_g == 1 && !hasBiasFlag_;
}

bool Conv3DBackpropInputV2BaseTiling::IsOneDimSplitInputAdmitted() const
{
    if (runInfo_.batch_n != 1) {
        return false;
    }
    if (!IsArchAfter35(context_)) {
        return false;
    }
    const auto* outputBackpropDesc = context_->GetInputDesc(OUTPUT_BP_INDEX);
    const auto* filterDesc = context_->GetInputDesc(FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const bool isBf16 = outputBackpropDesc != nullptr && filterDesc != nullptr && yDesc != nullptr &&
                        outputBackpropDesc->GetDataType() == ge::DT_BF16 && filterDesc->GetDataType() == ge::DT_BF16 &&
                        yDesc->GetDataType() == ge::DT_BF16;
    if (!isBf16 || !hasBiasFlag_) {
        return isBf16;
    }
    const auto* biasDesc = context_->GetOptionalInputDesc(BIAS_INDEX);
    return biasDesc != nullptr && biasDesc->GetDataType() == ge::DT_FLOAT;
}

bool Conv3DBackpropInputV2BaseTiling::IsLocalWGroupOneAdmitted() const
{
    const uint32_t g1NBlock = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(tilingRunInfo_.n0)));
    const bool nBlockAdmitted = g1NBlock <= LOCAL_W_G1_MAX_N_BLOCK ||
                                (g1NBlock <= LOCAL_W_G1_MAX_N_BLOCK_WIDE && runInfo_.dedx_w > LOCAL_W_G1_WIDE_MIN_W);
    return runInfo_.groups == 1 && runInfo_.real_g == 1 && runInfo_.enlarge == 1 &&
           runInfo_.dedx_cin_g == runInfo_.dedx_cin && runInfo_.dedy_cout_g == runInfo_.dedy_cout &&
           runInfo_.dilation_w == 1 && nBlockAdmitted;
}

bool Conv3DBackpropInputV2BaseTiling::IsJointLocalWSplitCapable() const
{
    if (!IsOneDimSplitInputAdmitted() || runInfo_.kernel_w <= 1 || runInfo_.stride_w <= 0 || runInfo_.dilation_w <= 0 ||
        runInfo_.stride_w > PAD_DIM_UP || runInfo_.dedx_w <= static_cast<int32_t>(MAX_BASE_MN) ||
        runInfo_.dedy_w <= 0 || blockSize_ != BLOCK_CUBE || !IsLocalWWAxisBoundsValid()) {
        return false;
    }

    const bool isLegalInitialHkWkMode = tilingRunInfo_.tilingHkWkMode == NO_TILING_HWK ||
                                        tilingRunInfo_.tilingHkWkMode == TILING_HK ||
                                        tilingRunInfo_.tilingHkWkMode == TILING_HK_WK;
    if (!IsStrictOneDimShape(runInfo_) || !IsNcdhwOnly(runInfo_) || !isLegalInitialHkWkMode ||
        IsExclusiveProviderActive(tilingRunInfo_, kernelSplitMode_) || groupConvMode_ != TILING_GROUP_MODE_ORIGIN ||
        runInfo_.offsetX != 0) {
        return false;
    }
    return IsLocalWDepthwiseAdmitted() || IsLocalWGroupOneAdmitted();
}

} // namespace Conv
} // namespace NN
} // namespace Ops
