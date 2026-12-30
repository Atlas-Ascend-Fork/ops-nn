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
 * \file conv2d_v2_base_tiling_tilingkey.cpp
 * \brief
 */
#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include "conv2d_v2_base_tiling.h"
#include "../../../../common/op_kernel/arch35/conv_tilingkey.h"
#include "../../../op_kernel/arch35/conv2d_v2_tilingkey.h"

namespace optiling {
namespace conv_ops_tiling {
using namespace Conv2DV2Key;

uint64_t Conv2dBaseTiling::GetGroupTypeVal()
{
    if (flagInfo_.convGroupType != ConvGroupType::OPT_GROUP_CONV) {
        return static_cast<uint64_t>(flagInfo_.convGroupType);
    }

    bool dtypeOk = (descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 || descInfo_.fMapDtype == ge::DataType::DT_BF16 ||
                    descInfo_.fMapDtype == ge::DataType::DT_FLOAT);
    bool largeKernelBeneficial = shapeInfo_.kh == shapeInfo_.kw &&
                                 shapeInfo_.kh * shapeInfo_.kw > VSELR_KERNEL_SIZE * VSELR_KERNEL_SIZE;
    bool simplifiedBeneficial = shapeInfo_.co == attrInfo_.groups || descInfo_.fMapDtype == ge::DataType::DT_FLOAT ||
                                largeKernelBeneficial;
    bool isDav920 = IsDAV920Arch(opInfo_->npuArch);
    bool simplifiedFormatOk = descInfo_.fMapFormat == ge::FORMAT_NCHW && descInfo_.weightFormat == ge::FORMAT_NCHW;

    if (shapeInfo_.ci != attrInfo_.groups) {
        bool allowLargeKernelGroup = isDav920 && largeKernelBeneficial && simplifiedFormatOk;
        if (!allowLargeKernelGroup) {
            return CONV_GROUP_TYPE_OPT_GROUP_CONV;
        }
    }

    // Condition group 1: L1 full-load flag
    uint64_t weightKSize = ConvCeilDiv(optGroupInfo_.cinOpt, convOpsConstParams_.k0) * shapeInfo_.kh * shapeInfo_.kw *
                           convOpsConstParams_.k0;
    bool kL1FullLoadFlag = weightKSize == tilingData_.get_kBL1() && weightKSize == tilingData_.get_kAL1();
    bool nBL1FullloadFlag = tilingData_.get_singleCoreCo() <= tilingData_.get_nBL1();
    bool l1FullLoad = kL1FullLoadFlag && nBL1FullloadFlag;

    // 3x3 with nDim > 1 was previously dispatched by the kernel-side preferDepthwise branch.
    // Keep it in tiling here so removing that kernel branch preserves dispatch behavior.
    if (isDav920 && dtypeOk && flagInfo_.mSplitModeFlag && simplifiedFormatOk && simplifiedBeneficial && l1FullLoad) {
        return CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV;
    }

    // Condition group 2: op type & tiling mode
    bool opTypeOk = paramInfo_.nodeType == "Conv2DV2";
    bool tilingModeOk = flagInfo_.mSplitModeFlag;

    // Condition group 3: format & dtype
    bool formatOk = (descInfo_.fMapFormat == ge::FORMAT_NCHW && !IsWeightNZFormat(descInfo_.weightFormat)) ||
                    (descInfo_.fMapFormat == ge::FORMAT_NHWC && descInfo_.weightFormat == ge::FORMAT_HWCN);

    // Condition group 4: single-core split
    bool singleCoreOk = numBlocksRes.nDim == 1;

    if (opTypeOk && tilingModeOk && l1FullLoad && formatOk && dtypeOk && singleCoreOk &&
        (!isDav920 || (simplifiedBeneficial && simplifiedFormatOk))) {
        return CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV;
    }

    return CONV_GROUP_TYPE_OPT_GROUP_CONV;
}

uint64_t Conv2dBaseTiling::GetSmallWeightVal()
{
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        return CONV_NOT_SMALL_WEIGHT;
    }

    // Not useful to weight ub
    if (tilingData_.get_bUbNStep() > 0 && tilingData_.get_bUbKStep() > 0) {
        return CONV_NOT_SMALL_WEIGHT;
    }

    uint64_t ci1 = ConvCeilDiv(shapeInfo_.ci, convOpsConstParams_.k0);
    uint64_t weightKSize = flagInfo_.enableC04Flag ?
                               ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
                               ci1 * shapeInfo_.kh * shapeInfo_.kw * convOpsConstParams_.k0;
    uint64_t singleCoreNSize = ConvAlignB(ConvCeilDiv(shapeInfo_.co, numBlocksRes.nDim), convOpsConstParams_.n0);
    int64_t weightDtypeSize = dtypeSizeTab.at(descInfo_.weightDtype);
    if (weightKSize == tilingData_.get_kBL1() && weightKSize == tilingData_.get_kAL1() &&
        tilingData_.get_nL0() == singleCoreNSize) {
        if (weightKSize * singleCoreNSize * weightDtypeSize <= apiInputPlatformInfo.l0BSize) {
            return CONV_WEIGHT_SMALLER_THAN_BL0;
        }
        return CONV_FULLLOAD_KL1_NL0;
    }

    return CONV_NOT_SMALL_WEIGHT;
}

uint64_t Conv2dBaseTiling::GetFmpTilingVal()
{
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        return FMP_OTHER;
    }
    uint64_t ci1 = ConvCeilDiv(shapeInfo_.ci, convOpsConstParams_.k0);
    uint64_t fmpKSize = flagInfo_.enableC04Flag ?
                            ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
                            ci1 * shapeInfo_.kh * shapeInfo_.kw * convOpsConstParams_.k0;
    bool kAL1FullloadFlag = tilingData_.get_kAL1() == fmpKSize;
    if (flagInfo_.mSplitModeFlag) {
        return GetFmpTilingValForMSplit(kAL1FullloadFlag);
    }
    return GetFmpTilingValForHWSplit(kAL1FullloadFlag);
}

uint64_t Conv2dBaseTiling::GetFmpTilingValForMSplit(bool kAL1FullloadFlag)
{
    bool mL1FullloadFlag = tilingData_.get_innerBatch() == 1 ?
                               tilingData_.get_singleCoreHo() <= tilingData_.get_hoL1() :
                               tilingData_.get_innerBatch() == tilingData_.get_singleCoreBatch();
    bool mL0FullloadFlag = tilingData_.get_hoL1() == tilingData_.get_hoL0();
    if (kAL1FullloadFlag && mL1FullloadFlag) {
        return FULLLOAD_AL1;
    } else if (!kAL1FullloadFlag && mL1FullloadFlag && mL0FullloadFlag) {
        return ONLY_M_FULLLOAD_AL1_AL0;
    }
    return FMP_OTHER;
}

uint64_t Conv2dBaseTiling::GetL0PingPongVal()
{
    return static_cast<uint64_t>(tilingData_.get_pBufferFlag() & L0A_L0B_PB_FLAG_MASK);
}

uint64_t Conv2dBaseTiling::GetWeightTilingVal()
{
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        return WEIGHT_OTHER;
    }
    bool kBL1FullloadFlag = false;
    bool nBL1FullloadFlag = false;
    uint64_t ci1 = ConvCeilDiv(shapeInfo_.ci, convOpsConstParams_.k0);
    uint64_t weightKSize = flagInfo_.enableC04Flag ?
                               ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
                               ci1 * shapeInfo_.kh * shapeInfo_.kw * convOpsConstParams_.k0;
    uint64_t singleCoreNSize = ConvAlignB(ConvCeilDiv(shapeInfo_.co, numBlocksRes.nDim), convOpsConstParams_.n0);
    if (tilingData_.get_kBL1() == weightKSize) {
        kBL1FullloadFlag = true;
    }

    if (tilingData_.get_nBL1() == singleCoreNSize) {
        nBL1FullloadFlag = true;
    }

    if (kBL1FullloadFlag && nBL1FullloadFlag) {
        return FULLLOAD_BL1;
    }

    if (!kBL1FullloadFlag && tilingData_.get_nL0() == singleCoreNSize) {
        return ONLY_N_FULLLOAD_BL1_BL0;
    }
    return WEIGHT_OTHER;
}

uint64_t Conv2dBaseTiling::GetOutputOrderVal()
{
    if (flagInfo_.mSplitModeFlag) {
        return 1;
    }
    return 0;
}

uint64_t Conv2dBaseTiling::GetSmallKernelVal()
{
    smallKernelRejectReason_ = "no supported small-kernel template matched the current shape/format/tiling constraints";
    if (IsSmallKernelBlocked()) {
        return CONV_NOT_SMALL_KERNEL;
    }

    // For group conv, ci/co are per optimized-group; NORMAL_CONV leaves groupOpt=0.
    uint64_t groupOpt = optGroupInfo_.groupOpt == 0 ? static_cast<uint64_t>(attrInfo_.groups) : optGroupInfo_.groupOpt;
    uint64_t ci1 = ConvCeilDiv(shapeInfo_.ci / groupOpt, convOpsConstParams_.k0);
    uint64_t fmpKSize = flagInfo_.enableC04Flag ?
                            ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
                            ci1 * shapeInfo_.kh * shapeInfo_.kw * convOpsConstParams_.k0;
    uint64_t weightKSize = flagInfo_.enableC04Flag ?
                               ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
                               ci1 * shapeInfo_.kh * shapeInfo_.kw * convOpsConstParams_.k0;
    uint64_t singleCoreNSize = ConvAlignB(ConvCeilDiv(shapeInfo_.co / groupOpt, numBlocksRes.nDim),
                                          convOpsConstParams_.n0);

    bool kAL1FullloadFlag = tilingData_.get_kAL1() == fmpKSize;
    bool kBL1FullloadFlag = tilingData_.get_kBL1() == weightKSize;
    bool mL1FullloadFlag = tilingData_.get_innerBatch() == 1 ?
                               tilingData_.get_singleCoreHo() <= tilingData_.get_hoL1() :
                               tilingData_.get_innerBatch() == tilingData_.get_singleCoreBatch();
    bool nL1FullloadFlag = tilingData_.get_nBL1() == singleCoreNSize;

    bool bl1Fullload = kBL1FullloadFlag && nL1FullloadFlag;
    bool weightFull = bl1Fullload;

    bool al1Fullload;
    if (flagInfo_.mSplitModeFlag) {
        // M-split mode: kAL1 fullload && mL1 fullload
        al1Fullload = kAL1FullloadFlag && mL1FullloadFlag;
    } else {
        // HW-split mode: kAL1 fullload && hoL1 fullload && woL1 fullload
        bool hoL1FullloadFlag = tilingData_.get_singleCoreHo() <= tilingData_.get_hoL1();
        bool woL1FullloadFlag = tilingData_.get_singleCoreWo() <= tilingData_.get_woL1();
        al1Fullload = kAL1FullloadFlag && hoL1FullloadFlag && woL1FullloadFlag;
    }

    if (IsArch5162(opInfo_->npuArch)) {
        // The cut-k template (khConv split) loads A1 in cin blocks when the fmap is not fully loaded, and keeps a
        // second B1 slot for the slices when B1 is double buffered. The same rule as GetSmallKernelValFor5162.
        const bool kernelSplit = tilingData_.get_khConv() > 0 && tilingData_.get_khConv() < tilingData_.get_kernelH();
        // pBufferFlag bit3 = A1 (fmap) double buffer, bit4 = B1 double buffer
        constexpr uint64_t PB_AL1_DOUBLE_BUFFER = 0x08UL;
        constexpr uint64_t PB_BL1_DOUBLE_BUFFER = 0x10UL;
        constexpr uint64_t A1_BUF_SINGLE = 1UL;
        constexpr uint64_t A1_BUF_DOUBLE = 2UL;
        constexpr uint64_t B1_SLICE_COUNT_DOUBLE_BUFFER = 2UL;
        // CO1, A1 and B1 share one pool. A case that does not fit goes to the legacy kernel.
        // 256KB
        constexpr uint64_t L0C_BYTES_5162 = L0A_VIRTUAL_SIZE_5162 - L1_SIZE_5162;
        uint64_t fMapDTypeSz = static_cast<uint64_t>(ge::GetSizeByDataType(descInfo_.fMapDtype));
        uint64_t weightDTypeSz = static_cast<uint64_t>(ge::GetSizeByDataType(descInfo_.weightDtype));
        // fm_partload keeps two cin blocks in A1, so its size is computed differently. The fm streaming path of the
        // cut-k template (fmap not fully loaded) loads A1 in cin blocks as well.
        bool isFmPartload = !al1Fullload && (bl1Fullload || kernelSplit) && IsWeightNZFormat(descInfo_.weightFormat);
        auto maxTrimmedWindow = [](uint64_t outSize, uint64_t inSize, uint64_t coreOut, uint64_t stride,
                                   uint64_t dilation, uint64_t kernel, uint64_t padBegin) -> uint64_t {
            if (outSize == 0 || coreOut == 0) {
                return 0;
            }
            int64_t validBegin = static_cast<int64_t>(padBegin);
            int64_t validEnd = static_cast<int64_t>(inSize) + validBegin - 1;
            uint64_t maxWindow = 0;
            for (uint64_t outStart = 0; outStart < outSize; outStart += coreOut) {
                uint64_t actualOut = (outStart + coreOut > outSize) ? (outSize - outStart) : coreOut;
                int64_t inStart = static_cast<int64_t>(outStart * stride);
                int64_t inEnd = inStart + static_cast<int64_t>((actualOut - 1) * stride + (kernel - 1) * dilation);
                int64_t begin = inStart > validBegin ? inStart : validBegin;
                int64_t end = inEnd < validEnd ? inEnd : validEnd;
                uint64_t window = end >= begin ? static_cast<uint64_t>(end - begin + 1) : 0UL;
                maxWindow = window > maxWindow ? window : maxWindow;
            }
            return maxWindow;
        };
        uint64_t a1Bytes = 0;
        if (isFmPartload) {
            uint64_t ho0 = tilingData_.get_hoL0() == 0 ? 1UL : tilingData_.get_hoL0();
            uint64_t wo0 = tilingData_.get_woL0() == 0 ? 1UL : tilingData_.get_woL0();
            uint64_t chunkHi = (ho0 - 1) * attrInfo_.strideH + (shapeInfo_.kh - 1) * attrInfo_.dilationH + 1;
            chunkHi = (chunkHi > shapeInfo_.hi) ? shapeInfo_.hi : chunkHi;
            uint64_t chunkWi = (wo0 - 1) * attrInfo_.strideW + (shapeInfo_.kw - 1) * attrInfo_.dilationW + 1;
            chunkWi = (chunkWi > shapeInfo_.wi) ? shapeInfo_.wi : chunkWi;
            // The fm streaming path of the cut-k template runs on a single A1 when its A1 double buffer is off
            // (LoadAL1 and Mmad serialize on the same buffer), the budget is then one buffer instead of two.
            bool cutKAl1Single = kernelSplit && (tilingData_.get_pBufferFlag() & PB_AL1_DOUBLE_BUFFER) == 0;
            uint64_t a1Bufs = cutKAl1Single ? A1_BUF_SINGLE : A1_BUF_DOUBLE;
            a1Bytes = a1Bufs * chunkHi * chunkWi * tilingData_.get_cinAInCore() * fMapDTypeSz;
        } else {
            uint64_t singleCoreCi = tilingData_.get_singleCoreCi() > 0 ? tilingData_.get_singleCoreCi() : shapeInfo_.ci;
            uint64_t cinAlignedFmap = ConvAlignB(singleCoreCi, C0_SIZE / fMapDTypeSz);
            // Match the kernel fmap window: each core trims the rows / columns outside the real input from its pads.
            uint64_t fmapHiMax = maxTrimmedWindow(shapeInfo_.ho, shapeInfo_.hi, tilingData_.get_singleCoreHo(),
                                                  attrInfo_.strideH, attrInfo_.dilationH, shapeInfo_.kh,
                                                  attrInfo_.padTop);
            uint64_t fmapWiMax = maxTrimmedWindow(shapeInfo_.wo, shapeInfo_.wi, tilingData_.get_singleCoreWo(),
                                                  attrInfo_.strideW, attrInfo_.dilationW, shapeInfo_.kw,
                                                  attrInfo_.padLeft);
            a1Bytes = fmapHiMax * fmapWiMax * cinAlignedFmap * fMapDTypeSz;
        }
        uint64_t b1Bytes;
        if (weightFull) {
            b1Bytes = weightKSize * singleCoreNSize * weightDTypeSz;
        } else if (kernelSplit) {
            b1Bytes = tilingData_.get_kBL1() * tilingData_.get_nBL1() * weightDTypeSz;
            // The cut-k template alternates two B1 half slots for the slices when B1 is double buffered. The base
            // weight_partload template clips its K blocks to the budget by itself and is not counted here.
            if ((tilingData_.get_pBufferFlag() & PB_BL1_DOUBLE_BUFFER) != 0) {
                b1Bytes *= B1_SLICE_COUNT_DOUBLE_BUFFER;
            }
        } else {
            // The weight-partload kernel needs two B1 slices of one k0 step of the channel tile.
            uint64_t nL0 = tilingData_.get_nL0() > 0 ? tilingData_.get_nL0() : 1UL;
            uint64_t nBL1 = tilingData_.get_nBL1();
            uint64_t nTileStep = nL0 < nBL1 ? nL0 : nBL1;
            uint64_t gk0 = C0_SIZE / weightDTypeSz;
            b1Bytes = CONST_VALUE_2 * ConvAlignB(nTileStep, convOpsConstParams_.n0) * gk0 * weightDTypeSz;
        }
        // bias / scale / relu tensors are resident per core; the kernel allocates them for singleCoreCo.
        uint64_t singleCoreCo = tilingData_.get_singleCoreCo() > 0 ? tilingData_.get_singleCoreCo() : shapeInfo_.co;
        uint64_t biasBytes = 0;
        if (flagInfo_.hasBias && descInfo_.biasDtype != ge::DT_UNDEFINED) {
            biasBytes = ConvAlignB(ConvAlignB(singleCoreCo, 16UL) * ge::GetSizeByDataType(descInfo_.biasDtype), 64UL);
        }
        auto channelWiseL1Bytes = [](uint64_t co, uint64_t nL0, uint64_t elemSz, bool preQuant) -> uint64_t {
            uint64_t lastCount = (co % nL0 == 0) ? nL0 : (co % nL0);
            uint64_t lastCopy = ConvAlignB(lastCount * elemSz, 32UL);
            if (preQuant) {
                lastCopy = ConvAlignB(lastCopy, 128UL);
            }
            return ConvAlignB((co - lastCount) * elemSz + lastCopy, 32UL);
        };
        uint64_t nL0ForBudget = tilingData_.get_nL0() > 0 ? tilingData_.get_nL0() : 1UL;
        // Both outputs may carry a scale / relu weight in L1 (dual output), the two paths are summed. With a
        // single output quantMode1 / reluMode1 are 0 and the second path adds nothing.
        uint64_t scaleBytes = 0;
        uint64_t reluBytes = 0;
        for (int path = 0; path < 2; path++) {
            uint8_t quantMode = (path == 0) ? tilingData_.get_quantMode0() : tilingData_.get_quantMode1();
            uint8_t reluMode = (path == 0) ? tilingData_.get_reluMode0() : tilingData_.get_reluMode1();
            if (quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
                scaleBytes += channelWiseL1Bytes(singleCoreCo, nL0ForBudget, sizeof(uint64_t), true);
            }
            if (reluMode == static_cast<uint8_t>(ReluMode::VECTORRELU)) {
                reluBytes += channelWiseL1Bytes(singleCoreCo, nL0ForBudget, sizeof(float), false);
            }
        }
        if (L0C_BYTES_5162 + a1Bytes + b1Bytes + biasBytes + scaleBytes + reluBytes > L0A_VIRTUAL_SIZE_5162) {
            OP_LOGD(paramInfo_.nodeType.c_str(),
                    "AscendC: 5162 smallkernel rejected by unified pool cap: fm=%d l0c=%lu a1=%lu b1=%lu bias=%lu "
                    "scale=%lu relu=%lu pool=%lu.",
                    static_cast<int>(isFmPartload), L0C_BYTES_5162, a1Bytes, b1Bytes, biasBytes, scaleBytes, reluBytes,
                    L0A_VIRTUAL_SIZE_5162);
            smallKernelRejectReason_ = "5162 unified L1/L0 pool capacity is exceeded by the minimum "
                                       "A1/B1/bias/scale/relu footprint";
            return CONV_NOT_SMALL_KERNEL;
        }
        return GetSmallKernelValFor5162(al1Fullload, bl1Fullload, weightFull);
    }

    // Highest priority: weight partially loaded in L1 goes to the dedicated weight-partload
    // kernel (decided before the legacy keys; constraints mirror the kernel template).
    uint64_t kL0 = tilingData_.get_kL0();
    bool kSplitOk = kL0 != 0 && tilingData_.get_kAL1() >= kL0 && tilingData_.get_kBL1() >= kL0 &&
                    tilingData_.get_kAL1() % kL0 == 0 && tilingData_.get_kBL1() % kL0 == 0;
    bool fmapCopyOk = tilingData_.get_khUb() == 0 || tilingData_.get_kwUb() == 0;
    bool dtypePairOk = descInfo_.fMapDtype == descInfo_.weightDtype ||
                       (descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 &&
                        descInfo_.weightDtype == ge::DataType::DT_INT8);
    // ORI group is not supported on 3510 (all group convs arrive as OPT fweights).
    bool groupPartloadOk = flagInfo_.convGroupType == ConvGroupType::NORMAL_CONV ||
                           (flagInfo_.mSplitModeFlag && flagInfo_.convGroupType == ConvGroupType::OPT_GROUP_CONV);
    bool vectorFixpParam = tilingData_.get_quantMode0() == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ||
                           tilingData_.get_reluMode0() == static_cast<uint8_t>(ReluMode::VECTORRELU) ||
                           tilingData_.get_quantMode1() == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ||
                           tilingData_.get_reluMode1() == static_cast<uint8_t>(ReluMode::VECTORRELU);
    bool fixpParamOk = !vectorFixpParam || tilingData_.get_fixpParamsFullLoadFlag() != 0;
    bool biasParamOk = !flagInfo_.hasBias || tilingData_.get_biasFullLoadFlag() != 0;
    // The fold (innerBatch > 1) processor has no per-tile reload, so it keeps the full-load gate.
    bool channelWiseParamOk = tilingData_.get_innerBatch() == 1 || (fixpParamOk && biasParamOk);
    bool weightPartloadOk = !weightFull && groupPartloadOk && IsWeightNZFormat(descInfo_.weightFormat) && dtypePairOk &&
                            kSplitOk && fmapCopyOk && channelWiseParamOk;
    if (weightPartloadOk) {
        return CONV_SMALL_KERNEL_WEIGHT_PARTLOAD;
    }

    // FmPartload: FM not fullload L1, Weight fullload L1, NZ format, FP16*FP16, INT8*INT8 or FP16*INT8.
    // InnerBatch>1 folds the batch axis with the weight fully resident (the fold kernel runs
    // the weight-partload SPLIT model with a single weight K block). Like the non-fold paths,
    // the fmap A1 (GK0Fmap) and the weight/L0 K (GK0) are handled independently, so no dtype
    // pairing is required here.
    bool fmPartloadCond = !al1Fullload && bl1Fullload;
    bool dtypeFmPartloadOk = (descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 &&
                              descInfo_.weightDtype == ge::DataType::DT_FLOAT16) ||
                             (descInfo_.fMapDtype == ge::DataType::DT_INT8 &&
                              descInfo_.weightDtype == ge::DataType::DT_INT8) ||
                             (descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 &&
                              descInfo_.weightDtype == ge::DataType::DT_INT8);
    if (fmPartloadCond && dtypeFmPartloadOk && IsWeightNZFormat(descInfo_.weightFormat)) {
        return CONV_SMALL_KERNEL_FM_PARTLOAD;
    }

    if (!(al1Fullload && bl1Fullload)) {
        return CONV_NOT_SMALL_KERNEL;
    }

    if (IsWeightNZFormat(descInfo_.weightFormat)) {
        return CONV_SMALL_KERNEL;
    }

    // NCHW weight: extra format + dtype + nodeType + convGroup restrictions.
    // Kernel side only implements NCHW weight for the non-NZ small-kernel path,
    // so fmap format must be NCHW to keep tiling/kernel consistent.
    // no support get_singleCoreBatch > 1 smallkernel tiling key
    // On 920-arch the aclnn flow maps quant_conv2d to ExtendConv2D; admit the
    // NCHW INT8*INT8 -> FP16 combo into the fully-loaded small-kernel template
    // (fp16 inputs are already covered by the generic branch above).
    bool opTypeOk = paramInfo_.nodeType == "Conv2DV2" || paramInfo_.nodeType == "ExtendConv2D";
    // ExtendConv2D low-precision combos: INT8*INT8 -> FP16; HIF8/FP8E4M3 ->
    // FP16/BF16/FP32 or the matching low-precision output. NCHW low-precision
    // small kernel is gated to 920-arch for now.
    bool lowPrecisionOutOk = descInfo_.outDtype == ge::DataType::DT_FLOAT16 ||
                             descInfo_.outDtype == ge::DataType::DT_BF16 ||
                             descInfo_.outDtype == ge::DataType::DT_FLOAT || descInfo_.outDtype == descInfo_.fMapDtype;
    bool extendDtypeOk = flagInfo_.extendConvFlag && IsDAV920Arch(opInfo_->npuArch) && lowPrecisionOutOk &&
                         ((descInfo_.fMapDtype == ge::DataType::DT_INT8 &&
                           descInfo_.outDtype == ge::DataType::DT_FLOAT16) ||
                          descInfo_.fMapDtype == ge::DataType::DT_HIFLOAT8 ||
                          descInfo_.fMapDtype == ge::DataType::DT_FLOAT8_E4M3FN);
    bool dtypeOk = descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 || descInfo_.fMapDtype == ge::DataType::DT_BF16 ||
                   descInfo_.fMapDtype == ge::DataType::DT_FLOAT || extendDtypeOk;
    if (flagInfo_.mSplitModeFlag && descInfo_.fMapFormat == ge::FORMAT_NCHW && opTypeOk &&
        flagInfo_.convGroupType == ConvGroupType::NORMAL_CONV && dtypeOk &&
        descInfo_.fMapDtype == descInfo_.weightDtype && tilingData_.get_singleCoreBatch() == 1 &&
        tilingData_.get_nL0() == tilingData_.get_nBL1()) {
        return CONV_SMALL_KERNEL;
    }
    return CONV_NOT_SMALL_KERNEL;
}

bool Conv2dBaseTiling::IsSmallKernelQuantReluModeSupported()
{
    const bool dualOutput = (attrInfo_.dualOutput != 0);
    const bool isExtendConv2d = flagInfo_.extendConvFlag;
    auto isQuantModeSupported = [](uint8_t quantMode) {
        return quantMode == static_cast<uint8_t>(QuantMode::NO_QUANT) ||
               quantMode == static_cast<uint8_t>(QuantMode::SCALAR_QUANT) ||
               quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    };
    auto isReluModeSupported = [](uint8_t reluMode) {
        return reluMode == static_cast<uint8_t>(ReluMode::NORELU) ||
               reluMode == static_cast<uint8_t>(ReluMode::NORMALRELU) ||
               reluMode == static_cast<uint8_t>(ReluMode::SCALARRELU) ||
               reluMode == static_cast<uint8_t>(ReluMode::VECTORRELU);
    };
    const uint8_t quantMode0 = tilingData_.get_quantMode0();
    const uint8_t reluMode0 = tilingData_.get_reluMode0();
    const uint8_t quantMode1 = tilingData_.get_quantMode1();
    const uint8_t reluMode1 = tilingData_.get_reluMode1();
    const bool hasQuantRelu = (quantMode0 != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
                               reluMode0 != static_cast<uint8_t>(ReluMode::NORELU) ||
                               quantMode1 != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
                               reluMode1 != static_cast<uint8_t>(ReluMode::NORELU));
    const bool ubQuantFlow = IsUbQuantFlowFor5162(dualOutput);
    const bool scalarModeUsed = (!ubQuantFlow && quantMode0 == static_cast<uint8_t>(QuantMode::SCALAR_QUANT)) ||
                                (reluMode0 == static_cast<uint8_t>(ReluMode::SCALARRELU)) ||
                                (quantMode1 == static_cast<uint8_t>(QuantMode::SCALAR_QUANT)) ||
                                (reluMode1 == static_cast<uint8_t>(ReluMode::SCALARRELU));
    if (!isQuantModeSupported(quantMode0) || !isReluModeSupported(reluMode0) || !isQuantModeSupported(quantMode1) ||
        !isReluModeSupported(reluMode1) || tilingData_.get_clipMode0() != static_cast<uint8_t>(ClipMode::NOCLIPRELU) ||
        tilingData_.get_clipMode1() != static_cast<uint8_t>(ClipMode::NOCLIPRELU) || (dualOutput && scalarModeUsed) ||
        (hasQuantRelu && !isExtendConv2d)) {
        return false;
    }
    return true;
}

uint64_t Conv2dBaseTiling::GetSmallKernelValFor5162(bool al1Fullload, bool bl1Fullload, bool weightFull)
{
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        smallKernelRejectReason_ = "convGroupType is not NORMAL_CONV";
        return CONV_NOT_SMALL_KERNEL;
    }
    const bool kernelSplit = tilingData_.get_khConv() > 0 && tilingData_.get_khConv() < tilingData_.get_kernelH();
    // Two template families: ExtendConv2D / FusedExtendConv2D go to the UB fusion templates, which implement the
    // dual output and the cut-k template. Conv2DV2 goes to the base templates.
    const bool ubFlow = flagInfo_.extendConvFlag;
    if (!ubFlow) {
        // One batch per core: the kernels reload A1 for each batch without waiting for the previous batch.
        if (tilingData_.get_singleCoreBatch() != 1) {
            smallKernelRejectReason_ = "singleCoreBatch must be 1 for the base small-kernel template";
            return CONV_NOT_SMALL_KERNEL;
        }
        bool dtypeOk = (descInfo_.fMapDtype == descInfo_.weightDtype) &&
                       (descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 ||
                        descInfo_.fMapDtype == ge::DataType::DT_INT8);
        if (!dtypeOk) {
            smallKernelRejectReason_ = "base small-kernel template requires matching fp16 or int8 x/filter dtypes";
            return CONV_NOT_SMALL_KERNEL;
        }
    }
    // Scale and relu tensors are provided by ExtendConv2D / FusedExtendConv2D only.
    if (!IsSmallKernelQuantReluModeSupported()) {
        smallKernelRejectReason_ = "quantMode/reluMode/clipMode combination is not supported by the 5162 small-kernel "
                                   "templates";
        return CONV_NOT_SMALL_KERNEL;
    }
    if (tilingData_.get_khUb() > 0 && tilingData_.get_kwUb() > 0) {
        smallKernelRejectReason_ = "weight UB mode (khUb/kwUb > 0) is not supported by the small kernel";
        return CONV_NOT_SMALL_KERNEL;
    }
    const uint64_t khkw = tilingData_.get_kernelHxkernelW();
    if (tilingData_.get_kL0() == 0 || khkw == 0 || tilingData_.get_kL0() % khkw != 0) {
        smallKernelRejectReason_ = "kL0 must be non-zero and a multiple of kernelH*kernelW";
        return CONV_NOT_SMALL_KERNEL;
    }
    if (kernelSplit) {
        // One step of the cut-k template is one k0 channel block with all kernel positions
        if (tilingData_.get_kL0() != static_cast<uint64_t>(convOpsConstParams_.k0) * khkw) {
            smallKernelRejectReason_ = "cut-k template requires kL0 == k0 * kernelH * kernelW";
            return CONV_NOT_SMALL_KERNEL;
        }
        if (descInfo_.fMapDtype != descInfo_.weightDtype) {
            smallKernelRejectReason_ = "cut-k template requires matching x/filter dtypes";
            return CONV_NOT_SMALL_KERNEL;
        }
        if (IsWeightNZFormat(descInfo_.weightFormat)) {
            if (al1Fullload && bl1Fullload) {
                return CONV_SMALL_KERNEL_CUT_K;
            }
            if (!al1Fullload && IsKSplitOk5162(tilingData_.get_kL0())) {
                return CONV_SMALL_KERNEL_CUT_K;
            }
        }
        smallKernelRejectReason_ = "cut-k template requires NZ weight format and a supported full-load or K-split "
                                   "loading mode";
        return CONV_NOT_SMALL_KERNEL;
    }
    // The tiling data is written back only when a small kernel is selected.
    uint64_t nL0 = tilingData_.get_nL0();
    uint64_t hoL0 = tilingData_.get_hoL0();
    uint64_t kL0 = tilingData_.get_kL0();
    bool hoReshaped = false;

    // The threshold must agree with the one in UpdateHoWoForArch5162.
    if (al1Fullload && bl1Fullload) {
        uint64_t targetHo = tilingData_.get_singleCoreHo();
        uint64_t curNL0 = nL0;
        uint64_t woL0 = tilingData_.get_woL0() == 0 ? 1UL : tilingData_.get_woL0();
        uint64_t fmapHiMax = (targetHo - 1) * attrInfo_.strideH + (shapeInfo_.kh - 1) * attrInfo_.dilationH + 1;
        uint64_t fmapWiMax = (tilingData_.get_singleCoreWo() - 1) * attrInfo_.strideW +
                             (shapeInfo_.kw - 1) * attrInfo_.dilationW + 1;
        uint64_t a1Bytes = fmapHiMax * fmapWiMax * ConvAlignB(shapeInfo_.ci, convOpsConstParams_.k0) *
                           static_cast<uint64_t>(ge::GetSizeByDataType(descInfo_.fMapDtype));
        if (a1Bytes <= A1_BAND_THRESHOLD_5162 && hoL0 < targetHo && curNL0 > 0) {
            constexpr uint64_t L0C_ELEMS_PER_HALF = (L0A_VIRTUAL_SIZE_5162 - L1_SIZE_5162) / CONST_VALUE_2 /
                                                    sizeof(int32_t);
            // nL0 must stay a multiple of n0: the weight offset of a tile and the scale buffer slots rely on it.
            const uint64_t n0 = convOpsConstParams_.n0;
            // The reshape halves nL0 step by step.
            uint64_t tryNL0 = curNL0 / CONST_VALUE_2 / n0 * n0;

            // Not below one n0 group
            while (tryNL0 >= n0) {
                uint64_t hoL0Max = L0C_ELEMS_PER_HALF / (woL0 * tryNL0);
                if (hoL0Max >= targetHo) {
                    nL0 = tryNL0;
                    hoL0 = targetHo;
                    hoReshaped = true;
                    OP_LOGD(paramInfo_.nodeType.c_str(),
                            "AscendC: 5162 full_load reshape (small A1): nL0 %lu -> %lu, hoL0/hoL1 -> %lu "
                            "(singleCoreHo=%lu, a1=%lu).",
                            curNL0, tryNL0, targetHo, targetHo, a1Bytes);
                    break;
                }
                tryNL0 = tryNL0 / CONST_VALUE_2 / n0 * n0;
            }
        }
    }

    // The kernels keep two slots of the scale (2048 bytes) and of the relu weight (1024 bytes) in the fixpipe
    // buffer, so nL0 is reduced to fit. This runs before the L0B check, which uses nL0.
    {
        const uint64_t n0 = convOpsConstParams_.n0;
        bool vecQuantUsed = tilingData_.get_quantMode0() == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ||
                            tilingData_.get_quantMode1() == static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
        bool vecReluUsed = tilingData_.get_reluMode0() == static_cast<uint8_t>(ReluMode::VECTORRELU) ||
                           tilingData_.get_reluMode1() == static_cast<uint8_t>(ReluMode::VECTORRELU);
        if (vecQuantUsed || vecReluUsed) {
            uint64_t maxNL0 = vecQuantUsed ? FB_SIZE_5162 / CONST_VALUE_2 / sizeof(uint64_t) :
                                             RELU_FB_SIZE_5162 / CONST_VALUE_2 / sizeof(float);
            maxNL0 = maxNL0 / n0 * n0;
            if (nL0 > maxNL0) {
                OP_LOGD(paramInfo_.nodeType.c_str(), "AscendC: 5162 smallkernel nL0 %lu -> %lu for the fixpipe buffer.",
                        nL0, maxNL0);
                nL0 = maxNL0;
            }
        }
    }

    // L0B of the two template families. The order matters: this function runs again when the tiling cache is hit,
    // and the result must not depend on the number of calls.
    bool stepFitsL0bHalf = false;
    if (ubFlow) {
        // UB fusion templates: L0B is split into two half slots (double buffer). A step above half a slot tightens
        // kL0 to whole k0 channel blocks (kL0 is then a multiple of k0 * kernelH * kernelW); when the whole K of
        // the weight fits into half a slot, kL0 takes the whole K. A channel block that does not fit into a half slot
        // is taken by full_load / weight_partload in the whole L0B as a single slot; fm_partload needs the two halves.
        const uint64_t n0 = convOpsConstParams_.n0;
        uint64_t weightDTypeSz = static_cast<uint64_t>(ge::GetSizeByDataType(descInfo_.weightDtype));
        uint64_t GK0 = C0_SIZE / weightDTypeSz;
        uint64_t n1Tile = conv_tiling::AlignB(nL0, n0) / n0;
        uint64_t cinAlign = ConvAlignB(shapeInfo_.ci, GK0);
        uint64_t weightKSize = cinAlign * shapeInfo_.kh * shapeInfo_.kw;
        bool isFmPartload = !al1Fullload && bl1Fullload && IsWeightNZFormat(descInfo_.weightFormat);
        bool kTotalFitsL0b = !isFmPartload && weightKSize * n1Tile * n0 * weightDTypeSz <= L0B_SIZE_5162 && khkw > 0 &&
                             weightKSize % khkw == 0 && weightKSize <= tilingData_.get_kAL1() &&
                             weightKSize <= tilingData_.get_kBL1() && tilingData_.get_kAL1() % weightKSize == 0 &&
                             tilingData_.get_kBL1() % weightKSize == 0;
        // L0B bytes of one k0 of K for this N tile
        uint64_t bytePerL0 = n1Tile * n0 * GK0 * weightDTypeSz;
        uint64_t bl0StepBytes = conv_tiling::AlignB(kL0, GK0) / GK0 * bytePerL0;
        uint64_t l0bHalf = L0B_SIZE_5162 / CONST_VALUE_2;
        if (bl0StepBytes > l0bHalf) {
            if (khkw == 0) {
                smallKernelRejectReason_ = "kernelH*kernelW is zero; L0B cannot be partitioned";
                return CONV_NOT_SMALL_KERNEL;
            }
            // One channel block is GK0 input channels with all kernelH * kernelW positions.
            uint64_t channelBlockBytes = bytePerL0 * khkw;
            uint64_t channelBlocks = l0bHalf / channelBlockBytes;
            stepFitsL0bHalf = channelBlocks > 0;
            if (channelBlocks == 0) {
                // full_load / weight_partload: the whole L0B as one slot
                channelBlocks = L0B_SIZE_5162 / channelBlockBytes;
            }
            if (channelBlocks == 0) {
                smallKernelRejectReason_ = "L0B is too small to hold one k0 channel block";
                return CONV_NOT_SMALL_KERNEL;
            }
            kL0 = channelBlocks * khkw * GK0;
        } else {
            stepFitsL0bHalf = true;
            if (weightKSize * n1Tile * n0 * weightDTypeSz <= l0bHalf && kTotalFitsL0b) {
                kL0 = weightKSize;
            }
        }
    } else {
        // Base templates: the single slot is checked first.
        // BLOCK_L0_N
        const uint64_t GN0 = convOpsConstParams_.n0;
        uint64_t weightDTypeSz = static_cast<uint64_t>(ge::GetSizeByDataType(descInfo_.weightDtype));
        // C0_SIZE / sizeof(WeightT)
        uint64_t GK0 = C0_SIZE / weightDTypeSz;
        // conv_tiling::AlignB(nL0, GN0)/GN0
        uint64_t n1Tile = conv_tiling::AlignB(nL0, GN0) / GN0;

        // The kernel requires kL0 to be a multiple of k0 * kernelH * kernelW.
        if (kL0 % (GK0 * khkw) != 0) {
            smallKernelRejectReason_ = "base small-kernel template requires kL0 to be a multiple of k0*kernelH*kernelW";
            return CONV_NOT_SMALL_KERNEL;
        }

        // The kernel then uses the whole L0B as one slot. fm_partload must not enter this mode.
        uint64_t cinAlign = ConvAlignB(shapeInfo_.ci, GK0);
        uint64_t weightKSize = cinAlign * shapeInfo_.kh * shapeInfo_.kw;
        bool isFmPartload = !al1Fullload && bl1Fullload && IsWeightNZFormat(descInfo_.weightFormat);
        bool singleSlot = !isFmPartload && weightKSize * n1Tile * GN0 * weightDTypeSz <= L0B_SIZE_5162 && khkw > 0 &&
                          weightKSize % khkw == 0 && weightKSize <= tilingData_.get_kAL1() &&
                          weightKSize <= tilingData_.get_kBL1() && tilingData_.get_kAL1() % weightKSize == 0 &&
                          tilingData_.get_kBL1() % weightKSize == 0;
        uint64_t stepK = singleSlot ? weightKSize : kL0;
        // full_load and weight_partload also use the whole L0B as one slot. fm_partload divides it into two.
        uint64_t bl0StepBytes = n1Tile * GN0 * conv_tiling::AlignB(stepK, GK0) * weightDTypeSz;
        if (bl0StepBytes > L0B_SIZE_5162) {
            smallKernelRejectReason_ = "base small-kernel template L0B footprint exceeds L0B capacity";
            return CONV_NOT_SMALL_KERNEL;
        }
        if (singleSlot) {
            kL0 = weightKSize;
        }
        stepFitsL0bHalf = bl0StepBytes <= L0B_SIZE_5162 / CONST_VALUE_2;
    }

    bool isWeightNZ = IsWeightNZFormat(descInfo_.weightFormat);
    uint64_t smallKernel = CONV_NOT_SMALL_KERNEL;
    if (al1Fullload && bl1Fullload && isWeightNZ) {
        smallKernel = CONV_SMALL_KERNEL;
    } else if (!al1Fullload && bl1Fullload && isWeightNZ && stepFitsL0bHalf && IsKSplitOk5162(kL0)) {
        smallKernel = CONV_SMALL_KERNEL_FM_PARTLOAD;
    } else if (!weightFull && isWeightNZ && IsKSplitOk5162(kL0)) {
        smallKernel = CONV_SMALL_KERNEL_WEIGHT_PARTLOAD;
    }
    if (smallKernel != CONV_NOT_SMALL_KERNEL) {
        tilingData_.set_nL0(static_cast<uint32_t>(nL0));
        tilingData_.set_hoL0(static_cast<uint32_t>(hoL0));
        if (hoReshaped) {
            tilingData_.set_hoL1(static_cast<uint32_t>(hoL0));
        }
        tilingData_.set_kL0(static_cast<uint32_t>(kL0));
    } else if (smallKernelRejectReason_ == nullptr ||
               std::string(smallKernelRejectReason_).find("no supported small-kernel") != std::string::npos) {
        if (!isWeightNZ) {
            smallKernelRejectReason_ = "weight format is not NZ/fractal-Z";
        } else if (!al1Fullload || !bl1Fullload) {
            smallKernelRejectReason_ = "L1 load mode does not satisfy full-load/fm-partload/weight-partload "
                                       "small-kernel template constraints";
        } else {
            smallKernelRejectReason_ = "small-kernel L1/L0B/K-split constraints were not satisfied";
        }
    }
    return smallKernel;
}

bool Conv2dBaseTiling::IsKSplitOk5162(uint64_t kL0)
{
    return kL0 != 0 && tilingData_.get_kAL1() >= kL0 && tilingData_.get_kBL1() >= kL0 &&
           tilingData_.get_kAL1() % kL0 == 0 && tilingData_.get_kBL1() % kL0 == 0;
}

bool Conv2dBaseTiling::IsSmallKernelBlocked()
{
    // innerBatch>1 fold is only produced by the M-mode NORMAL-conv algorithms
    // (EnableInnerBatchBasicBlock / CalFormulaicInnerBatch); any other innerBatch>1
    // scenario is unsupported (HW-mode / OPT-group never emit it).
    if (tilingData_.get_innerBatch() > 1 &&
        !(flagInfo_.mSplitModeFlag && flagInfo_.convGroupType == ConvGroupType::NORMAL_CONV)) {
        smallKernelRejectReason_ = "innerBatch > 1 fold is only supported for M-split NORMAL_CONV";
        return true;
    }
    if (flagInfo_.disContinuousFlag) {
        smallKernelRejectReason_ = "discontinuous input is not supported by the small kernel";
        return true;
    }
    // Not support weight UB or C04.
    if ((tilingData_.get_bUbNStep() > 0 && tilingData_.get_bUbKStep() > 0) || flagInfo_.enableC04Flag) {
        smallKernelRejectReason_ = "weight-UB or C04 mode is not supported by the small kernel";
        return true;
    }

    bool groupOk = (flagInfo_.convGroupType == ConvGroupType::NORMAL_CONV || tilingData_.get_groupOpt() == 1);
    if (!flagInfo_.mSplitModeFlag && !groupOk) {
        smallKernelRejectReason_ = "group convolution without M-split is not supported by the small kernel";
        return true;
    }

    // Pad must be smaller than kernel size (small kernel register-window logic
    // assumes pad < kernel; pad == kernel also breaks it).
    if (tilingData_.get_padLeft() >= tilingData_.get_kernelW() ||
        tilingData_.get_padRight() >= tilingData_.get_kernelW() ||
        tilingData_.get_padTop() >= tilingData_.get_kernelH() ||
        tilingData_.get_padBottom() >= tilingData_.get_kernelH()) {
        smallKernelRejectReason_ = "padding must be smaller than kernel size for the small kernel";
        return true;
    }

    return false;
}

void Conv2dBaseTiling::ClampMSplitHoL1()
{
    // M 模式主路径/simplified 的 L0A 2D set mStartPt 为 16bit, 窗口起点 posM 最大约
    // mAL1 + orgWo, 超 65535 地址回绕导致取数错位; 需在 tilingKey 生成前约束 hoL1。
    // SmallKernel 路径的 posM 为块内相对位置(不含 mAL1 累计项), 约束对其无正确性收益,
    // 且会扰动 smallKernel SEL 判定(al1Fullload 含 hoL1), 故跳过。
    if (!flagInfo_.mSplitModeFlag || GetSmallKernelVal() != CONV_NOT_SMALL_KERNEL) {
        return;
    }
    uint64_t hoL1 = tilingData_.get_hoL1();
    uint64_t hoL0 = tilingData_.get_hoL0();
    constexpr uint64_t M_START_PT_MAX = 0xFFFF;
    uint64_t mAL1Limit = M_START_PT_MAX > shapeInfo_.wo ? M_START_PT_MAX - shapeInfo_.wo : 0;
    if (hoL1 > mAL1Limit && hoL0 != 0) {
        OP_LOGD(paramInfo_.nodeType.c_str(),
                "AscendC: clamp M-mode hoL1 %lu -> %lu for 16bit mStartPt (orgWo %lu, hoL0 %lu).", hoL1,
                mAL1Limit / hoL0 * hoL0, shapeInfo_.wo, hoL0);
        tilingData_.set_hoL1(static_cast<uint32_t>(mAL1Limit / hoL0 * hoL0));
    }
}

uint64_t Conv2dBaseTiling::GetMmodeL0AlignDtypeSize() const
{
    auto outDtypeIter = dtypeSizeTab.find(descInfo_.outDtype);
    if (outDtypeIter == dtypeSizeTab.end() || outDtypeIter->second == 0) {
        return 0;
    }
    uint64_t dtypeSize = outDtypeIter->second;
    if (flagInfo_.extendConvFlag) {
        auto out1DtypeIter = dtypeSizeTab.find(descInfo_.out1Dtype);
        if (out1DtypeIter != dtypeSizeTab.end() && out1DtypeIter->second != 0) {
            dtypeSize = std::min(dtypeSize, static_cast<uint64_t>(out1DtypeIter->second));
        }
    }
    return dtypeSize;
}

uint64_t Conv2dBaseTiling::CalcMmodeL0AlignASize(uint64_t hoL0, uint64_t kL0)
{
    auto dtypeIt = dtypeSizeTab.find(descInfo_.fMapDtype);
    if (dtypeIt == dtypeSizeTab.end() || dtypeIt->second == 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    // Kernel L0A footprint depends on the SmallKernel strategy:
    // - WeightPartload uses pBufferFlag bit0 to pick full L0A (single) vs half L0A (ping-pong).
    // - Other SmallKernel pipelines always ping-pong L0A halves regardless of pBufferFlag bit0.
    uint64_t pbAL0 = conv_tiling::DOUBLE_BUFFER_NUM;
    if (GetSmallKernelVal() == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD &&
        (tilingData_.get_pBufferFlag() & L0A_PB_FLAG_BIT) == 0) {
        pbAL0 = conv_tiling::SINGLE_BUFFER_NUM;
    }
    return conv_tiling::CalcL0ASize(hoL0, kL0, convOpsConstParams_.m0, convOpsConstParams_.k0, pbAL0, dtypeIt->second,
                                    tilingData_.get_innerBatch());
}

uint64_t Conv2dBaseTiling::CalcMmodeL0AlignCSize(uint64_t hoL0, uint64_t nL0)
{
    uint64_t pbCL0 = (tilingData_.get_pBufferFlag() & L0C_PB_FLAG_BIT) != 0 ? conv_tiling::DOUBLE_BUFFER_NUM :
                                                                              conv_tiling::SINGLE_BUFFER_NUM;
    auto dtypeIt = dtypeMap.find(descInfo_.fMapDtype);
    if (dtypeIt == dtypeMap.end() || dtypeIt->second == ConvDtype::UNDEFINED) {
        return std::numeric_limits<uint64_t>::max();
    }
    auto sizeIt = conv_tiling::DTYPE_SIZE_TAB.find(conv_tiling::CUBE_TYPE_TAB.ToMadType(dtypeIt->second));
    if (sizeIt == conv_tiling::DTYPE_SIZE_TAB.end() || sizeIt->second == 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    return conv_tiling::CalcL0CSize(hoL0, nL0, convOpsConstParams_.m0, convOpsConstParams_.n0, pbCL0, sizeIt->second,
                                    tilingData_.get_innerBatch());
}

bool Conv2dBaseTiling::CheckMmodeL0Space(uint64_t value)
{
    uint64_t kL0 = tilingData_.get_kL0();
    return CalcMmodeL0AlignASize(value, kL0) <= apiInputPlatformInfo.l0ASize &&
           CalcMmodeL0AlignCSize(value, tilingData_.get_nL0()) <= apiInputPlatformInfo.l0CSize;
}

bool Conv2dBaseTiling::MmodeL0IterCountIncreases(uint64_t curValue, uint64_t newValue)
{
    // SmallKernel walks its M range directly in hoL0 chunks, so each core needs CeilDiv(coreDim, hoL0)
    // iterations. Reject align-down when the max core or the tail core needs more.
    auto iterCount = [](uint64_t dim, uint64_t tile) -> uint64_t { return ConvCeilDiv(dim, tile); };
    uint64_t coreDim = tilingData_.get_singleCoreHo();
    if (iterCount(coreDim, newValue) > iterCount(coreDim, curValue)) {
        return true;
    }
    uint64_t totalDim = static_cast<uint64_t>(shapeInfo_.ho) * static_cast<uint64_t>(shapeInfo_.wo);
    if (coreDim == 0 || totalDim <= coreDim) {
        return false;
    }
    uint64_t tailDim = totalDim % coreDim;
    return tailDim != 0 && iterCount(tailDim, newValue) > iterCount(tailDim, curValue);
}

uint64_t Conv2dBaseTiling::GetAlignedMmodeL0Value(uint64_t curValue)
{
    uint64_t dtypeSize = GetMmodeL0AlignDtypeSize();
    if (dtypeSize == 0 || MMODE_OUTPUT_ALIGN_BYTES % dtypeSize != 0 || curValue == 0) {
        return curValue;
    }
    uint64_t l1Tile = tilingData_.get_hoL1();
    uint64_t coreDim = tilingData_.get_singleCoreHo();
    if (l1Tile == 0 || curValue > coreDim) {
        return curValue;
    }
    uint64_t alignElem = MMODE_OUTPUT_ALIGN_BYTES / dtypeSize;
    if (curValue % alignElem == 0) {
        return curValue;
    }
    // Align up to 128B when it stays within the core range and the L0 budget.
    uint64_t alignedUp = ConvAlignB(curValue, alignElem);
    uint64_t upLimit = std::min(l1Tile, coreDim);
    if (alignedUp <= upLimit && CheckMmodeL0Space(alignedUp)) {
        return alignedUp;
    }
    OP_LOGD(paramInfo_.nodeType.c_str(),
            "AscendC: M-mode hoL0 align-up %lu rejected (cur %lu, coreDim %lu, upLimit %lu).", alignedUp, curValue,
            coreDim, upLimit);
    // Align-down only shrinks hoL0, so the L0 budget checked at tiling time still holds. After adjustment, SetTilingKey
    // recomputes the fmp tiling value and ReSetTilingKeyPara normalizes the final key into the registered SEL set, so
    // down-align may legitimately change the fmp tiling value without leaving an unregistered key.
    uint64_t alignedDown = curValue - curValue % alignElem;
    if (alignedDown == 0 || alignedDown > l1Tile || MmodeL0IterCountIncreases(curValue, alignedDown)) {
        OP_LOGD(paramInfo_.nodeType.c_str(),
                "AscendC: M-mode hoL0 align-down %lu rejected (cur %lu, coreDim %lu, l1Tile %lu).", alignedDown,
                curValue, coreDim, l1Tile);
        return curValue;
    }
    return alignedDown;
}

void Conv2dBaseTiling::AdjustMmodeL0Align()
{
    // NCHW only: effective in 5102 (DAV_5102) M mode and the SmallKernel path of lib api (fast) tiling; knowledge
    // repo / cache tiling is used as-is and never re-adjusted. Only hoL0 is aligned to the 128B output granularity.
    if (flagInfo_.useTilingRepo || flagInfo_.useTilingCache) {
        OP_LOGD(paramInfo_.nodeType.c_str(), "AscendC: skip M-mode L0 align for knowledge repo / cache tiling.");
        return;
    }
    if (opInfo_->npuArch != NpuArch::DAV_5102 || !flagInfo_.mSplitModeFlag || descInfo_.outFormat != ge::FORMAT_NCHW ||
        tilingData_.get_kL0() == 0 || convOpsConstParams_.k0 == 0 || convOpsConstParams_.m0 == 0 ||
        convOpsConstParams_.n0 == 0) {
        return;
    }
    if (GetSmallKernelVal() == CONV_NOT_SMALL_KERNEL) {
        OP_LOGD(paramInfo_.nodeType.c_str(), "AscendC: skip M-mode L0 align for non-SmallKernel.");
        return;
    }
    uint64_t dtypeSize = GetMmodeL0AlignDtypeSize();
    if (dtypeSize == 0 || MMODE_OUTPUT_ALIGN_BYTES % dtypeSize != 0) {
        return;
    }
    uint64_t alignElem = MMODE_OUTPUT_ALIGN_BYTES / dtypeSize;
    uint64_t coreDim = tilingData_.get_singleCoreHo();
    if (coreDim == 0 || coreDim % alignElem != 0) {
        OP_LOGD(paramInfo_.nodeType.c_str(),
                "AscendC: skip M-mode L0 align for unaligned singleCoreHo %lu (align %lu).", coreDim, alignElem);
        return;
    }

    uint64_t curL0 = tilingData_.get_hoL0();
    uint64_t alignedL0 = GetAlignedMmodeL0Value(curL0);
    if (alignedL0 == curL0) {
        return;
    }
    tilingData_.set_hoL0(static_cast<uint32_t>(alignedL0));
    SetMmodeDerivedScalarParams(tilingData_, tilingData_.get_hoL0(), tilingData_.get_woL0(), tilingData_.get_nL0(),
                                tilingData_.get_nBL1(), convOpsConstParams_.m0, convOpsConstParams_.n0, true);
    OP_LOGD(paramInfo_.nodeType.c_str(), "AscendC: adjust M-mode hoL0 %lu -> %lu for %luB output align.", curL0,
            alignedL0, MMODE_OUTPUT_ALIGN_BYTES);
}

uint64_t Conv2dBaseTiling::GetFmpTilingValForHWSplit(bool kAL1FullloadFlag)
{
    bool hoL1FullloadFlag = tilingData_.get_singleCoreHo() <= tilingData_.get_hoL1();
    bool woL1FullloadFlag = false;
    if (tilingData_.get_singleCoreWo() <= tilingData_.get_woL1() &&
        !(ConvCeilDiv(tilingData_.get_singleCoreWo(), tilingData_.get_woL0()) > 1 &&
          tilingData_.get_singleCoreWo() % convOpsConstParams_.m0 > 0 && tilingData_.get_hoL0() > 1)) {
        woL1FullloadFlag = true;
    }
    bool hoL0FullloadFlag = tilingData_.get_hoL1() == tilingData_.get_hoL0();
    bool woL0FullloadFlag = tilingData_.get_woL1() == tilingData_.get_woL0();
    if (kAL1FullloadFlag && hoL1FullloadFlag && woL1FullloadFlag) {
        return FULLLOAD_AL1;
    } else if (!kAL1FullloadFlag && hoL1FullloadFlag && hoL0FullloadFlag && woL1FullloadFlag && woL0FullloadFlag) {
        return ONLY_M_FULLLOAD_AL1_AL0;
    }
    return FMP_OTHER;
}

uint64_t Conv2dBaseTiling::GetL1PingPongVal()
{
    uint64_t l1PingPong = static_cast<uint64_t>(tilingData_.get_pBufferFlag() & L1A_L1B_PB_FLAG_MASK) >> L1_PB_OFFSET;
    if (IsDAV920Arch(opInfo_->npuArch)) {
        const uint64_t al1Bytes = tilingData_.get_aL1SpaceSize();
        const uint64_t k0 = convOpsConstParams_.k0;
        const uint64_t n0 = convOpsConstParams_.n0;
        const uint64_t cinOpt = optGroupInfo_.cinOpt != 0 ? optGroupInfo_.cinOpt : shapeInfo_.ci;
        const uint64_t coutOpt = optGroupInfo_.coutOpt != 0 ? optGroupInfo_.coutOpt : shapeInfo_.co;
        const uint64_t bl1Bytes = ConvAlignB(cinOpt, k0) * shapeInfo_.kh * shapeInfo_.kw * ConvAlignB(coutOpt, n0) *
                                  dtypeSizeTab.at(descInfo_.weightDtype);
        uint64_t biasBytes = 0;
        if (tilingData_.get_hasBias()) {
            biasBytes = ConvAlignB(
                static_cast<uint64_t>(tilingData_.get_singleCoreCo()) * dtypeSizeTab.at(descInfo_.biasDtype), C0_SIZE);
        }
        const uint64_t pingPongL1Bytes = DOUBLE_BUFFER_NUMS * al1Bytes + bl1Bytes + biasBytes;
        bool largePureDepthwise = descInfo_.fMapFormat == ge::FORMAT_NCHW &&
                                  descInfo_.weightFormat == ge::FORMAT_NCHW &&
                                  tilingKeyPara_.groupType == CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV &&
                                  shapeInfo_.ci == attrInfo_.groups && shapeInfo_.co == attrInfo_.groups &&
                                  attrInfo_.groups > DEPTHWISE_OPT_GROUP_ENLARGE_LIMIT &&
                                  pingPongL1Bytes <= static_cast<uint64_t>(opInfo_->l1Size);
        if (largePureDepthwise) {
            return L1_PB_ALL_OPEN;
        }
    }
    // in group conv: only care about bl1 pingpong
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        if (l1PingPong == L1_PB_BL1_OPEN || l1PingPong == L1_PB_ALL_OPEN) {
            return L1_PB_ALL_OPEN; // BL1_OPEN
        } else {
            return L1_PB_ALL_CLOSE; // BL1_CLOSE
        }
    }
    return l1PingPong;
}

uint64_t Conv2dBaseTiling::GetWeightUbTrans()
{
    // bUbKStep is always 0 except weight ub trans mode.
    if (tilingData_.get_bUbNStep() > 0 && tilingData_.get_bUbKStep() > 0) {
        return WEIGHT_UB_TRANS_OPEN;
    }

    return WEIGHT_UB_TRANS_CLOSE;
}

uint64_t Conv2dBaseTiling::GetEnableInnerBatch()
{
    if (tilingData_.get_innerBatch() > 1) {
        return shapeInfo_.kh == 1 && shapeInfo_.kw == 1 && attrInfo_.padTop == 0 && attrInfo_.padBottom == 0 &&
                       attrInfo_.padLeft == 0 && attrInfo_.padRight == 0 && attrInfo_.strideH == 1 &&
                       attrInfo_.strideW == 1 && attrInfo_.dilationH == 1 && attrInfo_.dilationW == 1 ?
                   CONV_INNER_BATCH_KERNEL_1X1_MULTI :
                   CONV_INNER_BATCH_MULTI;
    }
    return CONV_INNER_BATCH_SINGLE;
}

uint64_t Conv2dBaseTiling::GetFmapCopyMode()
{
    // bUbKStep is always 0 except weight ub trans mode.
    if (tilingData_.get_khUb() > 0 && tilingData_.get_kwUb() > 0) {
        return FMAP_DMA_MODE;
    }

    return FMAP_LOAD3D_MODE;
}

void Conv2dBaseTiling::ReSetTilingKeyPara()
{
    if (IsDAV920Arch(apiInputPlatformInfo.npuArch) && flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        return;
    }

    if (flagInfo_.convGroupType == ConvGroupType::ORI_GROUP_CONV ||
        tilingKeyPara_.groupType == CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV) {
        return;
    }
    bool weightTilingResetFlag = tilingKeyPara_.weightTiling == 1 &&
                                 !(tilingKeyPara_.fmpTiling == 1 && tilingKeyPara_.outputOrder == 1);
    if (weightTilingResetFlag) {
        tilingKeyPara_.weightTiling = WEIGHT_OTHER;
    }

    bool fmpTilingResetFlag = tilingKeyPara_.fmpTiling == 1 &&
                              !(tilingKeyPara_.weightTiling == 1 && tilingKeyPara_.outputOrder == 1);
    if (fmpTilingResetFlag) {
        tilingKeyPara_.fmpTiling = FMP_OTHER;
    }
    // The scene routes keys into CONV2D_OPT_GROUP_PRELOAD_SEL (SmallKernel {0,1,2} only);
    // the weight-partload key must keep its natural fmp/weight tiling values to land in
    // its dedicated SEL instead.
    bool sceneFlag = flagInfo_.convGroupType == ConvGroupType::OPT_GROUP_CONV &&
                     tilingKeyPara_.fmapCppyMode == FMAP_LOAD3D_MODE && tilingData_.get_innerBatch() == 1 &&
                     tilingData_.get_hoL1() == tilingData_.get_hoL0() &&
                     tilingKeyPara_.smallKernel != CONV_SMALL_KERNEL_WEIGHT_PARTLOAD;
    if (!flagInfo_.mSplitModeFlag) {
        sceneFlag = sceneFlag && tilingData_.get_woL1() == tilingData_.get_woL0();
    }
    bool otherFlag = tilingData_.get_iterateMNOrder() == 0 && tilingKeyPara_.l1PingPong == L1_PB_ALL_OPEN;
    if (sceneFlag && otherFlag) {
        bool updateFmapTilingFlag = true;
        if (flagInfo_.mSplitModeFlag) {
            tilingKeyPara_.fmpTiling = GetFmpTilingValForMSplit(updateFmapTilingFlag);
        } else {
            tilingKeyPara_.fmpTiling = GetFmpTilingValForHWSplit(updateFmapTilingFlag);
        }
        // FULLLOAD_BL1 requires nBL1 >= singleCoreCo; otherwise force a non-FULLLOAD value.
        if (tilingData_.get_nBL1() >= tilingData_.get_singleCoreCo()) {
            tilingKeyPara_.weightTiling = FULLLOAD_BL1;
        } else if (tilingKeyPara_.weightTiling == FULLLOAD_BL1) {
            tilingKeyPara_.weightTiling = WEIGHT_OTHER;
        }
    }
}

uint64_t Conv2dBaseTiling::GetNoPad() const
{
    if (attrInfo_.padTop == 0 && attrInfo_.padBottom == 0 && attrInfo_.padLeft == 0 && attrInfo_.padRight == 0) {
        return CONV_NO_PAD;
    }

    return CONV_HAS_PAD;
}

uint64_t Conv2dBaseTiling::GetConvToL1Mode() const
{
    if (!IsArch5162(opInfo_->npuArch)) {
        return CONV_TO_L1_DISABLE;
    }

    if (!conv2dApiTiling_.GetIsWeightBypassL1() && conv2dApiTiling_.GetIsTilingKh()) {
        return CONV_TO_L1_ENABLE_TILING_KH;
    }

    if (!conv2dApiTiling_.GetIsWeightBypassL1()) {
        return CONV_TO_L1_ENABLE_L1;
    }
    return CONV_TO_L1_ENABLE_WEIGHT_BY_PASS;
}

ge::graphStatus Conv2dBaseTiling::SetTilingKey()
{
    tilingKeyPara_.groupType = GetGroupTypeVal();
    tilingKeyPara_.fmpTiling = GetFmpTilingVal();
    tilingKeyPara_.weightTiling = GetWeightTilingVal();
    tilingKeyPara_.l1PingPong = GetL1PingPongVal();
    tilingKeyPara_.l0PingPong = GetL0PingPongVal();
    tilingKeyPara_.outputOrder = GetOutputOrderVal();
    tilingKeyPara_.enableSmallChannel = static_cast<uint64_t>(flagInfo_.enableC04Flag);
    tilingKeyPara_.weightUbTrans = GetWeightUbTrans();
    tilingKeyPara_.fmapCppyMode = GetFmapCopyMode();
    tilingKeyPara_.innerBatch = GetEnableInnerBatch();
    tilingKeyPara_.isAswt = IsDAV920Arch(opInfo_->npuArch) && flagInfo_.isASWT ? CONV_ASWT_ENABLE : CONV_ASWT_DISABLE;
    if (IsWeightNZFormat(descInfo_.weightFormat) && !IsArch5162(opInfo_->npuArch)) {
        tilingKeyPara_.batchOne = static_cast<uint64_t>(tilingData_.get_singleCoreBatch() == 1);
        tilingKeyPara_.noPad = GetNoPad();
        tilingKeyPara_.smallWeight = GetSmallWeightVal();
    }
    tilingKeyPara_.smallKernel = GetSmallKernelVal();
    // The kernel-split template reuses SmallKernel=CONV_SMALL_KERNEL and is distinguished by ConvToL1=TILING_KH.
    // Other small-kernel templates keep the original SmallKernel value with ConvToL1=DISABLE.
    const bool cutKTemplate = tilingKeyPara_.smallKernel == CONV_SMALL_KERNEL_CUT_K;
    const uint64_t smallKernelKey = cutKTemplate ? CONV_SMALL_KERNEL : tilingKeyPara_.smallKernel;
    // UB post-processing and dual output are implemented only by the 5162 small-kernel templates.
    // The LUT activation is also handled by legacy templates and does not require a small kernel.
    if (IsArch5162(opInfo_->npuArch) && tilingKeyPara_.smallKernel == CONV_NOT_SMALL_KERNEL &&
        !ValidateUbPostProcessTilingKey(tilingKeyPara_.smallKernel)) {
        const char* rejectReason = smallKernelRejectReason_ != nullptr ? smallKernelRejectReason_ :
                                                                         "unknown small-kernel constraint";
        OP_LOGE(paramInfo_.nodeType.c_str(),
                "AscendC: %s requires a small-kernel template on the current arch, but GetSmallKernelVal selected "
                "CONV_NOT_SMALL_KERNEL. Reason: %s. Legacy/non-small-kernel fallback is not supported for this "
                "operator.",
                paramInfo_.nodeType.c_str(), rejectReason);
        return ge::GRAPH_FAILED;
    }
    ReSetTilingKeyPara();
    // When smallkernel is active, ConvToL1 is fixed to DISABLE. Non-5162 architectures keep the original behavior.
    tilingKeyPara_.convToL1 = cutKTemplate ? CONV_TO_L1_ENABLE_TILING_KH :
                                             (tilingKeyPara_.smallKernel != CONV_NOT_SMALL_KERNEL ? CONV_TO_L1_DISABLE :
                                                                                                    GetConvToL1Mode());
    if (IsWeightNZFormat(descInfo_.weightFormat) && !IsArch5162(opInfo_->npuArch)) {
        tilingKey_ = GET_TPL_TILING_KEY(
            tilingKeyPara_.fmpTiling, tilingKeyPara_.weightTiling, tilingKeyPara_.l1PingPong, tilingKeyPara_.l0PingPong,
            tilingKeyPara_.outputOrder, tilingKeyPara_.groupType, tilingKeyPara_.enableSmallChannel,
            tilingKeyPara_.weightUbTrans, tilingKeyPara_.fmapCppyMode, tilingKeyPara_.innerBatch,
            tilingKeyPara_.batchOne, tilingKeyPara_.noPad, tilingKeyPara_.smallWeight, tilingKeyPara_.smallKernel,
            tilingKeyPara_.isAswt);
    } else {
        tilingKey_ = GET_TPL_TILING_KEY(
            tilingKeyPara_.fmpTiling, tilingKeyPara_.weightTiling, tilingKeyPara_.l1PingPong, tilingKeyPara_.l0PingPong,
            tilingKeyPara_.outputOrder, tilingKeyPara_.groupType, tilingKeyPara_.enableSmallChannel,
            tilingKeyPara_.weightUbTrans, tilingKeyPara_.fmapCppyMode, tilingKeyPara_.innerBatch, 0, 0, 0,
            smallKernelKey, tilingKeyPara_.isAswt, tilingKeyPara_.convToL1);
    }

    OP_LOGD(paramInfo_.nodeType.c_str(), "AscendC: c04 mode status is: %d.", flagInfo_.enableC04Flag);
    std::stringstream ss;
    ss << "AscendC: tiling key: " << tilingKey_ << ". fmpTiling[" << tilingKeyPara_.fmpTiling << "], weightTiling["
       << tilingKeyPara_.weightTiling << "], l1PingPong[" << tilingKeyPara_.l1PingPong << "], l0PingPong["
       << tilingKeyPara_.l0PingPong << "], outputOrder[" << tilingKeyPara_.outputOrder << "], groupType["
       << tilingKeyPara_.groupType << "], enableSmallChannel[" << tilingKeyPara_.enableSmallChannel
       << "], weightUbTrans[" << tilingKeyPara_.weightUbTrans << "], fmapCppyMode[" << tilingKeyPara_.fmapCppyMode
       << "], innerBatch[" << tilingKeyPara_.innerBatch << "], batchOne[" << tilingKeyPara_.batchOne << "], noPad["
       << tilingKeyPara_.noPad << "], smallWeight[" << tilingKeyPara_.smallWeight << "], smallKernel["
       << tilingKeyPara_.smallKernel << "], isAswt[" << tilingKeyPara_.isAswt << "], convToL1["
       << tilingKeyPara_.convToL1 << "].";
    OP_LOGD(paramInfo_.nodeType.c_str(), "%s", ss.str().c_str());
    return ge::GRAPH_SUCCESS;
}

bool Conv2dBaseTiling::IsUbQuantFlowFor5162(bool) const { return false; }

void Conv2dBaseTiling::AdjustSmallKernelUbTilingFor5162(uint64_t&, uint64_t&) {}

bool Conv2dBaseTiling::ValidateUbPostProcessTilingKey(uint64_t) const
{
    // ExtendConv2D dual-output requires the 5162 small-kernel template; FusedExtendConv2dTiling additionally
    // requires a non-NONE fuse_type in its override.
    return attrInfo_.dualOutput == 0;
}

} // namespace conv_ops_tiling
} // namespace optiling
