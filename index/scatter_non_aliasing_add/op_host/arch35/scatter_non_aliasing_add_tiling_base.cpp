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
 * \file scatter_non_aliasing_add_tiling_base.cpp
 * \brief ascendc scatter non aliasing add tiling cpp
 */

#include <limits>
#include <cstring>
#include "securec.h"

#include "scatter_non_aliasing_add_tiling_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"

using namespace AscendC;

namespace optiling {
static constexpr uint16_t INPUT_IDX_INDICES = 1;
static constexpr uint16_t INPUT_IDX_UPDATES = 2;
static constexpr uint16_t OUTPUT_IDX_SHAPE = 0;
static constexpr uint16_t RANK_MIN_VALUE = 1;
static constexpr uint16_t RANK_MAX_VALUE = 8;
static constexpr uint64_t MIN_TILING_SIZE = 128;
static constexpr uint32_t DCACHE_SIZE = 32U * 1024U;
static constexpr uint32_t INPUT_ADDRESS_IN_INT32 = 100;
static constexpr uint32_t INPUT_ADDRESS_IN_INT64 = 200;
static constexpr uint32_t ONE = 1;
static constexpr int64_t TWO = 2;
static constexpr uint32_t THREE = 3;

static constexpr uint64_t DB_BUFFER = 2;
static constexpr uint64_t RESERVE_SIZE = 256;
static constexpr int64_t ALIGN_SIZE = 32;
static constexpr int64_t MIN_HANDLE_SIZE = 128;
static constexpr int64_t SIMD_NONDETERMINSTIC_MIN_HANDLE_SIZE = 4096;
static constexpr int64_t MIN_SIZE_SIMD_NONDETERMINSTIC = 128;
static constexpr int64_t INDICES_MIN_SCATTER_NAA_BLOCK_SIZE = 1024;
static constexpr int64_t DMA_SPLIT_LIMT_SIZE = 2048;
static constexpr int64_t INT32_BYTES = 4;
static constexpr int64_t FP32_BYTES = 4;
static constexpr int64_t BASE_UPDATES_SIZE = 1024;
static constexpr int64_t SORT_LIMIT = 5;
static constexpr int64_t SORT_LIMIT_960 = 20;
static constexpr int64_t SIMD_SORT_LIMIT = 100;
static constexpr int64_t FULL_LOAD_LIMIT = 16;
static constexpr int64_t CORE_NUM = 64;
static constexpr float THRESHOLD_FACTOR = 0.1;
static constexpr int64_t CUT_THRESHOLD = 128;
static constexpr int64_t SPLIT_THRESHOLD = 64;
// SIMD split-after 路径在 afterAxis 很大且索引走 int16 cast 时会因 UB 预算贴边导致
// 实际 InitBaseBuffer 分配略超 UB，进而触发 VEC_ERROR；超过该字节数时回退到通用
// (Block/UbTiling) 路径以保证正确性。
static constexpr int64_t SIMD_SPLIT_AFTER_UB_SAFE_BYTES = 512 * 1024;

static constexpr uint64_t CASTMODE1 = 1; // int32 Cast int16
static constexpr uint64_t CASTMODE2 = 2; // int64 Cast int32
static constexpr uint64_t CASTMODE3 = 3; // int64 Cast int16
static constexpr uint64_t CASTMODE4 = 4; // int32 Cast uint8
static constexpr uint64_t CASTMODE5 = 5; // int64 Cast uint8

ge::graphStatus ScatterNonAliasingAddSimtTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(opName, "fail to get platform info"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((aivNum <= 0), OP_LOGE(opName, "ScatterNonAliasingAddSimtTiling fail to get totalCoreNum_."),
                return ge::GRAPH_FAILED);
    totalCoreNum_ = aivNum;
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    OP_CHECK_IF((ubSizePlatForm <= DCACHE_SIZE), OP_LOGE(opName, "ub size less than Dcache Size. please check"),
                return ge::GRAPH_FAILED);
    // UB Size Need reserve space for Dcache / CCEC Compile Stack.
    ubSize_ = ubSizePlatForm - DCACHE_SIZE;
    auto res = context_->SetLocalMemorySize(ubSize_);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName, "SetLocalMemorySize ubSize = %ld failed.", ubSize_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_, "platformInfo is nullptr."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    isAscend960DT_ = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 ||
                     ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9202;

    auto var = context_->GetInputTensor(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, var);
    auto varShapeSize = var->GetShapeSize();
    if (varShapeSize <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "var", std::to_string(varShapeSize).c_str(),
                                                  "outputShapeSize must be greater than 0");
        return ge::GRAPH_FAILED;
    }
    auto varDesc = context_->GetInputDesc(INPUT_IDX_UPDATES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varDesc);
    auto varDtype = varDesc->GetDataType();
    varTypeSize_ = ge::GetSizeByDataType(varDtype);

    auto indices = context_->GetInputTensor(INPUT_IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indices);
    indiceShapeSize = indices->GetShapeSize();
    if (indiceShapeSize < 0UL) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "indices", std::to_string(indiceShapeSize).c_str(),
                                                  "indices shapeSize must not be negative");
        return ge::GRAPH_FAILED;
    }
    auto indicesDesc = context_->GetInputDesc(INPUT_IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesDesc);
    indiceDtype_ = indicesDesc->GetDataType();
    indicesTypeSize_ = ge::GetSizeByDataType(indiceDtype_);

    auto indiceShape = indices->GetStorageShape();
    auto indiceDims = indiceShape.GetDimNum();
    rankSize_ = indiceShape.GetDim(indiceDims - 1);
    if (RANK_MIN_VALUE > static_cast<uint16_t>(rankSize_) || static_cast<uint16_t>(rankSize_) > RANK_MAX_VALUE) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "rankSize", std::to_string(rankSize_).c_str(),
                                              "rankSize must be in the range [1, 7]");
        return ge::GRAPH_FAILED;
    }

    auto updates = context_->GetInputTensor(INPUT_IDX_UPDATES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updates);
    updateShapeSize = updates->GetShapeSize();
    if (updateShapeSize < 0UL) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "updates", std::to_string(updateShapeSize).c_str(),
                                                  "updates shapeSize must not be negative");
        return ge::GRAPH_FAILED;
    }

    auto updateDesc = context_->GetInputDesc(INPUT_IDX_UPDATES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updateDesc);
    updateDtype_ = updateDesc->GetDataType();
    if (updateDtype_ != varDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            opName, "updates, var", (Ops::Base::ToString(updateDtype_) + ", " + Ops::Base::ToString(varDtype)).c_str(),
            "The dtype of updates and var must be the same");
        return ge::GRAPH_FAILED;
    }

    auto outputShape = context_->GetOutputShape(OUTPUT_IDX_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    auto shapeValue = outputShape->GetStorageShape();
    uint64_t shapeRank = shapeValue.GetDimNum();
    if (shapeRank < rankSize_ || shapeRank > OPTILING_MAX_SHAPE_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "output", std::to_string(shapeRank).c_str(),
                                                 "output dimension count must be >= rankSize and <= supported maximum");
        return ge::GRAPH_FAILED;
    }

    for (uint64_t idx = 0; idx < shapeRank; idx++) {
        int64_t dim = shapeValue.GetDim(idx);
        if (dim < 0) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "output", std::to_string(dim).c_str(),
                                                     "output dimensions must be non-negative");
            return ge::GRAPH_FAILED;
        }
        uint64_t unsignedDim = static_cast<uint64_t>(dim);
        if (unsignedDim != 0 && outputShapeSize > std::numeric_limits<uint64_t>::max() / unsignedDim) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "output", std::to_string(dim).c_str(),
                                                     "output element count overflows uint64_t");
            return ge::GRAPH_FAILED;
        }
        outPutShape[idx] = unsignedDim;
        outputShapeSize *= unsignedDim;
    }
    varDimNum_ = shapeRank;

    if (indiceShapeSize == 0 || updateShapeSize == 0) {
        return ge::GRAPH_SUCCESS;
    }
    // indicesAxis_ equal updatesInAxis
    indicesAxis_ = static_cast<int64_t>(indiceShapeSize / rankSize_);
    afterAxis_ = static_cast<int64_t>(updateShapeSize) / indicesAxis_;
    varInAxis_ = varShapeSize / afterAxis_;

    SelectTiling();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::GetCastType()
{
    indiceCastDtype_ = indiceDtype_;

    if (indiceDtype_ == ge::DT_INT32) {
        if (varInAxis_ < UINT8_MAX) {
            indiceCastMode_ = CASTMODE4; // int32 Cast uint8
            indiceCastDtype_ = ge::DT_UINT8;
        } else if (varInAxis_ < INT16_MAX) {
            indiceCastMode_ = CASTMODE1; // int32 Cast int16
            indiceCastDtype_ = ge::DT_INT16;
        }
    } else {
        if (varInAxis_ < UINT8_MAX) {
            indiceCastMode_ = CASTMODE5; // int64 Cast uint8
            indiceCastDtype_ = ge::DT_UINT8;
        } else if (varInAxis_ < INT16_MAX) {
            indiceCastMode_ = CASTMODE3; // int64 Cast int16
            indiceCastDtype_ = ge::DT_INT16;
        } else if (varInAxis_ < INT32_MAX) {
            indiceCastMode_ = CASTMODE2; // int64 Cast int32
            indiceCastDtype_ = ge::DT_INT32;
        }
    }

    if (indiceCastMode_ != 0) {
        indiceCastDtypeSize_ = ge::GetSizeByDataType(indiceCastDtype_);
    }
    return ge::GRAPH_SUCCESS;
}

void ScatterNonAliasingAddSimtTiling::SelectTiling()
{
    if (afterAxis_ * varTypeSize_ >= MIN_SIZE_SIMD_NONDETERMINSTIC && updateDtype_ != ge::DT_INT64) {
        isSimdNonDeterminstic_ = 1;
    }
    // 是否排序
    int64_t sortLimit = isAscend960DT_ ? SORT_LIMIT_960 : SORT_LIMIT;
    if (indicesAxis_ / varInAxis_ >= sortLimit && updateDtype_ != ge::DT_INT64) {
        isSort_ = 1;
    }

    // 规避参考实现 SIMD split-after 路径在「afterAxis 很大 + 索引 int16 cast」组合下的
    // UB 贴边溢出（上板表现为 VEC_ERROR）。命中时关闭 SIMD 标记，回退到通用路径。
    if (isSimdNonDeterminstic_ == 1) {
        int64_t afterBytes = afterAxis_ * varTypeSize_;
        int64_t coreNum = totalCoreNum_ > 0 ? static_cast<int64_t>(totalCoreNum_) : CORE_NUM;
        int64_t splitThresh = coreNum * MIN_HANDLE_SIZE / varTypeSize_;
        bool wouldSplitAfter = (afterAxis_ > splitThresh) || (indicesAxis_ < (coreNum / TWO));
        bool wouldSingleCol = (afterBytes > SIMD_NONDETERMINSTIC_MIN_HANDLE_SIZE) &&
                              (indicesAxis_ > (coreNum * SPLIT_THRESHOLD));
        bool castInt16 = (varInAxis_ >= UINT8_MAX) && (varInAxis_ < INT16_MAX);
        if (wouldSplitAfter && !wouldSingleCol && castInt16 && indicesAxis_ >= TWO &&
            afterBytes > SIMD_SPLIT_AFTER_UB_SAFE_BYTES) {
            isSimdNonDeterminstic_ = 0;
        }
    }

    // int32 落到普通 SIMT 路径时通过 asc_atomic_add 累加，底层按 float32 计算；当同一目标被
    // 重复累加的量级超过 2^24 时会丢失整数精度（指数级重复累加场景实测偏差 ~1e4）。
    // 路由到 sort 路径，其重复累加使用 int32 寄存器精确相加（COMPUTE_TYPE=int32）。
    if (isSimdNonDeterminstic_ == 0 && isSort_ == 0 && updateDtype_ == ge::DT_INT32) {
        isSort_ = 1;
    }
}

void ScatterNonAliasingAddSimtTiling::BlockTiling()
{
    auto typeSize = ge::GetSizeByDataType(updateDtype_);
    alignFactor = Ops::Base::GetUbBlockSize(context_) / typeSize;
    auto blockFactor = Ops::Base::CeilDiv(updateShapeSize, static_cast<uint64_t>(totalCoreNum_));
    auto blockAlignFactor = Ops::Base::CeilDiv(blockFactor, alignFactor) * alignFactor;
    blockTilingSize = std::max(static_cast<uint64_t>(blockAlignFactor), MIN_TILING_SIZE);
    blockNum = Ops::Base::CeilDiv(updateShapeSize, blockTilingSize);
    tailBlockTilingSize = updateShapeSize - blockTilingSize * (blockNum - 1UL);
    OP_LOGD(opName,
            "updateShapeSize = %lld, blockFactor = %lld, blockAlignFactor = %lld,"
            "blockTilingSize = %d, tailBlockTilingSize = %d",
            updateShapeSize, blockFactor, blockAlignFactor, blockTilingSize, tailBlockTilingSize);
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::UbTiling()
{
    if (indiceShapeSize == static_cast<uint64_t>(0) || updateShapeSize == static_cast<uint64_t>(0)) {
        return ge::GRAPH_SUCCESS;
    }
    // halfUbSize for double buffer
    auto halfUbSize = ubSize_ / DB_BUFFER;
    auto indiceNum = indiceShapeSize / rankSize_;
    sliceSize = updateShapeSize / indiceNum;
    OP_CHECK_IF(sliceSize == static_cast<uint64_t>(0),
                OP_LOGE(opName, "sliceSize %lu is zero. please check.", sliceSize), return ge::GRAPH_FAILED);
    auto updateTypeSize = ge::GetSizeByDataType(updateDtype_);
    indiceDtype_ = context_->GetInputDesc(INPUT_IDX_INDICES)->GetDataType();
    auto indiceTypeSize = ge::GetSizeByDataType(indiceDtype_);
    // sliceUb : the required size of UB for one scatter operation;
    auto sliceUb = sliceSize * updateTypeSize + rankSize_ * indiceTypeSize;
    sliceUb = Ops::Base::CeilDiv(static_cast<uint64_t>(sliceUb), alignFactor) * alignFactor;
    if (sliceUb > halfUbSize) {
        // for scatter operator. At least  rank size index need to be move in UB.
        ubTilingSize = (halfUbSize - rankSize_ * indiceTypeSize) / updateTypeSize;
    } else {
        // calculate the size of updates that need to be move in UB
        auto maxIndiceCnt = halfUbSize / sliceUb;
        ubTilingSize = maxIndiceCnt * sliceSize;
    }
    OP_LOGD(opName, "sliceUb = %lu, halfUbSize = %u, ubTilingSize = %u", sliceUb, halfUbSize, ubTilingSize);
    return ge::GRAPH_SUCCESS;
}

uint32_t ScatterNonAliasingAddSimtTiling::GetSortTmpSize(ge::DataType dataType, uint32_t lastAxisNum, bool isDescend)
{
    std::vector<int64_t> shapeVec = {lastAxisNum};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGD(context_->GetNodeName(), "Need tmp buffer %u byte for ac sort api", maxValue);
    return maxValue;
}

void ScatterNonAliasingAddSimtTiling::DoOpTilingSplitAfter()
{
    int64_t ubSize = static_cast<int64_t>((ubSize_ - RESERVE_SIZE));
    ubSize = ubSize - MIN_HANDLE_SIZE * FP32_BYTES; // maxScore
    int64_t alignNum = ALIGN_SIZE / varTypeSize_;
    int64_t afterAxisSize = afterAxis_ * varTypeSize_;
    /* split afterAxis */
    if (afterAxisSize < CUT_THRESHOLD) {
        eachCoreAfterAxisCount_ = afterAxis_;
        usedCoreNumBefore_ = ONE;
        tailCoreAfterAxisCount_ = afterAxis_;
    } else {
        eachCoreAfterAxisCount_ = Ops::Base::CeilDiv(afterAxis_, totalCoreNum_);
        usedCoreNumBefore_ = Ops::Base::CeilDiv(afterAxis_, eachCoreAfterAxisCount_);
        tailCoreAfterAxisCount_ = afterAxis_ - eachCoreAfterAxisCount_ * (usedCoreNumBefore_ - 1);
    }

    auto ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    /* 同地址优化:搬入多少行indices,就搬入相同行数的updates, strideBuf放在RESERVE_SIZE中:
     * indicesFactor_: outOfsetBuf + indiecesQue + (sortIndicesQue + 2 * shiftOfset) + originIdxQue +
     *                 (uniqueIdCntQue_ + 1) + updateSumIdxQue_,
     * indicesFactor_ * eachCoreAfterAxisCount_: updatesQue_ + updateSumQue_
     */
    int64_t indicesSize = 0;
    if (!indiceCastMode_) {
        indicesSize = Ops::Base::CeilAlign(rankSize_ * indicesTypeSize_, ubBlock) +
                      Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                      Ops::Base::CeilAlign(indicesTypeSize_ + TWO * ALIGN_SIZE, ubBlock) +
                      Ops::Base::CeilAlign(INT32_BYTES, ubBlock) + Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                      Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) + GetSortTmpSize(indiceDtype_, 1, false);
    } else {
        indicesSize = Ops::Base::CeilAlign(rankSize_ * indicesTypeSize_, ubBlock) +
                      Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                      Ops::Base::CeilAlign(indiceCastDtypeSize_, ubBlock) +
                      Ops::Base::CeilAlign(indiceCastDtypeSize_ + TWO * ALIGN_SIZE, ubBlock) +
                      Ops::Base::CeilAlign(INT32_BYTES, ubBlock) + Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                      Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) + GetSortTmpSize(indiceCastDtype_, 1, false);
    }
    int64_t oneBlockSize = indicesSize + (varTypeSize_ + FP32_BYTES) * eachCoreAfterAxisCount_;
    indicesFactor_ = ubSize / oneBlockSize;

    int64_t occupy = 0;
    if (!indiceCastMode_) {
        occupy = Ops::Base::CeilAlign(rankSize_ * indicesTypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(indicesTypeSize_ + TWO * ALIGN_SIZE, ubBlock) +
                 Ops::Base::CeilAlign(INT32_BYTES, ubBlock) + Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                 Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(varTypeSize_ * eachCoreAfterAxisCount_, ubBlock) +
                 Ops::Base::CeilAlign(FP32_BYTES * eachCoreAfterAxisCount_, ubBlock) +
                 GetSortTmpSize(indiceDtype_, 1, false);
    } else {
        occupy = Ops::Base::CeilAlign(rankSize_ * indicesTypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) + Ops::Base::CeilAlign(indiceCastDtypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(indiceCastDtypeSize_ + TWO * ALIGN_SIZE, ubBlock) +
                 Ops::Base::CeilAlign(INT32_BYTES, ubBlock) + Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                 Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                 Ops::Base::CeilAlign(varTypeSize_ * eachCoreAfterAxisCount_, ubBlock) +
                 Ops::Base::CeilAlign(FP32_BYTES * eachCoreAfterAxisCount_, ubBlock) +
                 GetSortTmpSize(indiceCastDtype_, 1, false);
    }

    if (occupy > ubSize) {
        int64_t indicesUbSize = std::min(INDICES_MIN_SCATTER_NAA_BLOCK_SIZE, indicesAxis_ * indicesSize);
        /* indicesBuf_ + outOfstBuf_ */
        indicesFactor_ = Ops::Base::CeilAlign(indicesUbSize, ALIGN_SIZE) / indicesSize;
        int64_t updatesSize = Ops::Base::CeilAlign((FP32_BYTES)*indicesFactor_, ubBlock) +
                              Ops::Base::CeilAlign((varTypeSize_)*indicesFactor_, ubBlock);
        afterAxisFactor_ = (ubSize - indicesFactor_ * indicesSize) / updatesSize;
        afterAxisFactor_ = Ops::Base::FloorAlign(afterAxisFactor_, alignNum);
    } else {
        afterAxisFactor_ = Ops::Base::CeilAlign(eachCoreAfterAxisCount_, alignNum);
        indicesFactor_ = ubSize / (afterAxisFactor_ * (varTypeSize_ + FP32_BYTES) + indicesSize);

        int64_t restSize = static_cast<int64_t>(-1);
        int64_t indicesDtypeCastSize = indiceCastMode_ ? indiceCastDtypeSize_ : 0;
        int64_t indicesRealTypeSize = indiceCastMode_ ? indiceCastDtypeSize_ : indicesTypeSize_;
        ge::DataType sortTmpType = indiceCastMode_ ? indiceCastDtype_ : indiceDtype_;

        while (restSize <= 0) {
            restSize = ubSize -
                       (Ops::Base::CeilAlign(indicesFactor_ * rankSize_ * indicesTypeSize_, ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * indicesDtypeCastSize, ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * (indicesRealTypeSize + TWO * ALIGN_SIZE), ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * INT32_BYTES, ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * (INT32_BYTES * TWO), ubBlock) +
                        Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                        indicesFactor_ * Ops::Base::CeilAlign((varTypeSize_)*eachCoreAfterAxisCount_, ubBlock) +
                        indicesFactor_ * Ops::Base::CeilAlign((FP32_BYTES)*eachCoreAfterAxisCount_, ubBlock) +
                        GetSortTmpSize(sortTmpType, indicesFactor_, false));
            if (restSize >= 0) {
                if (indicesFactor_ > indicesAxis_) {
                    indicesFactor_ = indicesAxis_;
                }
                break;
            }
            --indicesFactor_;
        }
        // indicesFactor_ = Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ALIGN_SIZE) / indicesTypeSize_;
    }

    /* 每个核分的indices相同 */
    indicesLoopSize_ = Ops::Base::CeilDiv(indicesAxis_, indicesFactor_);
    indiceTailNum_ = indicesAxis_ - (indicesLoopSize_ - 1) * indicesFactor_;

    /* 主核循环次数 */
    updateLoopSize_ = Ops::Base::CeilDiv(eachCoreAfterAxisCount_, afterAxisFactor_);
    /* 主核尾loop处理afterAxis大小 */
    updateTailNum_ = eachCoreAfterAxisCount_ - (updateLoopSize_ - 1) * afterAxisFactor_;

    /* 尾核循环次数 */
    tailUpdateLoopSize_ = Ops::Base::CeilDiv(tailCoreAfterAxisCount_, afterAxisFactor_);
    /* 尾核尾loop处理afterAxis大小 */
    tailUpdateTailNum_ = tailCoreAfterAxisCount_ - (tailUpdateLoopSize_ - 1) * afterAxisFactor_;
    isSplitAfterAxis_ = 1;
}

void ScatterNonAliasingAddSimtTiling::DoOpTilingSplitIndicesSingleCol()
{
    int64_t indicesDtypeCastSize = indiceCastMode_ ? indiceCastDtypeSize_ : 0;
    int64_t indicesRealTypeSize = indiceCastMode_ ? indiceCastDtypeSize_ : indicesTypeSize_;
    ge::DataType sortTmpType = indiceCastMode_ ? indiceCastDtype_ : indiceDtype_;

    int64_t alignNum = ALIGN_SIZE / varTypeSize_;
    int64_t halfUbSize = static_cast<int64_t>((ubSize_ - RESERVE_SIZE) / DB_BUFFER);
    halfUbSize = halfUbSize - MIN_HANDLE_SIZE * FP32_BYTES;
    eachCoreIndexCount_ = Ops::Base::CeilDiv(indicesAxis_, totalCoreNum_);
    usedCoreNumBefore_ = Ops::Base::CeilDiv(indicesAxis_, eachCoreIndexCount_);
    tailCoreIndexCount_ = indicesAxis_ - eachCoreIndexCount_ * (usedCoreNumBefore_ - 1);
    int64_t oneIndexSize = static_cast<int64_t>(rankSize_) * indicesTypeSize_;

    auto ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t indicesAlignSize = Ops::Base::CeilAlign(oneIndexSize, ubBlock) +
                               Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                               Ops::Base::CeilAlign(indicesDtypeCastSize, ubBlock) +
                               Ops::Base::CeilAlign(indicesRealTypeSize + TWO * ALIGN_SIZE, ubBlock) +
                               Ops::Base::CeilAlign(INT32_BYTES, ubBlock) +
                               Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                               Ops::Base::CeilAlign(indicesTypeSize_, ubBlock);

    int64_t updateAlignSize = Ops::Base::CeilAlign(varTypeSize_ * afterAxis_, ubBlock) +
                              Ops::Base::CeilAlign(FP32_BYTES * afterAxis_, ubBlock) +
                              GetSortTmpSize(sortTmpType, SPLIT_THRESHOLD, false);
    // 每次最少搬入indices数
    int64_t minIndicesFactorSize = indicesAlignSize * SPLIT_THRESHOLD;

    if (minIndicesFactorSize + updateAlignSize > halfUbSize) {
        indicesFactor_ = SPLIT_THRESHOLD;
        int64_t sortTmpSize = GetSortTmpSize(sortTmpType, SPLIT_THRESHOLD, false);
        afterAxisFactor_ = (halfUbSize - indicesFactor_ * indicesAlignSize - sortTmpSize) / (varTypeSize_ + FP32_BYTES);
        afterAxisFactor_ = Ops::Base::FloorAlign(afterAxisFactor_, alignNum);
    } else {
        afterAxisFactor_ = Ops::Base::CeilAlign(afterAxis_, alignNum);
        indicesFactor_ = (halfUbSize - updateAlignSize) / indicesAlignSize;
        int64_t restSize = static_cast<int64_t>(-1);
        while (restSize <= 0) {
            int64_t occupy = Ops::Base::CeilAlign(indicesFactor_ * rankSize_ * indicesTypeSize_, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesDtypeCastSize, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * (indicesRealTypeSize + TWO * ALIGN_SIZE), ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * INT32_BYTES, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * (INT32_BYTES * TWO), ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                             Ops::Base::CeilAlign((varTypeSize_)*afterAxisFactor_, ubBlock) +
                             Ops::Base::CeilAlign((FP32_BYTES)*afterAxisFactor_, ubBlock) +
                             GetSortTmpSize(sortTmpType, indicesFactor_, false);
            restSize = halfUbSize - occupy;
            if (restSize >= 0) {
                if (indicesFactor_ > indicesAxis_) {
                    indicesFactor_ = indicesAxis_;
                }
                break;
            }
            --indicesFactor_;
        }
    }
    updateLoopSize_ = Ops::Base::CeilDiv(afterAxis_, afterAxisFactor_);
    updateTailNum_ = afterAxis_ - (updateLoopSize_ - 1) * afterAxisFactor_;
    singleCol_ = 1;
}

void ScatterNonAliasingAddSimtTiling::DoOpTilingSimdSplitIndices()
{
    int64_t indicesDtypeCastSize = indiceCastMode_ ? indiceCastDtypeSize_ : 0;
    int64_t indicesRealTypeSize = indiceCastMode_ ? indiceCastDtypeSize_ : indicesTypeSize_;
    ge::DataType sortTmpType = indiceCastMode_ ? indiceCastDtype_ : indiceDtype_;

    int64_t alignNum = ALIGN_SIZE / varTypeSize_;
    int64_t halfUbSize = static_cast<int64_t>((ubSize_ - RESERVE_SIZE) / DB_BUFFER);
    halfUbSize = halfUbSize - MIN_HANDLE_SIZE * FP32_BYTES; // maxScore

    /* split indices分核 */
    eachCoreIndexCount_ = Ops::Base::CeilDiv(indicesAxis_, totalCoreNum_);
    usedCoreNumBefore_ = Ops::Base::CeilDiv(indicesAxis_, eachCoreIndexCount_);
    tailCoreIndexCount_ = indicesAxis_ - eachCoreIndexCount_ * (usedCoreNumBefore_ - 1);
    int64_t oneIndexSize = static_cast<int64_t>(rankSize_) * indicesTypeSize_;

    /* 同地址优化:搬入多少行indices,就搬入相同行数的updates, strideBuf放在RESERVE_SIZE中:
     * indicesFactor_: indiecesQue + outOfsetBuf + (sortIndicesQue + 2 * shiftOfset) + originIdxQue +
     *                 (uniqueIdCntQue_ + 1) + updateSumIdxQue_,
     * indicesFactor_ * eachCoreAfterAxisCount_: updatesQue_ + updateSumQue_
     */
    auto ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t indicesAlignSize = Ops::Base::CeilAlign(oneIndexSize, ubBlock) +
                               Ops::Base::CeilAlign(indicesTypeSize_, ubBlock) +
                               Ops::Base::CeilAlign(indicesDtypeCastSize, ubBlock) +
                               Ops::Base::CeilAlign(indicesRealTypeSize + TWO * ALIGN_SIZE, ubBlock) +
                               Ops::Base::CeilAlign(INT32_BYTES, ubBlock) +
                               Ops::Base::CeilAlign(INT32_BYTES * TWO, ubBlock) +
                               Ops::Base::CeilAlign(indicesTypeSize_, ubBlock);

    int64_t updateAlignSize = Ops::Base::CeilAlign(varTypeSize_ * afterAxis_, ubBlock) +
                              Ops::Base::CeilAlign(FP32_BYTES * afterAxis_, ubBlock) +
                              GetSortTmpSize(sortTmpType, 1, false);
    if (indicesAlignSize + updateAlignSize > halfUbSize) {
        int64_t indicesSize = std::min(INDICES_MIN_SCATTER_NAA_BLOCK_SIZE, indicesAxis_ * indicesAlignSize);
        /* indicesBuf_ + outOfstBuf_ */
        indicesFactor_ = Ops::Base::CeilAlign(indicesSize, ALIGN_SIZE) / indicesAlignSize;
        afterAxisFactor_ = (halfUbSize - indicesFactor_ * indicesAlignSize) / indicesFactor_;
        afterAxisFactor_ = Ops::Base::FloorAlign(afterAxisFactor_, alignNum);
    } else {
        afterAxisFactor_ = Ops::Base::CeilAlign(afterAxis_, alignNum);
        indicesFactor_ = halfUbSize / (updateAlignSize + indicesAlignSize);
        int64_t restSize = static_cast<int64_t>(-1);
        while (restSize <= 0) {
            int64_t occupy = Ops::Base::CeilAlign(indicesFactor_ * rankSize_ * indicesTypeSize_, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesDtypeCastSize, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * (indicesRealTypeSize + TWO * ALIGN_SIZE), ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * INT32_BYTES, ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * (INT32_BYTES * TWO), ubBlock) +
                             Ops::Base::CeilAlign(indicesFactor_ * indicesTypeSize_, ubBlock) +
                             indicesFactor_ * Ops::Base::CeilAlign((varTypeSize_)*afterAxisFactor_, ubBlock) +
                             indicesFactor_ * Ops::Base::CeilAlign((FP32_BYTES)*afterAxisFactor_, ubBlock) +
                             GetSortTmpSize(sortTmpType, indicesFactor_, false);
            restSize = halfUbSize - occupy;
            if (restSize >= 0) {
                if (indicesFactor_ > indicesAxis_) {
                    indicesFactor_ = indicesAxis_;
                }
                break;
            }
            --indicesFactor_;
        }
    }
    /* 每个核分的update相同 */
    updateLoopSize_ = Ops::Base::CeilDiv(afterAxis_, afterAxisFactor_);
    updateTailNum_ = afterAxis_ - (updateLoopSize_ - 1) * afterAxisFactor_;
}

void ScatterNonAliasingAddSimtTiling::DoOpTilingForSimdNonDetermin()
{
    GetCastType();
    // 列大于4k单行搬入搬出
    if (afterAxis_ * varTypeSize_ > SIMD_NONDETERMINSTIC_MIN_HANDLE_SIZE &&
        (indicesAxis_ > (totalCoreNum_ * SPLIT_THRESHOLD))) {
        DoOpTilingSplitIndicesSingleCol();
        return;
    }
    /* 优先分after */
    int64_t splitThresh = totalCoreNum_ * MIN_HANDLE_SIZE / varTypeSize_;
    if ((afterAxis_ > splitThresh) || (indicesAxis_ < (totalCoreNum_ / TWO))) {
        DoOpTilingSplitAfter();
        return;
    }
    DoOpTilingSimdSplitIndices();
    return;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::DoOpTiling()
{
    if (isSimdNonDeterminstic_ == 1) {
        DoOpTilingForSimdNonDetermin();
    } else {
        if (isSort_ == 1) {
            GetCastType();
            DoOpTilingSimdSplitIndices();
        } else {
            BlockTiling();
            ge::graphStatus res = UbTiling();
            if (res == ge::GRAPH_FAILED) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    SetStride();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t ScatterNonAliasingAddSimtTiling::GetTilingKey() const
{
    uint64_t tilingKey = updateDtype_;

    if (indiceShapeSize < UINT32_MAX && updateShapeSize < UINT32_MAX && outputShapeSize < UINT32_MAX) {
        tilingKey += INPUT_ADDRESS_IN_INT32;
    } else {
        tilingKey += INPUT_ADDRESS_IN_INT64;
    }
    OP_LOGD(opName, "tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterNonAliasingAddSimtTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = workspaceSize;
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(blockNum);
    context_->SetScheduleMode(1);
    if (indiceShapeSize == 0 || updateShapeSize == 0) {
        // 输入为空tensor时，设置blockNum为1，在kernel中直接返回
        context_->SetBlockDim(1);
    }
    if (isSimdNonDeterminstic_ == 1 || isSort_ == 1) {
        context_->SetBlockDim(usedCoreNumBefore_);
    }
    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetData() == nullptr || rawTilingData->GetCapacity() < sizeof(tilingData),
                OP_LOGE(context_, "tiling data capacity is not enough"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData, sizeof(tilingData)) != EOK,
        OP_LOGE(context_, "memcpy tiling data failed"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}

void ScatterNonAliasingAddSimtTiling::SetStride()
{
    auto outPutShape = context_->GetOutputShape(OUTPUT_IDX_SHAPE)->GetStorageShape();
    strideList[rankSize_ - ONE] = static_cast<uint64_t>(1);
    for (int16_t dim = static_cast<int16_t>(rankSize_ - TWO); dim >= 0; --dim) {
        strideList[dim] = strideList[dim + 1] * outPutShape.GetDim(dim + 1);
    }
}

void ScatterNonAliasingAddSimtTiling::SetTilingData()
{
    tilingData.blockNum = blockNum;
    tilingData.blockTilingSize = blockTilingSize;
    tilingData.tailBlockTilingSize = tailBlockTilingSize;
    tilingData.ubTilingSize = ubTilingSize;
    tilingData.sliceSize = sliceSize;
    tilingData.rankSize = rankSize_;
    std::memcpy(tilingData.strideList, strideList, sizeof(tilingData.strideList));
    std::memcpy(tilingData.outPutShape, outPutShape, sizeof(tilingData.outPutShape));

    tilingData.varInAxis = varInAxis_;
    tilingData.indexRankSize = rankSize_;
    tilingData.afterAxis = afterAxis_;
    tilingData.usedCoreNumBefore = usedCoreNumBefore_;
    tilingData.eachCoreAfterAxisCount = eachCoreAfterAxisCount_;
    tilingData.tailCoreAfterAxisCount = tailCoreAfterAxisCount_;

    tilingData.updateLoopSize = updateLoopSize_;
    tilingData.updateTailNum = updateTailNum_;
    tilingData.indicesLoopSize = indicesLoopSize_;
    tilingData.indiceTailNum = indiceTailNum_;
    tilingData.tailUpdateLoopSize = tailUpdateLoopSize_;
    tilingData.tailUpdateAxisNum = tailUpdateTailNum_;
    tilingData.isSplitAfterAxis = isSplitAfterAxis_;
    tilingData.eachCoreIndexCount = eachCoreIndexCount_;
    tilingData.tailCoreIndexCount = tailCoreIndexCount_;
    tilingData.indicesFactor = indicesFactor_;
    tilingData.afterAxisFactor = afterAxisFactor_;
    tilingData.isSimdNonDeterminstic = isSimdNonDeterminstic_;
    tilingData.isSort = isSort_;
    tilingData.indiceCastMode = indiceCastMode_;
    tilingData.singleCol = singleCol_;
    tilingData.smallSliceMode = 0;
    tilingData.totalVarElements = outputShapeSize;
}

std::string ScatterNonAliasingAddSimtTiling::TilingDataToString()
{
    // 基础分块参数
    std::string result = "blockNum: " + std::to_string(tilingData.blockNum);
    result += " blockTilingSize: " + std::to_string(tilingData.blockTilingSize);
    result += " tailBlockTilingSize: " + std::to_string(tilingData.tailBlockTilingSize);
    result += " ubTilingSize: " + std::to_string(tilingData.ubTilingSize);
    result += " sliceSize: " + std::to_string(tilingData.sliceSize);
    result += " rankSize: " + std::to_string(tilingData.rankSize);

    // 轴相关参数
    result += " varInAxis: " + std::to_string(tilingData.varInAxis);
    result += " indexRankSize: " + std::to_string(tilingData.indexRankSize);
    result += " afterAxis: " + std::to_string(tilingData.afterAxis);
    result += " usedCoreNumBefore: " + std::to_string(tilingData.usedCoreNumBefore);
    result += " eachCoreAfterAxisCount: " + std::to_string(tilingData.eachCoreAfterAxisCount);
    result += " tailCoreAfterAxisCount: " + std::to_string(tilingData.tailCoreAfterAxisCount);

    // 循环与索引相关参数
    result += " updateLoopSize: " + std::to_string(tilingData.updateLoopSize);
    result += " updateTailNum: " + std::to_string(tilingData.updateTailNum);
    result += " indicesLoopSize: " + std::to_string(tilingData.indicesLoopSize);
    result += " indiceTailNum: " + std::to_string(tilingData.indiceTailNum);
    result += " tailUpdateLoopSize: " + std::to_string(tilingData.tailUpdateLoopSize);
    result += " tailUpdateAxisNum: " + std::to_string(tilingData.tailUpdateAxisNum);
    result += " isSplitAfterAxis: " + std::to_string(tilingData.isSplitAfterAxis);
    result += " eachCoreIndexCount: " + std::to_string(tilingData.eachCoreIndexCount);
    result += " tailCoreIndexCount: " + std::to_string(tilingData.tailCoreIndexCount);
    result += " indicesFactor: " + std::to_string(tilingData.indicesFactor);
    result += " afterAxisFactor: " + std::to_string(tilingData.afterAxisFactor);
    result += " isSimdNonDeterminstic: " + std::to_string(tilingData.isSimdNonDeterminstic);
    result += " isSort: " + std::to_string(tilingData.isSort);
    result += " indiceCastMode: " + std::to_string(tilingData.indiceCastMode);
    result += " singleCol: " + std::to_string(tilingData.singleCol);
    result += " smallSliceMode: " + std::to_string(tilingData.smallSliceMode);
    return result;
}

void ScatterNonAliasingAddSimtTiling::DumpTilingInfo()
{
    OP_LOGD(context_->GetNodeName(), "Tiling info is: %s", TilingDataToString().c_str());
}

} // namespace optiling
