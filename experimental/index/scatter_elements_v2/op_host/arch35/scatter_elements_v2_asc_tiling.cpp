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
 * \file scatter_elements_tiling.cc
 * \brief
 */

#include "op_common/op_host/util/op_const_def.h"
#include "scatter_elements_v2_asc_tiling.h"
#include <vector>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "error_util.h"
#include "scatter_elements_v2_base_tiling.h"

using namespace AscendC;
namespace optiling {
constexpr int32_t FALLBACK_TILING_PRIORITY = 100;

constexpr int64_t DB_BUFFER = 1;
constexpr int64_t ACTIVE_NODES_NUM = 2;
constexpr int64_t GM_ALIGN = 512;
constexpr int64_t NON_DETERM_UB_MAX_SIZE = 65536; // 64K
constexpr int64_t MAX_THREAD_NUM = 512;
constexpr int64_t MAX_INT16_NUM = 32767;           // int16 key 上限(keySize 分档阈值)
constexpr int64_t NON_DETERM_DCACHE_SIZE = 131072; // 128K
constexpr uint64_t SCALAR_UPDATE_KEY = 4000001;
constexpr uint64_t SCALAR_STORE_KEY = 4000002;
constexpr uint64_t SCALAR_ZERO_KEY = 4000003;
constexpr uint64_t SCALAR_ONE_KEY = 4000004;
constexpr uint64_t SCALAR_FILL_KEY = 4000005;
constexpr uint64_t SCALAR_ROWS_KEY = 4000006;
constexpr uint64_t SCALAR_COLUMNS_KEY = 4000007;
constexpr uint32_t FP32_ONE = 0x3f800000U;
constexpr uint32_t BF16_ONE = 0x3f80U;
constexpr int64_t SCALAR_FILL_TILE = 8192;
constexpr int64_t SCALAR_SCATTER_THREADS = 128;
constexpr int64_t DETERM_DB_BUFFER = 2;
constexpr int64_t BASE_A_MIN_BYTES = 32;
constexpr int64_t ADAPTIVE_REDUCE_MIN_S = 32;
constexpr int64_t ADAPTIVE_REDUCE_SMALL_A_FACTOR = 2;
constexpr uint64_t ADAPTIVE_REDUCE_REPEAT_RATIO = 4;
constexpr int64_t INT64_LOCAL_ADD_REPEAT_RATIO = 200;
constexpr int64_t MIN_DATA_ELEMENTS_PER_CORE = 1024;
constexpr int64_t MIN_SORT_ELEMENTS_PER_CORE = 1024;
constexpr int64_t MIN_INDEX_BYTES_PER_CORE = 1024;
constexpr int64_t SMALL_SHAPE_SIMT_LANES = 64;
constexpr int64_t SMALL_SHAPE_MAX_UPDATES = 8192;
constexpr int16_t SMALL_SHAPE_MAX_RANK = 8;
constexpr int64_t SMALL_SHAPE_LOW_RANK_MAX_THREADS = 1024;
constexpr uint32_t MAX_SORT_SPACE = 10240;
constexpr int64_t PHASE_THREAD_NUM = 1024; // Phase1/Phase3 每核 stride-loop 粒度（按索引总数切核）
constexpr int64_t SORT_ADMIT_MID_OUTER_RATIO = 50;
constexpr int64_t SORT_ADMIT_HALF_CORE_RATIO = 2;
constexpr int64_t STATIC_UB_ESTIMATE = 512; // WithSorted SIMT strides/参数缓冲（SortLib tiling 预算扣除）

// tilingKey 前缀（与 apt.cpp 的 TILING_KEY_IS 宏对表）
constexpr uint64_t SCAC_ELE_DETERM_KEY_BASE = 1000000; // 确定性模板前缀基值（1xxxxxx）
constexpr uint64_t SCAC_ELE_SORT_KEY_PREFIX = 1000000; // 排序模板前缀提升步长（1xxxxxx → 2xxxxxx）

static const std::set<ge::DataType> SCAT_ELE_ADD_DETERM_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
// 排序模板（WithSorted / tilingKey 前缀 2xxxxxx）add 的 dtype 白名单：在 FP16/FP32/BF16 基础上
// 放宽到 int8/int16/int32
static const std::set<ge::DataType> SCAT_ELE_SORT_DETERM_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                                  ge::DT_INT8,  ge::DT_INT16,   ge::DT_INT32};

template <typename T>
static std::string ToString(const T* value, size_t size)
{
    std::string r = "[";
    for (size_t i = 0; i < size; i++) {
        r = r + std::to_string(value[i]) + ", ";
    }
    r = r + "]";
    return r;
}

// WithSorted workspace 分段 128B 对齐
static int64_t WithSortedAlignUp128(int64_t value)
{
    constexpr int64_t align = 128;
    return (value + align - 1) / align * align;
}

bool ScatterElementsV2AscTiling::IsCapable() { return true; }

ge::graphStatus ScatterElementsV2AscTiling::GetShapeAttrsInfo()
{
    ge::graphStatus ret = ScatterElementsV2Arch35BaseTiling::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Repeated indices write identical bits even when determinism is requested.
    if (scalarBits_ != ScatterElementsV2AttrDefaults::SCALAR_BITS) {
        scalarKey_ = SCALAR_UPDATE_KEY;
        return ge::GRAPH_SUCCESS;
    }

    bool isDetermDtype = (reduction_ == REDUCTION_NONE) ||
                         (reduction_ == REDUCTION_ADD &&
                          SCAT_ELE_ADD_DETERM_DTYPE.find(dtype_) != SCAT_ELE_ADD_DETERM_DTYPE.end());
    if (!isScalarUpdates_ && isDeterministicRequested_ && isDetermDtype) {
        isDeterministic_ = 1;
    }

    if (!isScalarUpdates_ && reduction_ == REDUCTION_ADD && dtype_ == ge::DT_INT64 && origRank_ == 1 && dataAxis_ > 0 &&
        allAxis_ > 0 && (allAxis_ - 1) / dataAxis_ >= INT64_LOCAL_ADD_REPEAT_RATIO) {
        isDeterministic_ = 1;
    }

    // 全局排序模板 dtype/reduction 资格：none 支持所有合法 dtype，add 支持
    // FP16/FP32/BF16 + int8/int16/int32。实际选择仍由 DoOpTiling 中的生产准入决定。
    bool isSortDetermDtype = (reduction_ == REDUCTION_NONE) ||
                             (reduction_ == REDUCTION_ADD &&
                              SCAT_ELE_SORT_DETERM_DTYPE.find(dtype_) != SCAT_ELE_SORT_DETERM_DTYPE.end());
    if (!isScalarUpdates_ && isDeterministicRequested_ && isSortDetermDtype) {
        isSortDeterministic_ = 1;
    }

    // === 排序模板预计算（linear_index/srcPos 统一按 max(data, updates) 元素数定 key 宽）===
    indicesTotalNum_ = allAxis_;
    int64_t maxElem = dataAxis_ > updatesAxis_ ? dataAxis_ : updatesAxis_;
    keySize_ = (maxElem <= MAX_INT16_NUM) ? 2 : (maxElem <= MAX_INT32_NUM) ? 4 : 8;
    keyDtype_ = (keySize_ == 2) ? ge::DT_INT16 : (keySize_ == 4) ? ge::DT_INT32 : ge::DT_INT64;
    countMode_ = SortLib::IsInt32Safe(indicesTotalNum_) ? 0 : 1;
    // perm（排序索引）位宽跟随计数模式：countMode_=0 即元素数 <= 2^30，int32 可安全表示 [0, N)；
    // 否则用 int64 perm，避免索引截断。
    permSize_ = (countMode_ == 0) ? 4 : 8;
    return ge::GRAPH_SUCCESS;
}

void ScatterElementsV2AscTiling::CombineIndicesAxis()
{
    for (int16_t i = 0; i < dim_; ++i) {
        preAxis_ *= indicesCurSize_[i];
    }

    midAxis_ = indicesCurSize_[dim_];

    for (int16_t j = dim_ + 1; j < rank_; ++j) {
        afterAxis_ *= indicesCurSize_[j];
    }
    return;
}

void ScatterElementsV2AscTiling::GetCastTypeSize()
{
    if (reduction_ == REDUCTION_ADD && (dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8)) {
        castTypeSize_ = ge::GetSizeByDataType(ge::DT_INT32);
    } else if (reduction_ == REDUCTION_ADD && (dtype_ == ge::DT_BOOL)) {
        castTypeSize_ = ge::GetSizeByDataType(ge::DT_FLOAT16);
    }
}

uint32_t ScatterElementsV2AscTiling::GetMaxSortTmpBuf(int64_t sortDim)
{
    std::vector<int64_t> shapeVec = {sortDim};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = false;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    GetSortMaxMinTmpSize(srcShape, indicesDtype_, ge::DT_UINT32, false, config, maxValue, minValue);
    return maxValue;
}

int64_t ScatterElementsV2AscTiling::GetSortTileBufferSize(int64_t sortDim, uint32_t* sortSharedBufSize)
{
    if (sortDim <= 0) {
        return -1;
    }
    uint32_t sortTmpSize = GetMaxSortTmpBuf(sortDim);
    if (sortSharedBufSize != nullptr) {
        *sortSharedBufSize = sortTmpSize;
    }
    return Ops::Base::CeilAlign(sortDim * indicesTypeSize_, ubBlockSize_) * DETERM_DB_BUFFER + // indicesQue
           Ops::Base::CeilAlign(sortDim * indicesTypeSize_, ubBlockSize_) +                    // sortedKeyBuf
           Ops::Base::CeilAlign(sortDim * static_cast<int64_t>(sizeof(uint32_t)), ubBlockSize_) +
           Ops::Base::CeilAlign(static_cast<int64_t>(sortTmpSize), ubBlockSize_); // sharedTmpBuf
}

bool ScatterElementsV2AscTiling::CanFitSortDim(int64_t sortDim, uint32_t* sortSharedBufSize)
{
    int64_t requiredSize = GetSortTileBufferSize(sortDim, sortSharedBufSize);
    return requiredSize > 0 && requiredSize <= ubSize_;
}

bool ScatterElementsV2AscTiling::CanUseAdaptiveReduce(int64_t localADim, int64_t minBaseA)
{
    if (!isDeterministic_ || isSortDeterm_ || reduction_ != REDUCTION_ADD ||
        (dtype_ != ge::DT_FLOAT && dtype_ != ge::DT_FLOAT16 && dtype_ != ge::DT_BF16) ||
        baseS_ < ADAPTIVE_REDUCE_MIN_S || localADim <= 0) {
        return false;
    }
    const uint64_t axisAndAfter = dim_ == 0 ? static_cast<uint64_t>(dataAxis_) : dataStride_[dim_ - 1];
    const uint64_t axisStride = dim_ == rank_ - 1 ? 1 : dataStride_[dim_];
    if (axisStride == 0 || axisAndAfter / axisStride == 0) {
        return false;
    }
    const uint64_t selfAxisSize = axisAndAfter / axisStride;
    if (baseA_ > ADAPTIVE_REDUCE_SMALL_A_FACTOR * minBaseA &&
        static_cast<uint64_t>(midAxis_) / selfAxisSize < ADAPTIVE_REDUCE_REPEAT_RATIO) {
        return false;
    }
    // Fitting the complete per-core input in UB does not bound the length of
    // a duplicate-index chain. Let the runtime sampler choose the group size
    // for eligible small-A inputs as well; short S blocks retain their fallback.
    return true;
}

/**
 * @brief Find the largest candidate in [baseSizeStart, baseSizeEnd] for which
 *        candidate * fixedFactor and its radix-sort temporary buffers fit in UB.
 */
int64_t ScatterElementsV2AscTiling::FindMaxBaseSize(int64_t baseSizeStart, int64_t baseSizeEnd, int64_t fixedFactor)
{
    if (baseSizeStart <= 0 || baseSizeEnd < baseSizeStart || fixedFactor <= 0) {
        return 0;
    }
    int64_t bestBaseSize = 0;
    while (baseSizeStart <= baseSizeEnd) {
        int64_t baseSizeMid = baseSizeStart + (baseSizeEnd - baseSizeStart) / 2;
        int64_t sortDim = baseSizeMid * fixedFactor;
        if (CanFitSortDim(sortDim)) {
            bestBaseSize = baseSizeMid;
            baseSizeStart = baseSizeMid + 1;
        } else {
            baseSizeEnd = baseSizeMid - 1;
        }
    }
    return bestBaseSize;
}

// int8/uint8/bool 支持多维，其他整数类型保持原来的一维准入条件。
bool ScatterElementsV2AscTiling::IsSortAdmittedInt() const
{
    if (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL) {
        return rank_ <= 8;
    }
    return rank_ == 1;
}

// 浮点类型仅在原局部确定性模板明显吃不满核时进入全局排序。
bool ScatterElementsV2AscTiling::IsSortAdmittedFloat(int64_t aAxisCoreNum) const
{
    return aAxisCoreNum * SORT_ADMIT_HALF_CORE_RATIO < totalCoreNum_;
}

bool ScatterElementsV2AscTiling::IsSortTemplateAdmitted(int64_t aAxisCoreNum) const
{
    if (!isSortDeterministic_) {
        return false;
    }
    int64_t outerAxisNum = preAxis_ * afterAxis_;
    if (midAxis_ / SORT_ADMIT_MID_OUTER_RATIO < outerAxisNum) {
        return false;
    }
    bool isIntDtype = dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL ||
                      dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT32 || dtype_ == ge::DT_INT64;
    bool isFloatDtype = dtype_ == ge::DT_FLOAT || dtype_ == ge::DT_FLOAT16 || dtype_ == ge::DT_BF16 ||
                        dtype_ == ge::DT_DOUBLE;
    if (isIntDtype) {
        if (!IsSortAdmittedInt()) {
            return false;
        }
    } else if (isFloatDtype) {
        if (!IsSortAdmittedFloat(aAxisCoreNum)) {
            return false;
        }
    } else {
        return false;
    }

    int64_t normBlockData = std::max(Ops::Base::CeilDiv(indicesTotalNum_, totalCoreNum_), MIN_SORT_ELEMENTS_PER_CORE);
    int64_t idxNumCoreNum = Ops::Base::CeilDiv(indicesTotalNum_, normBlockData);
    return idxNumCoreNum > aAxisCoreNum;
}

void ScatterElementsV2AscTiling::ComputeSmallShapeLaunch()
{
    const int64_t warpCount = Ops::Base::CeilDiv(allAxis_, SMALL_SHAPE_SIMT_LANES);
    int64_t coreNum = 1;
    // Balance cores and 64-lane groups per core instead of fixing updates per
    // core. Spreading every group across cores amplifies duplicate-index writes.
    while (coreNum * coreNum < warpCount) {
        ++coreNum;
    }
    // With one index row and axis 0, distinct columns cannot write the same
    // element. More cores help random row accesses without duplicate writers.
    if (rank_ == 2 && dim_ == 0 && allAxis_ == static_cast<int64_t>(indicesStride_[0])) {
        coreNum = warpCount;
    }
    coreNum = std::min(coreNum, totalCoreNum_);
    const int64_t maxThreads = rank_ <= 2 ? SMALL_SHAPE_LOW_RANK_MAX_THREADS : MAX_THREAD_NUM;
    smallShapeThreadNum_ = std::min(
        maxThreads, Ops::Base::CeilAlign(Ops::Base::CeilDiv(allAxis_, coreNum), SMALL_SHAPE_SIMT_LANES));
    // Thread alignment can leave whole cores idle, especially at the hardware
    // core limit. Keep only cores that receive at least one update.
    usedCoreNum_ = std::min(coreNum, Ops::Base::CeilDiv(allAxis_, smallShapeThreadNum_));
}

void ScatterElementsV2AscTiling::TileScalarUpdate()
{
    const auto& dataShape = context_->GetInputShape(DATA_IDX)->GetStorageShape();
    const auto& indicesShape = context_->GetInputShape(INDICES_IDX)->GetStorageShape();
    const int64_t width = dataShape.GetDim(dim_);
    const int64_t k = indicesShape.GetDim(dim_);
    int64_t inner = 1;
    for (int16_t i = dim_ + 1; i < rank_; ++i) {
        inner *= dataShape.GetDim(i);
    }
    scalarTiling_.set_value(scalarBits_);
    scalarTiling_.set_elements(dataAxis_);
    scalarTiling_.set_tileSpan(0);
    scalarTiling_.set_reciprocal(0);
    scalarTiling_.set_count(allAxis_);
    scalarTiling_.set_width(width);
    scalarTiling_.set_k(k);
    scalarTiling_.set_inner(inner);

    if (width == 1) {
        // Every valid index is zero, even when k > 1. Fill the destination once.
        usedCoreNum_ = std::min(totalCoreNum_, Ops::Base::CeilDiv(dataAxis_, SCALAR_FILL_TILE));
        scalarKey_ = SCALAR_FILL_KEY;
        if (dataAxis_ == 1) {
            // The two mask constants need no tiling or scalar loads on the device.
            const auto bits = scalarTiling_.get_value();
            const auto one = dtype_ == ge::DT_FLOAT ? FP32_ONE : BF16_ONE;
            scalarKey_ = bits == 0 ? SCALAR_ZERO_KEY : (bits == one ? SCALAR_ONE_KEY : SCALAR_STORE_KEY);
        }
        return;
    }

    // One UB tile per core. Reserve SIMT for sparse wide rows and larger grids.
    // Keep maxRowIndices and maxColumnIndices aligned with ScatterTileFast in scatter_elements_v2_fast.h.
    constexpr int64_t maxK = 64;
    constexpr int64_t maxRowIndices = 512;
    constexpr int64_t maxColumnIndices = 2048;
    constexpr int64_t maxElements = 4096;
    if (inner == 1 && k <= maxK && width <= maxElements) {
        const int64_t tile = dataAxis_ <= maxElements ? maxElements : 2048;
        const int64_t rows = std::min(maxRowIndices / k, std::max<int64_t>(tile / width, 1));
        const int64_t blocks = Ops::Base::CeilDiv(dataAxis_ / width, rows);
        if (blocks <= totalCoreNum_) {
            scalarKey_ = SCALAR_ROWS_KEY;
            usedCoreNum_ = blocks;
            scalarTiling_.set_tileSpan(rows);
            scalarTiling_.set_reciprocal(Ops::Base::CeilDiv(int64_t{65536}, k));
            return;
        }
    }

    // For a first-axis update, copy aligned column stripes with 2D DMA.
    // Power-of-two stripe widths turn the column remainder into a bit mask.
    if (dataAxis_ == width * inner && inner > 1 && k <= maxK) {
        constexpr int64_t minCols = 16;
        const int64_t maxCols = dtype_ == ge::DT_BF16 ? 64 : 32;
        for (int64_t cols = maxCols; cols >= minCols; cols /= 2) {
            if (inner % cols == 0 && inner / cols <= totalCoreNum_ && width * cols <= maxElements &&
                k * cols <= maxColumnIndices) {
                scalarKey_ = SCALAR_COLUMNS_KEY;
                scalarTiling_.set_tileSpan(cols);
                usedCoreNum_ = inner / cols;
                return;
            }
        }
    }
    usedCoreNum_ = std::min(totalCoreNum_, Ops::Base::CeilDiv(allAxis_, SCALAR_SCATTER_THREADS));
}

ge::graphStatus ScatterElementsV2AscTiling::DoOpTiling()
{
    if (scalarKey_ != 0) {
        TileScalarUpdate();
        return ge::GRAPH_SUCCESS;
    }

    int64_t usedCoreNumAlignTotal = Ops::Base::CeilDiv(allAxis_, MAX_THREAD_NUM);
    usedCoreNumAlignTotal = std::min(usedCoreNumAlignTotal, totalCoreNum_);

    int64_t usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, static_cast<int64_t>(totalCoreNum_));
    usedCoreNumAlignData = std::max(usedCoreNumAlignData, MIN_DATA_ELEMENTS_PER_CORE);
    usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, usedCoreNumAlignData);

    usedCoreNum_ = usedCoreNumAlignTotal > usedCoreNumAlignData ? usedCoreNumAlignTotal : usedCoreNumAlignData;
    if (CanUseSmallShapeFast()) {
        ComputeSmallShapeLaunch();
    }

    const int64_t localDcacheSize = isDeterministic_ ? DETERM_DCACHE_SIZE : NON_DETERM_DCACHE_SIZE;
    const int64_t localReservedSize = localDcacheSize + SIMT_UB_RES_SIZE;
    if (platformUbSize_ <= localReservedSize) {
        OP_LOGE(context_, "Platform UB size %ld must exceed reserved bytes %ld", platformUbSize_, localReservedSize);
        return ge::GRAPH_FAILED;
    }
    // ubSize_ is the tile budget consumed by local queues/buffers. The 640-byte
    // SIMT reservation is added back only when SetLocalMemorySize is called.
    ubSize_ = platformUbSize_ - localReservedSize;
    if (!isDeterministic_) {
        ubSize_ = std::min(ubSize_, NON_DETERM_UB_MAX_SIZE);
    }
    GetCastTypeSize();
    int64_t ubLength = 0;
    if (reduction_ == REDUCTION_ADD &&
        (dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL)) {
        ubLength = ubSize_ / DB_BUFFER / ACTIVE_NODES_NUM / castTypeSize_;
    } else {
        ubLength = ubSize_ / DB_BUFFER / typeSize_;
    }
    int64_t oneBlockNum = Ops::Base::GetUbBlockSize(context_) / typeSize_;
    loopLength_ = Ops::Base::FloorAlign(ubLength, oneBlockNum);
    // 公共基础：原确定性模板与排序模板都要 pre/mid/afterAxis 与 indices 基础字段。
    if (isDeterministic_ || isSortDeterministic_) {
        CombineIndicesAxis();
        indicesTypeSize_ = ge::GetSizeByDataType(indicesDtype_);
        if (indicesTypeSize_ <= 0) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "indices",
                                                  std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                                  "the size of indices dtype is invalid");
            return ge::GRAPH_FAILED;
        }
    }

    // === 局部确定性模板：先在 baseA 至少占 32B 的约束下最大化 baseS。===
    int64_t localADim = 0;
    int64_t minBaseA = 0;
    int64_t maxSortDim = 0;
    if (isDeterministic_) {
        ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
        minBaseA = std::max(Ops::Base::CeilDiv(BASE_A_MIN_BYTES, indicesTypeSize_), static_cast<int64_t>(1));
        int64_t sortElementSize = indicesTypeSize_ * (DETERM_DB_BUFFER + 1) + sizeof(uint32_t);
        maxSortDim = ubSize_ / sortElementSize;
        int64_t maxBaseS = maxSortDim / minBaseA;
        baseS_ = FindMaxBaseSize(1, std::min(midAxis_, maxBaseS), minBaseA);
        if (baseS_ > 0 && dtype_ == ge::DT_INT64 && reduction_ == REDUCTION_ADD) {
            const int64_t sTileCount = Ops::Base::CeilDiv(midAxis_, baseS_);
            const int64_t sTilesPerCore = Ops::Base::CeilDiv(sTileCount, usedCoreNum_);
            indicesNormBlockData_ = sTilesPerCore > midAxis_ / baseS_ ? midAxis_ : sTilesPerCore * baseS_;
            indicesUsedCoreNum_ = Ops::Base::CeilDiv(midAxis_, indicesNormBlockData_);
            indicesTailBlockData_ = midAxis_ - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;
            usedCoreNum_ = indicesUsedCoreNum_;
            localADim = 1;
        } else if (baseS_ > 0) {
            int64_t aSplitDim = afterAxis_;
            if (preAxis_ > afterAxis_) {
                aSplitDim = preAxis_;
            }
            indicesNormBlockData_ = Ops::Base::CeilDiv(aSplitDim, usedCoreNum_);
            int64_t tmpSize = baseS_;
            int64_t otherADim = 1;
            bool isPatternASA = afterAxis_ != 1 && preAxis_ != 1;
            if (isPatternASA) {
                if (preAxis_ > afterAxis_) {
                    otherADim = afterAxis_;
                } else {
                    otherADim = preAxis_;
                }
                tmpSize *= otherADim;
            }
            // Enforce the minimum valid flattened A before splitting cores,
            // not only when allocating the UB tile. For ASA, one position on
            // the split axis contributes otherADim independent A positions.
            // A globally undersized input and the final core may remain tails.
            const int64_t minSplitA = Ops::Base::CeilDiv(minBaseA, otherADim);
            indicesNormBlockData_ = std::max(
                std::max(indicesNormBlockData_, minSplitA),
                static_cast<int64_t>(MIN_INDEX_BYTES_PER_CORE / indicesTypeSize_ / tmpSize));
            indicesUsedCoreNum_ = Ops::Base::CeilDiv(aSplitDim, indicesNormBlockData_);
            indicesTailBlockData_ = aSplitDim - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;
            localADim = indicesUsedCoreNum_ == 1 ? indicesTailBlockData_ : indicesNormBlockData_;
            if (isPatternASA) {
                if (preAxis_ > afterAxis_) {
                    localADim *= afterAxis_;
                } else {
                    localADim *= preAxis_;
                }
            }
        }
    }

    // 全局排序仅沿用生产准入条件；局部 baseS 是否覆盖完整 scatter 轴不改变模板路由。
    bool shouldUseGlobalSort = isSortDeterministic_ && IsSortTemplateAdmitted(indicesUsedCoreNum_);
    if (shouldUseGlobalSort) {
        isSortDeterm_ = true;
        const int64_t globalSortUbSize = platformUbSize_ - STATIC_UB_ESTIMATE;
        // SortLib 单核/多核自动切换：总元素数小且能塞下则 isSingleCore，否则多核 radix。
        sortR_ = SortLib::SortTilingCompute(indicesTotalNum_, totalCoreNum_, static_cast<uint64_t>(globalSortUbSize),
                                            static_cast<uint32_t>(keySize_), static_cast<uint32_t>(permSize_),
                                            countMode_ == 0, keyDtype_);
        if (sortR_.errCode != SortLib::SORT_TILING_OK) {
            // 库报错（UB 不足最小内核）时回落原确定性模板（1xxxxxx 前缀），
            // 避免无效核数/workspace 泄漏。
            isSortDeterm_ = false;
            sortR_ = SortLib::SortTilingResult{};
        } else {
            globalSortLocalMemorySize_ = globalSortUbSize - SortLib::DCACHE_SIZE;
        }
    }

    if (!isSortDeterm_ && isDeterministic_) {
        if (baseS_ <= 0) {
            if (midAxis_ == 0) {
                const auto& indicesShape = context_->GetInputShape(INDICES_IDX)->GetStorageShape();
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    Ops::Base::GetOpInfo(context_), "indices", Ops::Base::ToString(indicesShape),
                    "Deterministic tiling requires a positive size along scatter axis " + std::to_string(dim_));
            } else {
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    Ops::Base::GetOpInfo(context_), "indices", Ops::Base::ToString(indicesDtype_),
                    "The minimum deterministic sort tile for this dtype requires " +
                        std::to_string(GetSortTileBufferSize(minBaseA, nullptr)) + " bytes, but only " +
                        std::to_string(ubSize_) + " UB bytes are available");
            }
            return ge::GRAPH_FAILED;
        }
        int64_t maxBaseAByCapacity = maxSortDim / baseS_;
        int64_t maxBaseA = std::min(std::max(localADim, minBaseA), maxBaseAByCapacity);
        baseA_ = FindMaxBaseSize(minBaseA, maxBaseA, baseS_);
        if (baseA_ <= 0) {
            OP_LOGE(context_, "cannot satisfy the 32-byte minimum baseA in local memory: baseA_=%ld", baseA_);
            return ge::GRAPH_FAILED;
        }
        int64_t sortDim = baseS_ * baseA_;
        const int64_t requiredSize = GetSortTileBufferSize(sortDim, &sortSharedBufSize_);
        if (requiredSize <= 0 || requiredSize > ubSize_) {
            OP_LOGE(
                context_->GetNodeName(),
                "Sort tile with %ld elements requires %ld bytes. The size must be positive and fit in %ld UB bytes.",
                sortDim, requiredSize, ubSize_);
            return ge::GRAPH_FAILED;
        }
    }

    if (isSortDeterm_) {
        multiSortWsBytes_ = sortR_.workspaceBytes;
        sortUsedCoreNum_ = (sortR_.coreNumNeed > 0) ? static_cast<int64_t>(sortR_.coreNumNeed) : 1;

        // workspace 布局（各段 128B 对齐，与 kernel Init 严格对应）
        int64_t n = indicesTotalNum_;
        wsLinearIdxOff_ = WithSortedAlignUp128(multiSortWsBytes_);
        wsSortedOff_ = WithSortedAlignUp128(wsLinearIdxOff_ + n * keySize_);
        wsPermOff_ = WithSortedAlignUp128(wsSortedOff_ + n * keySize_);
        wsUserSize_ = wsPermOff_ + n * permSize_; // linearIdx + sorted + perm 基准
        if (shapeMode_ == 1) {
            wsSrcPosOff_ = WithSortedAlignUp128(wsUserSize_);
            wsUserSize_ = wsSrcPosOff_ + n * keySize_;
        } else {
            wsSrcPosOff_ = 0;
        }
    }

    enableAdaptiveReduce_ = CanUseAdaptiveReduce(localADim, minBaseA);
    tilingData_.set_enableAdaptiveReduce(enableAdaptiveReduce_);
    tilingData_.set_dim(dim_);
    tilingData_.set_rank(rank_);
    tilingData_.set_loopLength(loopLength_);
    tilingData_.set_allAxis(allAxis_);
    tilingData_.set_dataAxis(dataAxis_);
    tilingData_.set_updatesAxis(updatesAxis_);
    tilingData_.set_isScalarUpdates(isScalarUpdates_);
    tilingData_.set_indicesUpdatesSameShape(indicesUpdatesSameShape_);
    tilingData_.set_dataStride(dataStride_);
    tilingData_.set_indicesStride(indicesStride_);
    tilingData_.set_updatesStride(updatesStride_);
    tilingData_.set_preAxis(preAxis_);
    tilingData_.set_midAxis(midAxis_);
    tilingData_.set_afterAxis(afterAxis_);
    tilingData_.set_indicesNormBlockData(indicesNormBlockData_);
    tilingData_.set_indicesUsedCoreNum(indicesUsedCoreNum_);
    tilingData_.set_indicesTailBlockData(indicesTailBlockData_);
    tilingData_.set_baseS(baseS_);
    tilingData_.set_baseA(baseA_);
    tilingData_.set_isDeterministic(isDeterministic_);
    tilingData_.set_sortSharedBufSize(sortSharedBufSize_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

bool ScatterElementsV2AscTiling::CanUseSmallShapeFast() const
{
    return !isScalarUpdates_ && !isDeterministicRequested_ && reduction_ == REDUCTION_NONE && rank_ >= 1 &&
           rank_ <= SMALL_SHAPE_MAX_RANK && allAxis_ > 0 && allAxis_ <= SMALL_SHAPE_MAX_UPDATES && dataAxis_ > 0 &&
           dataAxis_ <= MAX_INT32_NUM && updatesAxis_ > 0 && updatesAxis_ <= MAX_INT32_NUM;
}

uint64_t ScatterElementsV2AscTiling::GetTilingKey() const
{
    if (scalarKey_ != 0) {
        return scalarKey_;
    }
    uint64_t tilingKey = SCAC_ELE_DETERM_KEY_BASE;
    uint64_t factorStart = 100;
    uint64_t factor = 10;

    // 后两位 dtype
    if (reduction_ == REDUCTION_NONE) {
        tilingKey += typeSize_;
    } else {
        tilingKey += static_cast<uint64_t>(dtype_);
    }
    // 百位 reduction
    tilingKey += factorStart * reduction_;
    // 千位 indices dtype
    uint64_t thousandDigit = indicesDtype_ == ge::DT_INT32 ? 0 : 1;
    tilingKey += factorStart * factor * thousandDigit;
    uint64_t wanDigit = 0;
    if (allAxis_ > MAX_INT32_NUM || dataAxis_ > MAX_INT32_NUM || updatesAxis_ > MAX_INT32_NUM) {
        wanDigit = 1;
    }

    tilingKey += factorStart * factor * factor * wanDigit;
    // 排序模板前缀提升：1xxxxxx → 2xxxxxx，触发 KernelScatterElementsWithSorted 模板路径。
    if (isSortDeterm_) {
        tilingKey += SCAC_ELE_SORT_KEY_PREFIX;
    }
    if (CanUseSmallShapeFast()) {
        tilingKey += 2000000;
    }
    return tilingKey;
}

ge::graphStatus ScatterElementsV2AscTiling::GetWorkspaceSize()
{
    workspaceSize_ = scalarKey_ != 0 ? 0 : ASCENDC_TOOLS_WORKSPACE;
    if (isSortDeterm_) {
        workspaceSize_ += wsUserSize_; // 排序模板 userWs（SortLib ws + linearIdx/sorted/perm[+srcPos]）
    } else if (castTypeSize_ != 0) {
        int64_t dataWsSize = Ops::Base::CeilAlign(dataAxis_ * castTypeSize_, GM_ALIGN);
        int64_t updatesWsSize = isScalarUpdates_ ? 0 : Ops::Base::CeilAlign(updatesAxis_ * castTypeSize_, GM_ALIGN);
        workspaceSize_ += dataWsSize + updatesWsSize;
    }
    if (reduction_ == REDUCTION_MUL) {
        // One lock per destination element makes repeated-index multiplication a
        // serialized read-modify-write instead of a lost update.
        workspaceSize_ += Ops::Base::CeilAlign(dataAxis_ * static_cast<int64_t>(sizeof(int32_t)), GM_ALIGN);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(context_, "Missing workspace size output"), return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    tilingKey_ = GetTilingKey();
    context_->SetTilingKey(tilingKey_);
    if (scalarKey_ != 0) {
        context_->SetBlockDim(usedCoreNum_);
        auto* raw = context_->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
        const auto dataSize = scalarTiling_.GetDataSize();
        OP_CHECK_IF(raw->GetCapacity() < dataSize,
                    OP_LOGE(context_, "Scalar tiling data requires %zu bytes, but the available capacity is %zu bytes.",
                            dataSize, raw->GetCapacity()),
                    return ge::GRAPH_FAILED);
        scalarTiling_.SaveToBuffer(raw->GetData(), raw->GetCapacity());
        raw->SetDataSize(dataSize);
        return ge::GRAPH_SUCCESS;
    }
    if (isSortDeterm_) {
        // 各阶段核数：Phase1/Phase3 按索引总数（每核至少 PHASE_THREAD_NUM），Sort 用 sortR.coreNumNeed
        int64_t phaseCores = Ops::Base::CeilDiv(indicesTotalNum_, PHASE_THREAD_NUM);
        phaseCores = std::min(phaseCores, totalCoreNum_);
        if (phaseCores < 1) {
            phaseCores = 1;
        }
        int64_t blockDim = std::max(phaseCores, sortUsedCoreNum_);
        if (blockDim < 1) {
            blockDim = 1;
        }
        context_->SetBlockDim(blockDim);
    } else {
        context_->SetBlockDim(usedCoreNum_);
    }
    context_->SetScheduleMode(1);
    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    const auto capacity = rawTilingData->GetCapacity();
    if (CanUseSmallShapeFast()) {
        ScatterElementsV2SmallShapeTilingData fastTiling;
        fastTiling.set_allAxis(static_cast<uint32_t>(allAxis_));
        fastTiling.set_rank(static_cast<uint32_t>(rank_));
        fastTiling.set_dim(static_cast<uint32_t>(dim_));
        fastTiling.set_threads(static_cast<uint32_t>(smallShapeThreadNum_));
        fastTiling.set_dataStride(static_cast<uint32_t>(dataStride_[0]));
        fastTiling.set_indicesStride(static_cast<uint32_t>(indicesStride_[0]));
        fastTiling.set_updatesStride(static_cast<uint32_t>(updatesStride_[0]));
        fastTiling.set_axisStride(dim_ == rank_ - 1 ? 1 : static_cast<uint32_t>(dataStride_[dim_]));
        const uint64_t axisAfter = dim_ == 0 ? static_cast<uint64_t>(dataAxis_) : dataStride_[dim_ - 1];
        const uint64_t axisStride = dim_ == rank_ - 1 ? 1 : dataStride_[dim_];
        fastTiling.set_axisSize(static_cast<uint32_t>(axisAfter / axisStride));
        uint32_t targetStrides[8] = {};
        uint32_t indicesStrides[7] = {};
        uint32_t updatesStrides[7] = {};
        for (int16_t d = 0; d < rank_; ++d) {
            const uint32_t stride = d == rank_ - 1 ? 1 : static_cast<uint32_t>(dataStride_[d]);
            targetStrides[d] = d == dim_ ? 0 : stride;
            if (d < rank_ - 1) {
                indicesStrides[d] = static_cast<uint32_t>(indicesStride_[d]);
                updatesStrides[d] = static_cast<uint32_t>(updatesStride_[d]);
            }
        }
        fastTiling.set_targetStrides(targetStrides);
        fastTiling.set_indicesStrides(indicesStrides);
        fastTiling.set_updatesStrides(updatesStrides);
        fastTiling.set_dataBytes(static_cast<uint64_t>(dataAxis_) * typeSize_);
        const auto dataSize = fastTiling.GetDataSize();
        OP_CHECK_IF(
            capacity < dataSize,
            OP_LOGE(context_, "Small-shape tiling data requires %zu bytes, but the available capacity is %zu bytes.",
                    dataSize, capacity),
            return ge::GRAPH_FAILED);
        fastTiling.SaveToBuffer(rawTilingData->GetData(), capacity);
        rawTilingData->SetDataSize(dataSize);
        const auto localMemoryBytes = static_cast<uint32_t>(ubSize_ + SIMT_UB_RES_SIZE);
        const auto status = context_->SetLocalMemorySize(localMemoryBytes);
        if (status != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "SetLocalMemorySize(%u bytes) failed with status %u.", localMemoryBytes, status);
        }
        return status;
    }
    int64_t localMemorySize = isSortDeterm_ ? globalSortLocalMemorySize_ : ubSize_ + SIMT_UB_RES_SIZE;
    auto res = context_->SetLocalMemorySize(localMemorySize);
    if (res != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_, "SetLocalMemorySize failed: requestedBytes=%ld, rc=%u", localMemorySize, res);
        return res;
    }
    // 仅排序模板启用时写入：sortTiling 只被 _WS 前缀内核读取，非排序案例保持默认全 0，
    // 避免无条件写入无效数据（该嵌套 struct 经 sortTiling{nullptr} 默认初始化，无脏值）。
    if (isSortDeterm_) {
        tilingData_.sortTiling.set_indicesTotalNum(indicesTotalNum_);
        tilingData_.sortTiling.set_keySize(keySize_);
        tilingData_.sortTiling.set_permSize(permSize_);
        tilingData_.sortTiling.set_countMode(countMode_);
        tilingData_.sortTiling.set_shapeMode(shapeMode_);
        tilingData_.sortTiling.set_dimNormalized(dim_);
        tilingData_.sortTiling.set_sortUsedCoreNum(static_cast<uint32_t>(sortUsedCoreNum_));
        tilingData_.sortTiling.set_numTileData(sortR_.numTileData);
        tilingData_.sortTiling.set_tileCount(sortR_.tileCount);
        tilingData_.sortTiling.set_activeCores(sortR_.activeCores);
        tilingData_.sortTiling.set_tmpUbSize(sortR_.tmpUbSize);
        tilingData_.sortTiling.set_isSingleCore(sortR_.isSingleCore);
        tilingData_.sortTiling.set_wsLinearIdxOff(wsLinearIdxOff_);
        tilingData_.sortTiling.set_wsSortedOff(wsSortedOff_);
        tilingData_.sortTiling.set_wsPermOff(wsPermOff_);
        tilingData_.sortTiling.set_wsSrcPosOff(wsSrcPosOff_);
    }

    const auto dataSize = tilingData_.GetDataSize();
    OP_CHECK_IF(capacity < dataSize,
                OP_LOGE(context_, "Tiling data requires %zu bytes, but the available capacity is %zu bytes.", dataSize,
                        capacity),
                return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(rawTilingData->GetData(), capacity);
    rawTilingData->SetDataSize(dataSize);
    return ge::GRAPH_SUCCESS;
}

void ScatterElementsV2AscTiling::DumpTilingInfo()
{
    if (scalarKey_ != 0) {
        OP_LOGD(context_->GetNodeName(), "Scalar scatter, elements=%ld, blocks=%ld", allAxis_, usedCoreNum_);
        return;
    }
    std::ostringstream info;
    info << "usedCoreNum: " << usedCoreNum_;
    info << ", dim: " << tilingData_.get_dim();
    info << ", rank: " << tilingData_.get_rank();
    info << ", dataStride:" << ToString(tilingData_.get_dataStride(), TILING_ARRAY_LEN).c_str();
    info << ", indicesStride: " << ToString(tilingData_.get_indicesStride(), TILING_ARRAY_LEN).c_str();
    info << ", updatesStride: " << ToString(tilingData_.get_updatesStride(), TILING_ARRAY_LEN).c_str();
    info << ", loopLength: " << tilingData_.get_loopLength();
    info << ", allAxis: " << tilingData_.get_allAxis();
    info << ", dataAxis: " << tilingData_.get_dataAxis();
    info << ", updatesAxis: " << tilingData_.get_updatesAxis();
    info << ", isScalarUpdates: " << tilingData_.get_isScalarUpdates();
    info << ", indicesUpdatesSameShape: " << tilingData_.get_indicesUpdatesSameShape();
    info << ", enableAdaptiveReduce: " << tilingData_.get_enableAdaptiveReduce();
    info << ", preAxis: " << tilingData_.get_preAxis();
    info << ", midAxis: " << tilingData_.get_midAxis();
    info << ", afterAxis: " << tilingData_.get_afterAxis();
    info << ", indicesUsedCoreNum: " << tilingData_.get_indicesUsedCoreNum();
    info << ", splitScatterAxis: " << (isDeterministic_ && dtype_ == ge::DT_INT64 && reduction_ == REDUCTION_ADD);
    info << ", indicesNormBlockData: " << tilingData_.get_indicesNormBlockData();
    info << ", indicesTailBlockData: " << tilingData_.get_indicesTailBlockData();
    info << ", baseS: " << tilingData_.get_baseS();
    info << ", baseA: " << tilingData_.get_baseA();
    info << ", sortSharedBufSize: " << tilingData_.get_sortSharedBufSize();
    info << ", isDeterministic: " << tilingData_.get_isDeterministic();
    info << ", isSortDeterministic: " << isSortDeterministic_;
    info << ", isSortDeterm: " << isSortDeterm_;
    info << ", sortUsedCoreNum: " << sortUsedCoreNum_;
    info << ", shapeMode: " << shapeMode_;
    info << ", keySize: " << keySize_;
    info << ", permSize: " << permSize_;
    info << ", indicesTotalNum: " << indicesTotalNum_;
    info << ", wsUserSize: " << wsUserSize_;
    info << ", tilingKey_: " << tilingKey_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterElementsV2", ScatterElementsV2AscTiling, FALLBACK_TILING_PRIORITY);
} // namespace optiling
