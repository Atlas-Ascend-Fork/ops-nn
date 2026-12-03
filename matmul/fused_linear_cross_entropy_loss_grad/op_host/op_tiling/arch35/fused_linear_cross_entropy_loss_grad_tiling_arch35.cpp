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
 * \file fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
 * \brief fused_linear_cross_entropy_loss_grad Ascend 950 (arch35) host tiling implementation.
 *
 * Flow: read shapes (op_api has already validated combos) -> mode detection
 * (softmaxOptional empty => memSave) -> TilingKey via ASCENDC_TPL_SEL_PARAM
 * (KEY = mode * 4 + inDtype * 2 + idxDtype) -> platform query (never hardcode)
 * -> per-GEMM MatmulApiTiling with multi-core shrink -> vector/stripe tiling
 * -> workspace sizing -> SetScheduleMode(BATCH_MODE_SCHEDULE) on success.
 */

#include "fused_linear_cross_entropy_loss_grad_tiling_arch35.h"
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/matrix/matmul_tiling.h"
#include "matmul/common/op_host/matmul_error_report.h"

using namespace ge;

namespace {

constexpr size_t FLCEG_INPUT_GRAD_IDX = 0; // grad
constexpr size_t FLCEG_INPUT_IDX = 1;      // input
constexpr size_t FLCEG_WEIGHT_IDX = 2;     // weight
constexpr size_t FLCEG_MASK_IDX = 3;       // target_mask
constexpr size_t FLCEG_TARGET_IDX = 4;     // masked_target
constexpr size_t FLCEG_LOGITS_MAX_IDX = 5; // logits_max (optional)
constexpr size_t FLCEG_SUM_EXP_IDX = 6;    // sum_expLogits (optional)
constexpr size_t FLCEG_SOFTMAX_IDX = 7;    // softmax (optional, mode switch)

constexpr uint64_t SYS_WORKSPACE_BYTES = 16 * 1024 * 1024; // MIX/KFC system workspace
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t ALIGN_32B = 32;
constexpr uint32_t VEC_BT_TILE = 16; // Update-stage row tile (<=32: 2D strided DataCopy blockCount limit)

// Col tile cap (perf-tuned): 1024 keeps in 2x64KB + out 2x32KB + aux ~4.4KB ~ 196KB
// <= 248KB per-core UB (shared with AIC Matmul under MIX); smaller V adapt to
// min(alignUp(V,16), 1024).
constexpr uint32_t VEC_V_TILE_MAX = 1024;

// MemSave stripe rows (16-aligned, >= updateRowTile, multiple of updateRowTile)
constexpr uint32_t STRIPE_ROWS = 128;

constexpr uint32_t STRIPES_PER_WAVE = 2; // Logits double-buffer slots (slot = stripe % 2)
constexpr uint64_t IN_DTYPE_BYTES = 2;
constexpr uint64_t FLOAT_BYTES = 4;
// Upper bound for tokenCount/vocabSize/hiddenDim: INT32_MAX covers the int32 fields of TCubeTiling and the
// tail fields; dims beyond it are rejected explicitly (EZ0015) instead of being
// silently truncated during uint32 narrowing.
constexpr uint64_t SHAPE_DIM_MAX = 0x7FFFFFFFULL; // INT32_MAX
// SetScheduleMode doc: must be 1 (batch co-residency) when the kernel uses
// multi-core sync (SyncAll), otherwise multi-stream deadlock.
constexpr uint32_t SCHED_BATCH_MODE = 1U;

const std::map<ge::DataType, matmul_tiling::DataType> FLCEG_DTYPE_MAP = {
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BFLOAT16},
    {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
};

inline uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline uint32_t AlignUpU32(uint32_t a, uint32_t align) { return (a + align - 1) / align * align; }

inline int64_t AlignUp64(int64_t a, int64_t align) { return (a + align - 1) / align * align; }

// Formal EZ1008 report for GEMM tiling failure (first and only report point; the
// outer PLOG context must use OP_LOGE_WITHOUT_REPORT to keep the first error unique).
// GetTiling only returns -1 silently, so the reason carries the GEMM tag and m/n/k.
inline void ReportGemmTilingFailed(const char* opName, const char* gemmTag, uint64_t m, uint64_t n, uint64_t k)
{
    Ops::NN::ReportMatmulTilingError(opName, std::string(gemmTag) + " MatmulApiTiling failed, m=" + std::to_string(m) +
                                                 ", n=" + std::to_string(n) + ", k=" + std::to_string(k) + ", rc=-1");
}

// Multi-core extension: when totalBlock < targetCores, alternately halve singleCoreM/N
// (16-aligned, never below base), then re-run GetTiling with the shrunk tile so that
// M/N/Ka/Kb stay consistent; a failed re-run must go to the failure path (the tiling
// would be a mixed state of shrunk M/N with stale Ka/Kb).
inline bool ShrinkSingleCoreTile(uint32_t m, uint32_t n, uint32_t targetCores, matmul_tiling::MatmulApiTiling& mmTiling,
                                 AscendC::tiling::TCubeTiling& cubeTiling, uint32_t& outMCnt, uint32_t& outNCnt)
{
    uint32_t baseM = static_cast<uint32_t>(cubeTiling.baseM);
    uint32_t baseN = static_cast<uint32_t>(cubeTiling.baseN);
    uint32_t floorM = baseM > ALIGN_16 ? baseM : ALIGN_16;
    uint32_t floorN = baseN > ALIGN_16 ? baseN : ALIGN_16;
    uint32_t shrinkM = true; // Alternate: M -> N -> M...
    while (true) {
        const uint32_t mCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
        const uint32_t nCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
        if (mCnt * nCnt >= targetCores) {
            break;
        }
        uint32_t candidate = 0;
        bool canShrink = false;
        if (shrinkM) {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16);
            canShrink = candidate >= floorM && candidate < static_cast<uint32_t>(cubeTiling.singleCoreM);
        } else {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            canShrink = candidate >= floorN && candidate < static_cast<uint32_t>(cubeTiling.singleCoreN);
        }
        if (canShrink) {
            if (shrinkM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(candidate);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(candidate);
            }
        } else {
            // Try the other side when this one cannot shrink; exit when neither can
            const bool otherM = !shrinkM;
            uint32_t otherCand = otherM ? AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16) :
                                          AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            bool otherCan = otherM ?
                                (otherCand >= floorM && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreM)) :
                                (otherCand >= floorN && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreN));
            if (!otherCan) {
                break;
            }
            if (otherM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(otherCand);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(otherCand);
            }
        }
        shrinkM = !shrinkM;
    }
    // Re-run tiling with the shrunk tile (M/N/Ka/Kb must stay consistent)
    const int32_t tileM = cubeTiling.singleCoreM;
    const int32_t tileN = cubeTiling.singleCoreN;
    const int32_t orgK = cubeTiling.Ka;
    mmTiling.SetShape(tileM, tileN, orgK);
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return false;
    }
    outMCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
    outNCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
    return true;
}

// Reject dims > INT32_MAX before any uint32 narrowing (EZ0015 with a precise
// param name and reason; a bare OP_LOGE would fall back to the internal EZ9999)
inline bool CheckShapeBounds(const gert::TilingContext* context, uint64_t tokenCount, uint64_t vocabSize,
                             uint64_t hiddenDim)
{
    if (tokenCount > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            context->GetNodeName(), "input", std::to_string(tokenCount).c_str(),
            "dim 0 of input (tokenCount) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce tokenCount to within INT32_MAX");
        return false;
    }
    if (vocabSize > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            context->GetNodeName(), "weight", std::to_string(vocabSize).c_str(),
            "dim 0 of weight (vocabSize) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce vocabSize to within INT32_MAX");
        return false;
    }
    if (hiddenDim > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            context->GetNodeName(), "input", std::to_string(hiddenDim).c_str(),
            "dim 1 of input (hiddenDim) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce hiddenDim to within INT32_MAX");
        return false;
    }
    return true;
}

// Mode detection (empty softmaxOptional => memSave; required-input combos are already
// rejected by the shared op_api) and dtype read via GetInputDesc; op_api already
// rejected invalid combos, here only map values with a defensive fallback
inline bool ReadDtypeAndMode(const gert::TilingContext* context, bool& memSave, ge::DataType& inDtype,
                             ge::DataType& idxDtype, ge::DataType& maskDtype)
{
    auto softmaxTensor = context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX);
    memSave = (softmaxTensor == nullptr);
    // memSave rebuilds softmax from the given row max/sum; the kernel reads both unconditionally,
    // so reject the call before an empty GM pointer reaches the device (op_api only guards aclnn)
    if (memSave && (context->GetInputTensor(FLCEG_LOGITS_MAX_IDX) == nullptr ||
                    context->GetInputTensor(FLCEG_SUM_EXP_IDX) == nullptr)) {
        Ops::NN::ReportMatmulParamError(context->GetNodeName(),
                                        "logitsMax or sumExpLogits can not be nullptr when softmax is nullptr.");
        return false;
    }

    const auto* inputDesc = context->GetInputDesc(FLCEG_INPUT_IDX);
    const auto* idxDesc = context->GetInputDesc(FLCEG_TARGET_IDX);
    const auto* maskDesc = context->GetInputDesc(FLCEG_MASK_IDX);
    if (inputDesc == nullptr || idxDesc == nullptr || maskDesc == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] input desc unavailable (input/maskedTarget/targetMask).");
        return false;
    }
    inDtype = inputDesc->GetDataType();
    idxDtype = idxDesc->GetDataType();
    maskDtype = maskDesc->GetDataType();
    if (FLCEG_DTYPE_MAP.find(inDtype) == FLCEG_DTYPE_MAP.end() ||
        (idxDtype != ge::DT_INT64 && idxDtype != ge::DT_INT32) ||
        (maskDtype != ge::DT_UINT8 && maskDtype != ge::DT_BOOL)) {
        OP_LOGE(context->GetNodeName(),
                "[flceg-arch35] unsupported dtype combination (input dtype=%d, masked_target dtype=%d, "
                "target_mask dtype=%d); op_api validation should have rejected it.",
                static_cast<int32_t>(inDtype), static_cast<int32_t>(idxDtype), static_cast<int32_t>(maskDtype));
        return false;
    }
    return true;
}

// Platform query (never hardcode); blockDim is the divisor/rotation stride source
// in the kernel; zero is rejected
inline bool GetBlockDim(const gert::TilingContext* context, uint32_t& blockDim, uint32_t& aicNum, uint32_t& aivNum)
{
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] platformInfo is nullptr.");
        return false;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    aicNum = ascendcPlatform.GetCoreNumAic();
    aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] invalid platform core numbers: aicNum=%u, aivNum=%u.", aicNum,
                aivNum);
        return false;
    }
    blockDim = aicNum < aivNum ? aicNum : aivNum; // Core group count for MIX_AIC_1_2
    return true;
}

// BT=0/H=0 short-circuit: the kernel handles it directly, no GEMM/vector tiling
inline bool FillShortCircuit(gert::TilingContext* context, FusedLinearCrossEntropyLossGradTilingData* tilingData,
                             uint64_t tokenCount, uint64_t vocabSize, uint64_t hiddenDim, uint32_t blockDim,
                             size_t* workspaceSizes)
{
    if (tokenCount != 0 && hiddenDim != 0) {
        return false;
    }
    const int64_t workspaceUpdateMatrixSize = 0;
    tilingData->workspaceUpdateMatrixSize = workspaceUpdateMatrixSize;
    workspaceSizes[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(workspaceUpdateMatrixSize);
    context->SetBlockDim(blockDim);
    OP_LOGI(context->GetNodeName(),
            "[flceg-arch35] short-circuit: tokenCount=%lu, vocabSize=%lu, hiddenDim=%lu, blockDim=%u.", tokenCount,
            vocabSize, hiddenDim, blockDim);
    return true;
}

// One GEMM tiling pass: set types/shape, run GetTiling, multi-core shrink, tail fields
inline bool FillGemmTiling(matmul_tiling::MatmulApiTiling& mmTiling, matmul_tiling::DataType mmDtype, uint32_t blockDim,
                           bool transA, bool transB, matmul_tiling::DataType cDtype, uint32_t m, uint32_t n, uint32_t k,
                           AscendC::tiling::TCubeTiling& cubeTiling, uint32_t& mCnt, uint32_t& nCnt, int32_t& tailM,
                           int32_t& tailN)
{
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transA);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transB);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, cDtype);
    mmTiling.SetBias(false);
    mmTiling.SetBufferSpace(-1, -1, -1, -1);
    mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return false;
    }
    if (!ShrinkSingleCoreTile(m, n, blockDim, mmTiling, cubeTiling, mCnt, nCnt)) {
        return false;
    }
    const uint32_t scM = static_cast<uint32_t>(cubeTiling.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(cubeTiling.singleCoreN);
    tailM = static_cast<int32_t>(m - (mCnt - 1) * scM);
    tailN = static_cast<int32_t>(n - (nCnt - 1) * scN);
    return true;
}

// inputGrad M=BT,N=H,K=V; weightGrad M=V,N=H,K=BT (transA)
inline bool FillDualGemmTiling(const gert::TilingContext* context,
                               FusedLinearCrossEntropyLossGradTilingData* tilingData, matmul_tiling::DataType mmDtype,
                               uint32_t blockDim, uint64_t tokenCount, uint64_t vocabSize, uint64_t hiddenDim)
{
    matmul_tiling::MatmulApiTiling mmTiling;
    if (!FillGemmTiling(mmTiling, mmDtype, blockDim, false, false, mmDtype, static_cast<uint32_t>(tokenCount),
                        static_cast<uint32_t>(hiddenDim), static_cast<uint32_t>(vocabSize), tilingData->inputGradTiling,
                        tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount, tilingData->inputGradTailM,
                        tilingData->inputGradTailN)) {
        ReportGemmTilingFailed(context->GetNodeName(), "inputGradGemm", tokenCount, hiddenDim, vocabSize);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "[flceg-arch35] inputGradGemm MatmulApiTiling failed, m(tokenCount)=%llu, "
                               "n(hiddenDim)=%llu, k(vocabSize)=%llu, rc=-1.",
                               static_cast<unsigned long long>(tokenCount), static_cast<unsigned long long>(hiddenDim),
                               static_cast<unsigned long long>(vocabSize));
        return false;
    }

    matmul_tiling::MatmulApiTiling mmTilingW;
    if (!FillGemmTiling(mmTilingW, mmDtype, blockDim, true, false, mmDtype, static_cast<uint32_t>(vocabSize),
                        static_cast<uint32_t>(hiddenDim), static_cast<uint32_t>(tokenCount),
                        tilingData->weightGradTiling, tilingData->weightGradMBlockCount,
                        tilingData->weightGradNBlockCount, tilingData->weightGradTailM, tilingData->weightGradTailN)) {
        ReportGemmTilingFailed(context->GetNodeName(), "weightGradGemm", vocabSize, hiddenDim, tokenCount);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "[flceg-arch35] weightGradGemm MatmulApiTiling failed, m(vocabSize)=%llu, "
                               "n(hiddenDim)=%llu, k(tokenCount)=%llu, rc=-1.",
                               static_cast<unsigned long long>(vocabSize), static_cast<unsigned long long>(hiddenDim),
                               static_cast<unsigned long long>(tokenCount));
        return false;
    }
    tilingData->inputGradTotalBlockCount = tilingData->inputGradMBlockCount * tilingData->inputGradNBlockCount;
    tilingData->weightGradTotalBlockCount = tilingData->weightGradMBlockCount * tilingData->weightGradNBlockCount;
    return true;
}

// Stage-1 logitsRecompute/stripe tiling (memSave only; zeroed in high-perf mode).
// logitsRecomputeTiling: SetShape(R, V, H), transB=true (weight^T), C=FP32 for logits precision;
// the M/N grid includes N column splits (transB column-slice semantics).
inline bool FillFwdStripeTiling(const gert::TilingContext* context,
                                FusedLinearCrossEntropyLossGradTilingData* tilingData, bool memSave,
                                matmul_tiling::DataType mmDtype, uint32_t blockDim, uint64_t tokenCount,
                                uint64_t vocabSize, uint64_t hiddenDim)
{
    if (!memSave) {
        tilingData->stripeRowCount = 0;
        tilingData->stripeCount = 0;
        tilingData->waveCount = 0;
        tilingData->logitsRecomputeMBlockCount = 0;
        tilingData->logitsRecomputeNBlockCount = 0;
        return true;
    }
    matmul_tiling::MatmulApiTiling mmTiling;
    // logitsRecompute tail blocks are generalized in-kernel via min(sc, remaining); placeholders here
    int32_t fwdTailMUnused = 0;
    int32_t fwdTailNUnused = 0;
    // A/B follow the input dtype (kernel: TIn x TIn^T -> float); only C stays FP32 for logits precision
    if (!FillGemmTiling(mmTiling, mmDtype, blockDim, false, true, matmul_tiling::DataType::DT_FLOAT, STRIPE_ROWS,
                        static_cast<uint32_t>(vocabSize), static_cast<uint32_t>(hiddenDim),
                        tilingData->logitsRecomputeTiling, tilingData->logitsRecomputeMBlockCount,
                        tilingData->logitsRecomputeNBlockCount, fwdTailMUnused, fwdTailNUnused)) {
        ReportGemmTilingFailed(context->GetNodeName(), "logitsRecomputeGemm", STRIPE_ROWS, vocabSize, hiddenDim);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "[flceg-arch35] logitsRecomputeGemm MatmulApiTiling failed, m(R)=%u, n(vocabSize)=%llu, "
                               "k(hiddenDim)=%llu, rc=-1.",
                               STRIPE_ROWS, static_cast<unsigned long long>(vocabSize),
                               static_cast<unsigned long long>(hiddenDim));
        return false;
    }
    const uint32_t stripeRowCount = STRIPE_ROWS;
    tilingData->stripeRowCount = stripeRowCount;
    tilingData->stripeCount = CeilDivU32(static_cast<uint32_t>(tokenCount), stripeRowCount);
    tilingData->waveCount = CeilDivU32(tilingData->stripeCount, STRIPES_PER_WAVE); // slot = stripe % 2
    return true;
}

// Update-stage tiling: row tile, col tile (adaptive, 16-aligned)
inline void FillVectorTiling(FusedLinearCrossEntropyLossGradTilingData* tilingData, uint64_t tokenCount,
                             uint64_t vocabSize)
{
    const uint32_t updateRowTileSize = VEC_BT_TILE;
    uint32_t updateColTileSize = AlignUpU32(
        static_cast<uint32_t>(vocabSize) < VEC_V_TILE_MAX ? static_cast<uint32_t>(vocabSize) : VEC_V_TILE_MAX,
        ALIGN_16);
    if (updateColTileSize == 0) {
        updateColTileSize = ALIGN_16;
    }
    tilingData->updateRowTile = updateRowTileSize;
    tilingData->updateColTile = updateColTileSize;
    tilingData->updateRowCount = CeilDivU32(static_cast<uint32_t>(tokenCount), updateRowTileSize);
    tilingData->updateRowTail = static_cast<uint32_t>(tokenCount) -
                                (tilingData->updateRowCount - 1) * updateRowTileSize;
    tilingData->updateColCount = CeilDivU32(static_cast<uint32_t>(vocabSize), updateColTileSize);
    tilingData->updateColTail = static_cast<uint32_t>(vocabSize) - (tilingData->updateColCount - 1) * updateColTileSize;
    tilingData->updateTotalTileCount = tilingData->updateRowCount * tilingData->updateColCount;
}

// Workspace: U (input dtype) + memSave logits double-buffer (STRIPES_PER_WAVE * R * V * FP32)
inline void FillWorkspace(FusedLinearCrossEntropyLossGradTilingData* tilingData, bool memSave, uint64_t tokenCount,
                          uint64_t vocabSize, size_t* workspaceSizes)
{
    const int64_t workspaceUpdateMatrixSize = AlignUp64(
        static_cast<int64_t>(tokenCount) * static_cast<int64_t>(vocabSize) * static_cast<int64_t>(IN_DTYPE_BYTES),
        ALIGN_32B);
    const int64_t workspaceLogitsSize = memSave ? AlignUp64(static_cast<int64_t>(STRIPES_PER_WAVE) *
                                                                static_cast<int64_t>(STRIPE_ROWS) *
                                                                static_cast<int64_t>(vocabSize) *
                                                                static_cast<int64_t>(FLOAT_BYTES),
                                                            ALIGN_32B) :
                                                  0;
    tilingData->workspaceUpdateMatrixSize = workspaceUpdateMatrixSize;

    workspaceSizes[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(workspaceUpdateMatrixSize) +
                        static_cast<size_t>(workspaceLogitsSize);
}

// Required on success: the kernel uses SyncAll, so batch co-residency must be
// enabled to avoid multi-stream deadlock
inline ge::graphStatus SetBatchScheduleMode(gert::TilingContext* context)
{
    const ge::graphStatus schedRet = context->SetScheduleMode(SCHED_BATCH_MODE);
    if (schedRet != ge::GRAPH_SUCCESS) {
        Ops::NN::ReportMatmulTilingError(context->GetNodeName(),
                                         "SetScheduleMode(BATCH_MODE_SCHEDULE=" + std::to_string(SCHED_BATCH_MODE) +
                                             ") failed, ret=" + std::to_string(static_cast<int32_t>(schedRet)) + ".");
    }
    return schedRet;
}

inline void LogMainline(const gert::TilingContext* context, const FusedLinearCrossEntropyLossGradTilingData* tilingData,
                        bool memSave, uint64_t tokenCount, uint64_t vocabSize, uint64_t hiddenDim, uint32_t blockDim,
                        uint32_t aicNum, uint32_t aivNum)
{
    if (memSave) {
        OP_LOGI(context->GetNodeName(),
                "[flceg-arch35] memSave mainline: tokenCount=%lu, vocabSize=%lu, hiddenDim=%lu, blockDim=%u(aic=%u, "
                "aiv=%u), "
                "logitsRecomputeGrid=%ux%u(scM=%d, scN=%d), inputGradGrid=%ux%u(scM=%d, scN=%d), "
                "weightGradGrid=%ux%u(scM=%d, scN=%d), "
                "stripeRowCount=%u stripeCount=%u waveCount=%u, updateRowTile=%u updateColTile=%u, "
                "workspaceUpdateMatrix=%ldB, workspaceLogits=%ldB.",
                tokenCount, vocabSize, hiddenDim, blockDim, aicNum, aivNum, tilingData->logitsRecomputeMBlockCount,
                tilingData->logitsRecomputeNBlockCount, tilingData->logitsRecomputeTiling.singleCoreM,
                tilingData->logitsRecomputeTiling.singleCoreN, tilingData->inputGradMBlockCount,
                tilingData->inputGradNBlockCount, tilingData->inputGradTiling.singleCoreM,
                tilingData->inputGradTiling.singleCoreN, tilingData->weightGradMBlockCount,
                tilingData->weightGradNBlockCount, tilingData->weightGradTiling.singleCoreM,
                tilingData->weightGradTiling.singleCoreN, tilingData->stripeRowCount, tilingData->stripeCount,
                tilingData->waveCount, tilingData->updateRowTile, tilingData->updateColTile,
                static_cast<long>(tilingData->workspaceUpdateMatrixSize),
                static_cast<long>(AlignUp64(static_cast<int64_t>(STRIPES_PER_WAVE) * static_cast<int64_t>(STRIPE_ROWS) *
                                                static_cast<int64_t>(vocabSize) * static_cast<int64_t>(FLOAT_BYTES),
                                            ALIGN_32B)));
    } else {
        OP_LOGI(context->GetNodeName(),
                "[flceg-arch35] highPerf mainline: tokenCount=%lu, vocabSize=%lu, hiddenDim=%lu, blockDim=%u(aic=%u, "
                "aiv=%u), "
                "inputGradGrid=%ux%u(scM=%d, scN=%d), weightGradGrid=%ux%u(scM=%d, scN=%d), updateRowTile=%u "
                "updateColTile=%u tiles=%u, workspaceUpdateMatrix=%ldB.",
                tokenCount, vocabSize, hiddenDim, blockDim, aicNum, aivNum, tilingData->inputGradMBlockCount,
                tilingData->inputGradNBlockCount, tilingData->inputGradTiling.singleCoreM,
                tilingData->inputGradTiling.singleCoreN, tilingData->weightGradMBlockCount,
                tilingData->weightGradNBlockCount, tilingData->weightGradTiling.singleCoreM,
                tilingData->weightGradTiling.singleCoreN, tilingData->updateRowTile, tilingData->updateColTile,
                tilingData->updateTotalTileCount, static_cast<long>(tilingData->workspaceUpdateMatrixSize));
    }
}

} // namespace

namespace optiling {

ge::graphStatus FusedLinearCrossEntropyLossGradTilingArch35(gert::TilingContext* context)
{
    const auto* inputShapePtr = context->GetInputShape(FLCEG_INPUT_IDX);
    const auto* weightShapePtr = context->GetInputShape(FLCEG_WEIGHT_IDX);
    if (inputShapePtr == nullptr || weightShapePtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] GetInputShape returns nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto inputShape = inputShapePtr->GetOriginShape();
    auto weightShape = weightShapePtr->GetOriginShape();
    const uint64_t tokenCount = static_cast<uint64_t>(inputShape.GetDim(0));
    const uint64_t hiddenDim = static_cast<uint64_t>(inputShape.GetDim(1));
    const uint64_t vocabSize = static_cast<uint64_t>(weightShape.GetDim(0));
    if (!CheckShapeBounds(context, tokenCount, vocabSize, hiddenDim)) {
        return ge::GRAPH_FAILED;
    }

    bool memSave = false;
    ge::DataType inDtype = ge::DT_FLOAT16;
    ge::DataType idxDtype = ge::DT_INT64;
    ge::DataType maskDtype = ge::DT_UINT8;
    if (!ReadDtypeAndMode(context, memSave, inDtype, idxDtype, maskDtype)) {
        return ge::GRAPH_FAILED;
    }

    uint32_t blockDim = 0;
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    if (!GetBlockDim(context, blockDim, aicNum, aivNum)) {
        return ge::GRAPH_FAILED;
    }

    // TilingKey = mode * 4 + inDtype * 2 + idxDtype (declaration order: T_IDX, T_IN, MODE)
    const uint64_t maskedTargetTplValue = (idxDtype == ge::DT_INT32) ? FLCEG_T_IDX_INT32 : FLCEG_T_IDX_INT64;
    const uint64_t inputDtypeTplValue = (inDtype == ge::DT_BF16) ? FLCEG_T_IN_BF16 : FLCEG_T_IN_FP16;
    const uint64_t computeModeTplValue = memSave ? FLCEG_MODE_MEM_SAVE : FLCEG_MODE_HIGH_PERF;
    ASCENDC_TPL_SEL_PARAM(context, maskedTargetTplValue, inputDtypeTplValue, computeModeTplValue);

    FusedLinearCrossEntropyLossGradTilingData*
        tilingData = context->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] GetTilingData returns nullptr.");
        return ge::GRAPH_FAILED;
    }
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] GetWorkspaceSizes returns nullptr.");
        return ge::GRAPH_FAILED;
    }
    *tilingData = FusedLinearCrossEntropyLossGradTilingData{}; // Zero-init: no stale data in unused fields
    tilingData->tokenCount = static_cast<int64_t>(tokenCount);
    tilingData->vocabSize = static_cast<int64_t>(vocabSize);
    tilingData->hiddenDim = static_cast<int64_t>(hiddenDim);
    // uint8 -> LSB-first bitmap, bool -> per-element (runtime field, not encoded in TilingKey)
    tilingData->maskIsBitmap = (maskDtype == ge::DT_UINT8) ? 1U : 0U;
    tilingData->blockDim = blockDim;

    if (FillShortCircuit(context, tilingData, tokenCount, vocabSize, hiddenDim, blockDim, workspaceSizes)) {
        return ge::GRAPH_SUCCESS;
    }

    const matmul_tiling::DataType mmDtype = FLCEG_DTYPE_MAP.at(inDtype);
    if (!FillDualGemmTiling(context, tilingData, mmDtype, blockDim, tokenCount, vocabSize, hiddenDim)) {
        return ge::GRAPH_FAILED;
    }
    if (!FillFwdStripeTiling(context, tilingData, memSave, mmDtype, blockDim, tokenCount, vocabSize, hiddenDim)) {
        return ge::GRAPH_FAILED;
    }
    FillVectorTiling(tilingData, tokenCount, vocabSize);
    FillWorkspace(tilingData, memSave, tokenCount, vocabSize, workspaceSizes);

    context->SetBlockDim(blockDim);
    const ge::graphStatus schedRet = SetBatchScheduleMode(context);
    if (schedRet != ge::GRAPH_SUCCESS) {
        return schedRet;
    }
    LogMainline(context, tilingData, memSave, tokenCount, vocabSize, hiddenDim, blockDim, aicNum, aivNum);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
