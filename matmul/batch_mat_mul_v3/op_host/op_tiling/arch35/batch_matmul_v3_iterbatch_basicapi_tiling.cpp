/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_iterbatch_basicapi_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_iterbatch_basicapi_tiling.h"
#include "batch_matmul_v3_common_advanced.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"
#include "batch_matmul_v3_tiling_key.h"
#include "op_common/op_host/util/op_const_def.h"

namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;
// ------------------------------ GetL0C2OutFlag -------------------------------------------//
MatMulV3L0C2Out GetL0C2OutFlagDefault(const MatmulV3CompileInfo& /* compileInfo */, const MatMulV3Args& /* args */,
                                      const MatMulV3RunInfo& /* runInfo */, fe::PlatFormInfos* /* platformInfo */)
{
    return MatMulV3L0C2Out::ON_THE_FLY;
}

MatMulV3L0C2Out GetL0C2OutFlagDav3510(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                      const MatMulV3RunInfo& /* runInfo */, fe::PlatFormInfos* /* platformInfo */)
{
    if (args.nValue * args.bDtypeSize > BASIC_BLOCK_SIZE_256 &&
        args.nValue % (BASIC_BLOCK_SIZE_256 / args.bDtypeSize) != 0 &&
        compileInfo.aivNum == (compileInfo.aicNum * NUM_TWO)) {
        return MatMulV3L0C2Out::ND_FIXPIPE_1_2;
    }
    return MatMulV3L0C2Out::ON_THE_FLY;
}

void SetIterBatchCubeBoundInfo(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                               MatMulV3RunInfo& runInfo, fe::PlatFormInfos* platformInfo)
{
    const double hbmBW = MatMulV3TilingHelper::GetHbmBW(static_cast<int64_t>(compileInfo.aicNum), compileInfo,
                                                        platformInfo);
    const double l2BW = MatMulV3TilingHelper::GetL2BW(static_cast<int64_t>(compileInfo.aicNum), compileInfo,
                                                      platformInfo);
    double singleCoreComputePower = MatMulV3TilingHelper::GetCoreFreq(platformInfo) * NUM_EIGHT;
    const bool isFP32 = args.aType == ge::DT_FLOAT && !args.isHf32;
    if (IsNpuArch3510Series(compileInfo.npuArch) && isFP32) {
        singleCoreComputePower /= BASIC_BLOCK_SIZE_16;
    }
    const double computePower = singleCoreComputePower * compileInfo.aicNum;
    // IterBatch processes each batch as an independent MatMul; batchNum = 1 evaluates per single MatMul.
    runInfo.cubeBoundEdge = MatMulV3TilingHelper::GetCubeBoundEdge(compileInfo, args, 1UL, hbmBW, l2BW, computePower) *
                            MatMulV3TilingHelper::GetCubeBoundRatio(compileInfo);
    runInfo.cubeBoundParam = (1.0 / runInfo.baseM) + (1.0 / runInfo.baseN);
}

MatMulV3L0C2Out GetL0C2OutFlagDav9201(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args,
                                      const MatMulV3RunInfo& runInfo, fe::PlatFormInfos* platformInfo)
{
    const uint64_t cDtypeSize = ge::GetSizeByDataType(args.cType);
    const bool isUnalignedN = args.nValue * cDtypeSize % ALIGN_128 != 0 &&
                              args.nValue * cDtypeSize > BASIC_BLOCK_SIZE_256;
    double hbmBW = MatMulV3TilingHelper::GetHbmBW(static_cast<int64_t>(compileInfo.aicNum), compileInfo, platformInfo);
    double coreFreq = MatMulV3TilingHelper::GetCoreFreq(platformInfo);
    const double fixpBoundEdge = static_cast<double>(
        ops::CeilDiv(args.mValue * args.nValue, args.mValue + args.nValue));
    const bool isFixpDominantMte2 = static_cast<double>(args.kValue) <= fixpBoundEdge;
    double singleCoreComputePower = coreFreq * NUM_EIGHT;
    const bool isFP32 = args.aType == ge::DT_FLOAT && !args.isHf32;
    if (isFP32) {
        singleCoreComputePower /= BASIC_BLOCK_SIZE_16;
    }
    const double computePower = singleCoreComputePower * compileInfo.aicNum;
    const double cubeTimeLessFixpipeEdge = static_cast<double>(cDtypeSize) * computePower * BASIC_BLOCK_K_512_BYTE /
                                           (hbmBW * TIME_CONVERT_UNIT);
    const bool isCubeTimeLessFixpipe = static_cast<double>(args.kValue) <= cubeTimeLessFixpipeEdge;
    // IterBatch is inherently multi-round: IsCapable requires batchC > aicNum.
    bool fixpipeBound = isUnalignedN && isFixpDominantMte2;
    if (runInfo.cubeBoundParam <= runInfo.cubeBoundEdge) {
        fixpipeBound = isCubeTimeLessFixpipe && fixpipeBound;
    }
    if (!fixpipeBound) {
        return MatMulV3L0C2Out::ON_THE_FLY;
    }
    return MatMulV3L0C2Out::ND_FIXPIPE_1_1;
}

using GetL0C2OutFlagFunc = MatMulV3L0C2Out (*)(const MatmulV3CompileInfo&, const MatMulV3Args&, const MatMulV3RunInfo&,
                                               fe::PlatFormInfos*);

const static std::map<NpuArch, GetL0C2OutFlagFunc> GetL0C2OutFlagFuncMap = {
    {Ops::Base::DAV_3510, GetL0C2OutFlagDav3510},
    {Ops::Base::DAV_9201, GetL0C2OutFlagDav9201},
    {Ops::Base::DAV_9202, GetL0C2OutFlagDav9201},
};
} // namespace

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_3510, ITER_BATCH_BASICAPI);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_9201, ITER_BATCH_BASICAPI);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_9202, ITER_BATCH_BASICAPI);

// supportMmadS8S4平台
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_RESV, ITER_BATCH_BASICAPI);

MatMulV3L0C2Out BatchMatMulV3IterBatchBasicApiTiling::GetL0C2OutFlag() const
{
    auto iter = (GetL0C2OutFlagFuncMap.find(compileInfo_.npuArch) == GetL0C2OutFlagFuncMap.end()) ?
                    GetL0C2OutFlagDefault :
                    GetL0C2OutFlagFuncMap.at(compileInfo_.npuArch);
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    return iter(compileInfo_, args_, runInfo_, platformInfo);
}

uint64_t BatchMatMulV3IterBatchBasicApiTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(MatMulV3BatchModel::SINGLE_BIAS_MODEL)
        .SetL0C2Out(l0C2Out_)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3IterBatchBasicApiTiling::GetTilingDataProcess(
    BatchMatMulV3IterBatchBasicTilingData& tilingData) const
{
    ge::graphStatus ret = MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    SetCopyGM2L1Mode(tilingData);
    return ge::GRAPH_SUCCESS;
}

constexpr uint64_t MOV_ALIGN_MAX_THRESHOLD_BYTES = 512UL;

static bool CheckMovAlignSupport(uint64_t nValue, uint64_t dValue, uint64_t dtypeSize)
{
    // 单个 C0 block（32B）能容纳的元素数量，按 dtype 计算。
    const uint64_t singleC0ElementCount = BLOCK_BYTE_SIZE / dtypeSize;
    const uint64_t ndMatrixBytes = nValue * dValue * dtypeSize;
    // D 至少填满 3/4 个 C0 block，避免 mov_align 重复搬运开销过大。
    return dValue * 4UL >= singleC0ElementCount * 3UL && ndMatrixBytes <= MOV_ALIGN_MAX_THRESHOLD_BYTES;
}

CopyGM2L1Mode BatchMatMulV3IterBatchBasicApiTiling::GetCopyGM2L1Mode(uint64_t nValue, uint64_t dValue,
                                                                     uint64_t dtypeSize) const
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201) {
        return CopyGM2L1Mode::ND2NZ;
    }
    if (nValue == 1UL) {
        return CopyGM2L1Mode::MERGE_ND2NZ;
    }
    if (CheckMovAlignSupport(nValue, dValue, dtypeSize)) {
        return CopyGM2L1Mode::MOV_ALIGN;
    }
    return CopyGM2L1Mode::ND2NZ;
}

void BatchMatMulV3IterBatchBasicApiTiling::SetCopyGM2L1Mode(BatchMatMulV3IterBatchBasicTilingData& tilingData) const
{
    const uint64_t aNValue = args_.isATrans ? args_.kValue : args_.mValue;
    const uint64_t aDValue = args_.isATrans ? args_.mValue : args_.kValue;
    const uint64_t bNValue = args_.isBTrans ? args_.nValue : args_.kValue;
    const uint64_t bDValue = args_.isBTrans ? args_.kValue : args_.nValue;
    const CopyGM2L1Mode aCopyMode = GetCopyGM2L1Mode(aNValue, aDValue, args_.aDtypeSize);
    const CopyGM2L1Mode bCopyMode = GetCopyGM2L1Mode(bNValue, bDValue, args_.bDtypeSize);
    tilingData.aCopyGM2L1Mode = static_cast<uint32_t>(aCopyMode);
    tilingData.bCopyGM2L1Mode = static_cast<uint32_t>(bCopyMode);
}

// DAV_RESV当前只支持基础API；非连续B(3D非连续transpose)仅基础API支持；后融合场景不支持TensorAPI
void BatchMatMulV3IterBatchBasicApiTiling::CheckTensorApiSupport()
{
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    bool isNonContiguousB = MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 1UL);
    apiLevel_ = (isNonContiguousB || compileInfo_.npuArch == NpuArch::DAV_RESV || !isBatchMatmul) ?
                    MatMulV3ApiLevel::BASIC_LEVEL :
                    MatMulV3ApiLevel::TENSOR_LEVEL;
}

bool BatchMatMulV3IterBatchBasicApiTiling::IsCapable()
{
    if (MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 0UL)) {
        OP_LOGD(args_.opName, "Non-contiguous transpose A does not support IterBatch Basic API.");
        return false;
    }
    if (args_.aFormat == ge::FORMAT_FRACTAL_NZ || args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGD(args_.opName, "[iterbatch_basicapi] The NZ format is not supported in this strategy.");
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        return false;
    }
    bool isNotEqualBatch = batchInfo_->batchA0 != batchInfo_->batchB0 || batchInfo_->batchA1 != batchInfo_->batchB1 ||
                           batchInfo_->batchA2 != batchInfo_->batchB2 || batchInfo_->batchA3 != batchInfo_->batchB3;
    if (isNotEqualBatch) {
        return false;
    }
    if (batchInfo_->batchC <= compileInfo_.aicNum) {
        return false;
    }
    // when fp16 or (fp32 and m,k), m align to 16; when fp32 and k,m, m align to 8 * 2 for frac combine in loadtol0a
    alignMValue_ = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    alignKValue_ = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    // when fp16 or (fp32 and n,k), m align to 16; when fp32 and k,n, n align to 8 * 2 for frac combine in loadtol0b
    alignNValue_ = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignBiasSize = 0UL;
    if (args_.hasBias) {
        alignBiasSize = alignNValue_ * GetSizeByDataType(args_.biasType);
    }
    if (((alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize) * DB_SIZE >
        compileInfo_.l1Size) {
        return false;
    }

    iterBatchL0A_ = ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE, alignMValue_ * alignKValue_ * args_.aDtypeSize);
    iterBatchL0B_ = ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE, alignKValue_ * alignNValue_ * args_.aDtypeSize);
    iterBatchL0C_ = ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE, alignMValue_ * alignNValue_ * DATA_SIZE_FP32);
    iterBatchL1_ = ops::FloorDiv(
        compileInfo_.l1Size / DB_SIZE,
        (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize);
    l0CanLoadBatch_ = (std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_}) >= 1UL);
    if (args_.hasBias) {
        uint64_t iterBatchBiasBt = ops::FloorDiv(compileInfo_.btSize / DB_SIZE, alignNValue_ * DATA_SIZE_FP32);
        l0CanLoadBatch_ = l0CanLoadBatch_ && (iterBatchBiasBt >= 1UL);
    }
    constexpr static double defaultBalanceOfBatch = 0.8;
    if (!l0CanLoadBatch_) {
        // if l0 can not load multi part of batch, cal to avoid formulate unbalance issue.
        double avgIterBatch = static_cast<double>(batchInfo_->batchC) / static_cast<double>(compileInfo_.aicNum);
        double actualMaxIterBatch = static_cast<double>(ops::CeilDiv(ops::CeilDiv(batchInfo_->batchC, iterBatchL1_),
                                                                     compileInfo_.aicNum) *
                                                        iterBatchL1_); // calculate one of the core load max batch
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch; // calculate fb rate of batch
        if (balanceRateOfBatch < defaultBalanceOfBatch) {              // balance of batch lower than 0.8
            OP_LOGI(args_.opName,
                    "FormulateBalanceRate lower than %f, unable to enter in bmm iterbatch module, "
                    "balanceRateOfBatch is %f.",
                    defaultBalanceOfBatch, balanceRateOfBatch);
            return false;
        }
        uint64_t iterBatchL0CNoDB = ops::FloorDiv(compileInfo_.l0CSize, alignMValue_ * alignNValue_ * DATA_SIZE_FP32);
        if (iterBatchL0CNoDB < 1UL) {
            OP_LOGI(args_.opName, "baseM/baseN should load multi times, skip iterbatch");
            return false;
        }
    }
    OP_LOGI(args_.opName, "Enter BatchMatmul basicapi iterbatch module.");
    return true;
}

uint64_t BatchMatMulV3IterBatchBasicApiTiling::GetNumBlocks() const { return compileInfo_.aicNum; }

ge::graphStatus BatchMatMulV3IterBatchBasicApiTiling::DoOpTiling()
{
    constexpr uint64_t mmadCount = 8UL;            // cube count which will cause issuequene
    constexpr uint64_t fullCopySize = 64 * 1024UL; // datasize moving once which can use full of bandwith
    if (mmadCount * (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize > fullCopySize) {
        runInfo_.iterBatchL1 = std::min(
            {iterBatchL1_, mmadCount, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1, mmadCount}), 1UL);
    } else {
        runInfo_.iterBatchL1 = std::min({iterBatchL1_, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1}),
                                        1UL);
    }

    // transpose
    auto mat2ViewShape = context_->GetInputShape(1)->GetOriginShape();
    // 特殊处理3D非连续场景
    if (MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 1UL)) {
        const size_t mat2DimNum = mat2ViewShape.GetDimNum();
        size_t innerBatch = 0;
        innerBatch = mat2ViewShape[mat2DimNum - NUM_THREE];
        size_t upperBound = std::min(innerBatch, runInfo_.iterBatchL1);
        size_t iterBatchL1 = 1;
        for (size_t x = upperBound; x >= 1; --x) {
            if (innerBatch % x == 0) {
                iterBatchL1 = x;
                break;
            }
        }
        runInfo_.iterBatchL1 = iterBatchL1;
        runInfo_.innerBatch = innerBatch;
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0C_, runInfo_.iterBatchL0, runInfo_.iterBatchL1}), 1UL);
    }

    if (l0CanLoadBatch_) { // l0 can load multi batch, baseM,N,K equals to aligned ori m,n,k
        runInfo_.baseM = alignMValue_;
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = alignKValue_;
    } else { // l0 cannot load multi batch, adjust baseM, baseN, baseK for l0
        // 与aswt一致：一个 batch 输出能整块放下 L0C 时，优先整维覆盖 baseM/baseN （不切 M/N）, baseK 最后按 L0 适配
        if (alignMValue_ * alignNValue_ * DATA_SIZE_FP32 <= compileInfo_.l0CSize &&
            std::max(alignMValue_, alignNValue_) * BASIC_BLOCK_SIZE_16 <=
                compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize) {
            runInfo_.baseM = alignMValue_;
            runInfo_.baseN = alignNValue_;
            runInfo_.baseK = std::min(
                std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseM),
                         ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseN)),
                alignKValue_);
        } else if ((alignMValue_ < alignNValue_) && (alignMValue_ > alignKValue_)) { // fix K from mat A, adjust m,n
            runInfo_.baseK = alignKValue_;
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ < alignNValue_) && (alignMValue_ <= alignKValue_)) { // fix M from mat A, adjust K,N
            runInfo_.baseM = alignMValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseM),
                                      alignKValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ > alignKValue_)) { // fix K from mat B, adjust M,N
            runInfo_.baseK = alignKValue_;
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ <= alignKValue_)) { // fix N from mat B, adjust M,K
            runInfo_.baseN = alignNValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseN),
                                      alignKValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        }
        // baseN满足C2大小
        if (args_.hasBias) {
            runInfo_.baseN = std::min(runInfo_.baseN, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32);
        }
        // adjust basic block by l0c shape
        if (runInfo_.baseM >= runInfo_.baseN) {
            runInfo_.baseM = std::min(runInfo_.baseM,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseN));
        } else {
            runInfo_.baseN = std::min(runInfo_.baseN,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseM));
        }
        runInfo_.baseM = ops::FloorAlign(std::max(runInfo_.baseM, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseN = ops::FloorAlign(std::max(runInfo_.baseN, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = ops::FloorAlign(std::max(runInfo_.baseK, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    }

    SetIterBatchCubeBoundInfo(compileInfo_, args_, runInfo_, context_->GetPlatformInfo());
    CheckTensorApiSupport();
    // enable Fixpipe optimization
    l0C2Out_ = GetL0C2OutFlag();
    if (apiLevel_ != MatMulV3ApiLevel::TENSOR_LEVEL &&
        (compileInfo_.npuArch == Ops::Base::DAV_9201 || compileInfo_.npuArch == Ops::Base::DAV_9202)) {
        l0C2Out_ = MatMulV3L0C2Out::ON_THE_FLY;
    }
    if (l0C2Out_ == MatMulV3L0C2Out::ND_FIXPIPE_1_1) {
        const uint64_t cDtypeSize = ge::GetSizeByDataType(args_.cType);
        const uint64_t ubTileBytes = runInfo_.iterBatchL0 * runInfo_.baseM * runInfo_.baseN * cDtypeSize;
        runInfo_.mixInfo.ubDB = (ubTileBytes * DB_SIZE <= compileInfo_.ubSize) ? DB_SIZE : 1UL;
    }

    OP_LOGI(args_.opName,
            "In IterBatchBasicApi module, temp iterBatchL0A is %lu, temp iterBatchL0B is %lu, "
            "temp iterBatchL0C is %lu, temp iterBatchL1 is %lu, after calculation actual runInfo_.iterBatchL0 is %lu, "
            "runInfo_.iterBatchL1 is %lu, runInfo_.baseM is %lu, runInfo_.baseN is %lu",
            iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_, runInfo_.iterBatchL0, runInfo_.iterBatchL1,
            runInfo_.baseM, runInfo_.baseN);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchMatMulV3IterBatchBasicApiTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3IterBatchBasicTilingData>(tiling);
}

} // namespace batch_matmul_v3_advanced
} // namespace optiling
