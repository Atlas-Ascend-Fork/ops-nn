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
 * \file group_norm_grad_cpg_hw_recompute_tiling_arch35.cpp
 * \brief
 */
#include "group_norm_grad_tiling.h"
#include "group_norm_grad_tiling_common.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
// fp16/bf16 字节数（2B）：G/Cpg 对齐粒度 = blockSize / 该值
constexpr uint32_t FLOAT16_DTYPE_BYTES = 2;
// ---- 模板定位域门限常量 ----
constexpr int64_t RECOMPUTE_BIG_CPERG = 8000;
// 小NG分核域准入：Cpg >= RECOMPUTE_BIG_CPG_FACTOR*coreNum，或 HxW >= RECOMPUTE_MIN_HW
constexpr int64_t RECOMPUTE_BIG_CPG_FACTOR = 3;
constexpr int64_t RECOMPUTE_MIN_HW = 16384;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// DataCopyPad blockCount 上限（4095，tiling 侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// stage1 HW 分块长度上限（元素）
constexpr int64_t SPLIT_C_PER_G_HW_FACTOR_MAX = 2048;
// workspace 的 NC 段数（wsDs、wsDb）
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t WS_NG_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_EIGHT = 8;
constexpr int64_t CONST_SIXTEEN = 16;
constexpr int64_t CONST_32 = 32;
constexpr int64_t CONST_64 = 64;
constexpr int64_t CONST_96 = 96;
constexpr int64_t CONST_128 = 128;
} // namespace

// CpgHwRecompute 模板 tiling（优先级 120，tilingKey 701~705）
class GroupNormGradCpgHwRecomputeTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradCpgHwRecomputeTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    ge::graphStatus Stage4Tiling();
    int64_t Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign, const int64_t tTypeBytes,
                                const int64_t cacheBufferCount, const int64_t tmpSizeElems) const;
    int64_t Stage2GFactorUbBytes(const int64_t gFactor, const int64_t cpgFactor) const;
    int64_t Stage3CpgFactorUbBytes(const int64_t cpgFactor, const int64_t hwAlign) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradCpgHwRecomputeTilingData tilingData;
    // stage1（NC 分核、HW 二分折叠分块）
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1NcPerCore_ = 0;        // 主核处理的NC数量
    uint32_t stage1NcTailCore_ = 0;       // 尾核处理的NC数量
    uint32_t stage1NcFactor_ = 0;         // NC方向标准块长度
    int64_t stage1HwFactor_ = 0;          // HW方向标准块长度（元素）
    int64_t stage1BasicBlockLoopCnt_ = 0; // HW方向主块数量（二分树）
    uint32_t stage1ReduceTmpSize_ = 0;    // LastReduceSum 折叠临时行距（元素，fp32 块对齐）
    uint32_t stage1ResultCacheId_ = 0;    // 二分树最终结果所在 cache 层（层数 = 本值+1）
    // stage2（NGLoop 分核、G/Cpg 方向切分）
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2NGLoopPerCore_ = 0; // 主核处理NGLoop块数
    uint32_t stage2GFactor_ = 0;       // G方向标准块长度（非对齐，行向量 buffer 按 GFAlign 分配）
    uint32_t stage2CpgFactor_ = 0;     // Cpg方向标准块长度（8VL/4VL/2VL/VL，钳制到CperG）
    int64_t stage2CpgBasicBlockLoopCnt_ = 0; // Cpg方向主块数量（二分树）
    // stage3（NGCpgLoop 分核、Cpg/HW 方向切分）
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3NGCpgLoopPerCore_ = 0; // 主核处理NGCpg块数
    uint32_t stage3CpgFactor_ = 0;        // Cpg方向标准块长度
    int64_t stage3HwFactor_ = 0;          // HW方向标准块长度（VL 倍数，同时为行距）
    // stage4（ra_reduce_common）计算结果载体
    RaReduceCommonComputeParam raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 700;
};

bool GroupNormGradCpgHwRecomputeTiling::IsCapable()
{
    // ---- 模板定位域门限：大Cpg域 / 小NG大Cpg分核域 ----
    if (commonParams.CPerG > RECOMPUTE_BIG_CPERG) {
        return true;
    }
    if (commonParams.N * commonParams.G <= 2 && commonParams.CPerG >= static_cast<int64_t>(commonParams.coreNum) &&
        commonParams.HxW >= 4096 && commonParams.tTypeStr != ge::DT_FLOAT) {
        return true;
    }
    if (commonParams.N * commonParams.G <= static_cast<int64_t>(commonParams.coreNum) / 4 &&
        commonParams.CPerG > static_cast<int64_t>(commonParams.coreNum) &&
        (commonParams.CPerG >= RECOMPUTE_BIG_CPG_FACTOR * static_cast<int64_t>(commonParams.coreNum) ||
         commonParams.HxW >= RECOMPUTE_MIN_HW)) {
        return true;
    }
    return false;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::DoOpTiling()
{
    // 各stage分块预算不可行时返回 GRAPH_PARAM_INVALID
    ge::graphStatus status = Stage1Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage1 tiling status %d", status),
                    return status);

    status = Stage2Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage2 tiling status %d", status),
                    return status);

    status = Stage3Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage3 tiling status %d", status),
                    return status);

    status = Stage4Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage4 tiling status %d", status),
                    return status);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradCpgHwRecomputeTiling::GetTilingKey() const
{
    uint64_t tilingKey = this->modeKey_;
    if (commonParams.tTypeStr == ge::DataType::DT_FLOAT) {
        tilingKey += static_cast<uint64_t>(GNGDtypeKey::FLOAT_FLOAT);
    } else if (commonParams.tTypeStr == ge::DataType::DT_FLOAT16) {
        if (commonParams.uTypeStr == ge::DataType::DT_FLOAT16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_HALF);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_FLOAT);
        }
    } else if (commonParams.tTypeStr == ge::DataType::DT_BF16) {
        if (commonParams.uTypeStr == ge::DataType::DT_BF16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_BF16);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_FLOAT);
        }
    }
    OP_LOGD(opName, "cpg_hw_recompute tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::GetWorkspaceSize()
{
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | c2[NG] | c3[NG]，c2/c3 仅 dx_is_require 为 true 时申请
    int64_t nc = commonParams.N * commonParams.C;
    workSpaceSize_ = WS_NC_BUF_COUNT * nc;
    if (commonParams.dxIsRequire) {
        workSpaceSize_ += WS_NG_BUF_COUNT * (commonParams.N * commonParams.G);
    }
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    uint32_t blockDim = std::max(std::max(stage1UsedCoreNum_, stage2UsedCoreNum_),
                                 std::max(stage3UsedCoreNum_, stage4CoreUsed_));
    context_->SetBlockDim(blockDim);
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

// stage1：单 NC 块（factor 行）的 UB 占用量（字节）
int64_t GroupNormGradCpgHwRecomputeTiling::Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign,
                                                               const int64_t tTypeBytes, const int64_t cacheBufferCount,
                                                               const int64_t tmpSizeElems) const
{
    constexpr int64_t OUT_BUF_COUNT = 4;   // ds/db搬出Que（双buffer）
    constexpr int64_t CACHE_BUF_COUNT = 2; // ds/db二分树cache
    int64_t rowsAlign = Ops::Base::CeilAlign(factor, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    int64_t dyxBlockBytes = CONST_FOUR * factor * hwAlign * tTypeBytes;
    int64_t dsDbBlockBytes = CONST_TWO * factor * hwAlign * FLOAT_DTYPE_BYTES;
    int64_t rowBytes = (CONST_ONE + OUT_BUF_COUNT + CACHE_BUF_COUNT * cacheBufferCount) * rowsAlign * FLOAT_DTYPE_BYTES;
    int64_t tmpBytes = factor * tmpSizeElems * FLOAT_DTYPE_BYTES;
    return dyxBlockBytes + dsDbBlockBytes + rowBytes + tmpBytes + UB_RESERVE_SIZE;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage1Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t nc = commonParams.N * commonParams.C;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // ---------- NC分核 ----------
    // NC 均分到各核：主核 stage1NcPerCore 行，尾核 stage1NcTailCore 行
    stage1NcPerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1NcPerCore_)));
    stage1NcTailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1NcPerCore_) *
                                                       (static_cast<int64_t>(stage1UsedCoreNum_) - 1));

    // ---------- HW方向切分 ----------
    // HW 标准块 = min(HW, 上限)；行距按 T 类型 32B 对齐
    stage1HwFactor_ = std::min(commonParams.HxW, SPLIT_C_PER_G_HW_FACTOR_MAX);
    int64_t hwAlign = Ops::Base::CeilAlign(stage1HwFactor_, tPerBlock);

    // ---------- 二分折叠轮数 ----------
    int64_t rounds = Ops::Base::CeilDiv(commonParams.HxW, stage1HwFactor_);
    stage1BasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = CalCacheBufferCount(stage1BasicBlockLoopCnt_);
    stage1ResultCacheId_ = static_cast<uint32_t>(cacheBufferCount - 1); // 结果层 = 层数-1

    // ---------- LastReduceSum 折叠临时行距 ----------
    // 对齐 foldPoint（不超过 ceil(HwF/VL) 的二次幂）
    stage1ReduceTmpSize_ = static_cast<uint32_t>(Ops::Base::CeilAlign(
        FindNearestPower2(Ops::Base::CeilDiv(stage1HwFactor_, static_cast<int64_t>(commonParams.vectorLenElems))),
        static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)));

    // ---------- 切 UB：NC 块 factor 上界 ----------
    int64_t perFactorBytes = CONST_FOUR * hwAlign * tTypeBytes + CONST_TWO * hwAlign * FLOAT_DTYPE_BYTES +
                             stage1ReduceTmpSize_ * FLOAT_DTYPE_BYTES +
                             (CONST_ONE + CONST_FOUR + CONST_TWO * cacheBufferCount) * FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    while (factor > CONST_ONE &&
           Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, stage1ReduceTmpSize_) > ubSize) {
        factor--;
    }
    if (Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, stage1ReduceTmpSize_) > ubSize) {
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage1 factor not feasible. HwFactor: %ld, HW: %ld",
                stage1HwFactor_, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage1NcFactor_ = static_cast<uint32_t>(factor);
    return ge::GRAPH_SUCCESS;
}

// stage2：单 GFactor 的 UB 占用量（字节）
int64_t GroupNormGradCpgHwRecomputeTiling::Stage2GFactorUbBytes(const int64_t gFactor, const int64_t cpgFactor) const
{
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t gfAlign = Ops::Base::CeilAlign(gFactor, gfCpgAlign);
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
    int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = CalCacheBufferCount(basicBlockLoopCnt);
    // mean/rstd搬入Que（双buffer，U类型）
    int64_t bytes = CONST_FOUR * gfAlign * uTypeBytes;
    // meanF32/rstdF32 行（kernel 侧无条件分配）
    bytes += CONST_TWO * gfAlign * FLOAT_DTYPE_BYTES;
    // ds/db 搬入 Que（双 buffer[GF,CpgAlign]，float）
    bytes += CONST_FOUR * gFactor * cpgAlign * FLOAT_DTYPE_BYTES;
    if (commonParams.dgammaIsRequire) {
        // dgamma搬出Que（双buffer[GF,CpgAlign]）
        bytes += CONST_TWO * gFactor * cpgAlign * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire) {
        // gamma搬入Que（双buffer[GF,CpgAlign]，U类型）
        bytes += CONST_TWO * gFactor * cpgAlign * uTypeBytes;
        // ds/db二分树cache（[层数][GFAlign]两份）+ 轮内reduce结果行
        bytes += CONST_TWO * cacheBufferCount * gfAlign * FLOAT_DTYPE_BYTES;
        bytes += gfAlign * FLOAT_DTYPE_BYTES;
        // c2/c3搬出Que（双buffer[GFAlign]）
        bytes += CONST_TWO * gfAlign * FLOAT_DTYPE_BYTES;
        // 折叠临时：CpgFactor>2VL 为 [GF x 对齐foldPoint]
        if (cpgFactor > CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems)) {
            int64_t foldStrideElems = Ops::Base::CeilAlign(
                FindNearestPower2(Ops::Base::CeilDiv(cpgFactor, static_cast<int64_t>(commonParams.vectorLenElems))),
                static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
            bytes += gFactor * foldStrideElems * FLOAT_DTYPE_BYTES;
        } else {
            bytes += static_cast<int64_t>(commonParams.vectorLenElems) * FLOAT_DTYPE_BYTES;
        }
    }
    return bytes;
}

// stage2：NGLoop 分核
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage2Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);

    // ---------- CpgFactor 候选（钳制到 CperG）----------
    // NG 吃不满核：允许大块填 UB（128VL/96VL/64VL/32VL）；NG 够用：16VL 起向下到 VL
    const int64_t vlElems = static_cast<int64_t>(commonParams.vectorLenElems);
    const int64_t ngBlocksMax = commonParams.N * commonParams.G;
    constexpr int64_t CPG_CAND_CNT_MAX = 9; // 最多 128/96/64/32/16/8/4/2/1 VL 九档
    int64_t cpgFactorCandidates[CPG_CAND_CNT_MAX];
    int64_t cpgFactorCandidateCnt = 0;
    if (ngBlocksMax < coreNum) {
        cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_128 * vlElems;
        cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_96 * vlElems;
        cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_64 * vlElems;
        cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_32 * vlElems;
    }
    cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_SIXTEEN * vlElems;
    cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_EIGHT * vlElems;
    cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_FOUR * vlElems;
    cpgFactorCandidates[cpgFactorCandidateCnt++] = CONST_TWO * vlElems;
    cpgFactorCandidates[cpgFactorCandidateCnt++] = vlElems;
    for (int64_t idx = 0; idx < cpgFactorCandidateCnt; idx++) {
        if (cpgFactorCandidates[idx] > commonParams.CPerG) {
            cpgFactorCandidates[idx] = commonParams.CPerG;
        }
    }
    stage2GFactor_ = 0;
    for (int64_t candIdx = 0; candIdx < cpgFactorCandidateCnt; candIdx++) {
        int64_t cpgFactor = cpgFactorCandidates[candIdx];
        if (candIdx > 0 && cpgFactor == cpgFactorCandidates[candIdx - 1]) {
            continue; // 与前一档相同（钳制到 CperG）
        }

        // ---------- 无 dx/dgamma 输出：factor 取合法值 ----------
        if (!commonParams.dxIsRequire && !commonParams.dgammaIsRequire) {
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = 1;
            break;
        }

        // ---------- 切 UB：GFactor 上界 ----------
        int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
        int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
        int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
        int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
        int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
        int64_t cacheBufferCount = CalCacheBufferCount(basicBlockLoopCnt);
        // 每 GFactor 系数：mean/rstd 双 buffer(U) + f32 行两份 + ds/db 双 buffer[GF,CpgAlign] + [VecLen] 占位
        int64_t perGfBytes = CONST_FOUR * uTypeBytes + (CONST_TWO + CONST_FOUR * cpgAlign) * FLOAT_DTYPE_BYTES;
        if (commonParams.dgammaIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * FLOAT_DTYPE_BYTES;
        }
        if (commonParams.dxIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * uTypeBytes + CONST_TWO * cacheBufferCount * FLOAT_DTYPE_BYTES +
                          CONST_FOUR * FLOAT_DTYPE_BYTES;
            if (cpgFactor > CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems)) {
                // 折叠临时行距：对齐 foldPoint（不超过 ceil(CpgF/VL) 的二次幂）
                int64_t foldStrideElems = Ops::Base::CeilAlign(
                    FindNearestPower2(Ops::Base::CeilDiv(cpgFactor, static_cast<int64_t>(commonParams.vectorLenElems))),
                    static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
                perGfBytes += foldStrideElems * FLOAT_DTYPE_BYTES;
            }
        }
        // UB 预算：逐 buffer 精确累加，只留 UB_RESERVE_SIZE
        int64_t ubBudget = ubSize - UB_RESERVE_SIZE;
        int64_t gFactor = ubBudget / perGfBytes;
        gFactor = std::min(gFactor, commonParams.G);
        while (gFactor >= CONST_ONE && Stage2GFactorUbBytes(gFactor, cpgFactor) + UB_RESERVE_SIZE > ubSize) {
            gFactor--;
        }
        if (gFactor >= CONST_ONE) {
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = static_cast<uint32_t>(gFactor);
            break;
        }
    }
    if (stage2GFactor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage2 factor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G);
        return ge::GRAPH_PARAM_INVALID;
    }

    // ---------- Cpg方向二分折叠轮数 ----------
    // CperG 按 CpgFactor 切轮，下发主块数量；其余量 kernel 侧派生
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage2CpgFactor_));
    stage2CpgBasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);

    // ---------- NGLoop分核 ----------
    int64_t gLoopCnt = Ops::Base::CeilDiv(commonParams.G, static_cast<int64_t>(stage2GFactor_));
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    stage2NGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage3：单 CpgFactor 的 UB 占用量（字节）
int64_t GroupNormGradCpgHwRecomputeTiling::Stage3CpgFactorUbBytes(const int64_t cpgFactor, const int64_t hwAlign) const
{
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
    int64_t bytes = UB_COPIES_3 * UB_COPIES_2 * cpgFactor * hwAlign * tTypeBytes;
    bytes += UB_COPIES_2 * cpgAlign * uTypeBytes;
    bytes += cpgAlign * FLOAT_DTYPE_BYTES;
    return bytes;
}

// stage3：NGCpgLoop 分核（N×G×Cpg/CpgFactor 个 [CpgFactor,HW] 数据块均分各核，非合轴）：
// HW 取 VL 倍数（HW=250/cap=513 → 256），行首 32B 对齐，hwFactor 即 hwAlign
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage3Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t vectorLenElems = static_cast<int64_t>(commonParams.vectorLenElems);

    // ---------- cpg 基线 ----------
    int64_t cpgBase = vectorLenElems;
    if (commonParams.CPerG < cpgBase) {
        cpgBase = commonParams.CPerG;
    }

    // ---------- HW 方向（VL 倍数制） ----------
    // 字节口径：6*hwAlign*T*cpg + 2*cpgAlign*U + cpgAlign*4
    // HW 取 min(向上对齐 VL, cap 向下对齐 VL)，至少一个 VL
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t cpgAlignBase = Ops::Base::CeilAlign(cpgBase, gfCpgAlign);
    int64_t hwAlignCap = (ubSize - UB_RESERVE_SIZE - cpgAlignBase * (UB_COPIES_2 * uTypeBytes + FLOAT_DTYPE_BYTES)) /
                         (UB_COPIES_3 * UB_COPIES_2 * cpgBase * tTypeBytes);
    int64_t hwAlign = std::min(Ops::Base::CeilAlign(commonParams.HxW, vectorLenElems),
                               hwAlignCap / vectorLenElems * vectorLenElems);
    hwAlign = std::max(hwAlign, vectorLenElems);

    // ---------- Cpg 方向：按 hw 档反算最大 cpg ----------
    // 结果钳制到 CperG
    int64_t cpgFactor = cpgBase;
    if (cpgBase != commonParams.CPerG) {
        int64_t perCpgBytes = UB_COPIES_3 * UB_COPIES_2 * hwAlign * tTypeBytes + CONST_TWO * uTypeBytes +
                              FLOAT_DTYPE_BYTES;
        cpgFactor = std::min(commonParams.CPerG, (ubSize - UB_RESERVE_SIZE) / perCpgBytes);
        while (cpgFactor > CONST_ONE && Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
            cpgFactor--;
        }
    }
    // 末次总校验：不可行返回 GRAPH_PARAM_INVALID
    if (Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage3 factor not feasible. HwAlign: %ld, HW: %ld", hwAlign,
                commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage3CpgFactor_ = static_cast<uint32_t>(cpgFactor);
    stage3HwFactor_ = hwAlign;

    // ---------- NGCpgLoop分核 ----------
    int64_t cpgLoopCnt = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3CpgFactor_));
    int64_t ngcpgLoopBlocks = commonParams.N * commonParams.G * cpgLoopCnt;
    int64_t ngcpgLoopPerCore = Ops::Base::CeilDiv(ngcpgLoopBlocks, coreNum);
    stage3NGCpgLoopPerCore_ = static_cast<uint32_t>(ngcpgLoopPerCore);
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngcpgLoopBlocks, ngcpgLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce 成 C，复用 ra_reduce_common（mode1 不可行时落 mode2，非本 mode 字段置 0）
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage4Tiling()
{
    // ---------- ra_reduce 公共件参数 ----------
    RaReduceCommonPrepareParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubSize = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;               // 全量可用核数
    raParam.blockSize = commonParams.blockSize;           // UB搬运对齐块大小
    raParam.vectorLenElems = commonParams.vectorLenElems; // 矢量寄存器长度（fp32元素数）
    raParam.isReqDgamma = commonParams.dgammaIsRequire;
    raParam.isReqDbeta = commonParams.dbetaIsRequire;

    // ---------- NC reduce切分 ----------
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = static_cast<uint32_t>(raReduce_.coreNum);
    stage4Mode_ = static_cast<uint32_t>(raReduce_.ReduceMode);
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradCpgHwRecomputeTiling::SetTilingData()
{
    tilingData.cPerGBase.set_N(commonParams.N);
    tilingData.cPerGBase.set_C(commonParams.C);
    tilingData.cPerGBase.set_G(commonParams.G);
    tilingData.cPerGBase.set_HW(commonParams.HxW);
    tilingData.cPerGBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm));
    tilingData.cPerGBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_stage1UsedCoreNum(stage1UsedCoreNum_);
    tilingData.cPerGBase.set_stage2UsedCoreNum(stage2UsedCoreNum_);
    tilingData.cPerGBase.set_stage3UsedCoreNum(stage3UsedCoreNum_);

    tilingData.cPerGStage1.set_stage1NcPerCore(stage1NcPerCore_);                      // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1NcTailCore(stage1NcTailCore_);                    // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1NcFactor(stage1NcFactor_);                        // stage1 NC方向标准块
    tilingData.cPerGStage1.set_stage1HwFactor(static_cast<uint32_t>(stage1HwFactor_)); // HW方向标准块
    tilingData.cPerGStage1.set_stage1BasicBlockLoopCnt(
        static_cast<uint32_t>(stage1BasicBlockLoopCnt_));                 // HW方向主块数量
    tilingData.cPerGStage1.set_stage1ReduceTmpSize(stage1ReduceTmpSize_); // 折叠临时行距（元素）
    tilingData.cPerGStage1.set_stage1ResultCacheId(stage1ResultCacheId_); // 二分树结果层

    tilingData.cPerGStage2.set_stage2NGLoopPerCore(stage2NGLoopPerCore_); // stage2主核NGLoop块数
    tilingData.cPerGStage2.set_stage2GFactor(stage2GFactor_);             // G方向标准块
    tilingData.cPerGStage2.set_stage2CpgFactor(stage2CpgFactor_);         // Cpg方向标准块
    tilingData.cPerGStage2.set_stage2CpgBasicBlockLoopCnt(
        static_cast<uint32_t>(stage2CpgBasicBlockLoopCnt_)); // Cpg方向主块数量

    tilingData.cPerGStage3.set_stage3NGCpgLoopPerCore(stage3NGCpgLoopPerCore_);        // stage3主核NGCpg块数
    tilingData.cPerGStage3.set_stage3CpgFactor(stage3CpgFactor_);                      // Cpg方向标准块
    tilingData.cPerGStage3.set_stage3HwFactor(static_cast<uint32_t>(stage3HwFactor_)); // HW方向标准块

    // stage4：计算结果经 NCreduceSetTilingData 落盘（非本 mode 字段置 0 由 NCreduceTiling 保证）
    NCreduceSetTilingData(tilingData.raReduceCommon, raReduce_);
}

void GroupNormGradCpgHwRecomputeTiling::PrintTilingData()
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "HxW:                     %ld.", commonParams.HxW);
    OP_LOGD(opName, "NxG:                     %ld.", commonParams.N * commonParams.G);
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire);
    OP_LOGD(opName, "stage1UsedCoreNum:       %d.", stage1UsedCoreNum_);
    OP_LOGD(opName, "stage1NcPerCore:         %d.", stage1NcPerCore_);
    OP_LOGD(opName, "stage1NcTailCore:        %d.", stage1NcTailCore_);
    OP_LOGD(opName, "stage1NcFactor:          %d.", stage1NcFactor_);
    OP_LOGD(opName, "stage1HwFactor:          %ld.", stage1HwFactor_);
    OP_LOGD(opName, "stage1BasicBlockLoopCnt: %ld.", stage1BasicBlockLoopCnt_);
    OP_LOGD(opName, "stage1ReduceTmpSize:     %d.", stage1ReduceTmpSize_);
    OP_LOGD(opName, "stage1ResultCacheId:     %d.", stage1ResultCacheId_);
    OP_LOGD(opName, "stage2UsedCoreNum:       %d.", stage2UsedCoreNum_);
    OP_LOGD(opName, "stage2NGLoopPerCore:     %d.", stage2NGLoopPerCore_);
    OP_LOGD(opName, "stage2GFactor:           %d.", stage2GFactor_);
    OP_LOGD(opName, "stage2CpgFactor:         %d.", stage2CpgFactor_);
    OP_LOGD(opName, "stage2CpgBasicBlockLoopCnt: %ld.", stage2CpgBasicBlockLoopCnt_);
    OP_LOGD(opName, "stage3UsedCoreNum:       %d.", stage3UsedCoreNum_);
    OP_LOGD(opName, "stage3NGCpgLoopPerCore:  %d.", stage3NGCpgLoopPerCore_);
    OP_LOGD(opName, "stage3CpgFactor:         %d.", stage3CpgFactor_);
    OP_LOGD(opName, "stage3HwFactor:          %ld.", stage3HwFactor_);
    OP_LOGD(opName, "stage4ReduceMode:        %d.", stage4Mode_);
    OP_LOGD(opName, "stage4N:                 %ld.", raReduce_.N);
    OP_LOGD(opName, "stage4C:                 %ld.", raReduce_.C);
    OP_LOGD(opName, "stage4CPerCore:          %ld.", raReduce_.CPerCore);
    OP_LOGD(opName, "stage4CTailCore:         %ld.", raReduce_.CTailCore);
    OP_LOGD(opName, "stage4CoreUsed:          %d.", stage4CoreUsed_);
    OP_LOGD(opName, "stage4CFactorAlign:      %ld.", raReduce_.CFactorAlign);
    OP_LOGD(opName, "stage4BasicBlock:        %ld.", raReduce_.BasicBlock);
    OP_LOGD(opName, "stage4ResultCacheId:     %ld.", raReduce_.ResultCacheId);
    OP_LOGD(opName, "stage4NFactor:           %ld.", raReduce_.NFactor);
    OP_LOGD(opName, "stage4CacheBufferCount:  %ld.", raReduce_.cacheBufferCount);
    OP_LOGD(opName, "workSpaceSize:           %ld.", workSpaceSize_);
}
// 注册 CpgHwRecompute 模板 tiling（优先级 120，介于 BatchGroupFullLoad=110 与 mix=200 之间）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradCpgHwRecomputeTiling, 120);
} // namespace optiling
