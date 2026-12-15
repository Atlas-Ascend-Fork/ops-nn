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
 * \file tiling_cost_evaluator.h
 * \brief
 */
#ifndef TILING_COST_EVALUATOR_H
#define TILING_COST_EVALUATOR_H

#include <cstdint>
#include "../quant_batch_matmul_v3_compile_info.h"
#include "platform/platform_infos_def.h"

namespace optiling {

struct QuantBatchMatmulInfo;

struct AicTimeCost {
    double mmadTotalTime;
    double mmadLastRoundMaxtime;

    double mte1TotalTime;
    double mte1LastRoundMaxtime;

    double mte2TotalTime;
    double mte2LastRoundMaxtime;

    double fixpipeTotalTime;
    double fixpipeLastRoundMaxtime;

    double totalTime;
};

struct StreamKTimeCost {
    // AIV后处理耗时（仅streamK有效）
    AicTimeCost dpAicCost;
    AicTimeCost skAicCost;
    double aicCost = 0;

    double aivTotalTime = 0;
    double vectorHeadCost = 0;
    double workspace2UBCost = 0;
    double vecCalCost = 0;
    double ub2GMCost = 0;
    double totalTime;
};

struct CaseInfo {
    uint64_t mSize;
    uint64_t nSize;
    uint64_t kSize;
    uint64_t baseM;
    uint64_t baseN;
    uint64_t baseK;
    uint64_t usedCoreNum;
    uint64_t kL1;
    uint64_t outTypeSize;
    // K 方向 scale 的 L1 基块（数据元素口径），per-group scale 突发结构评估使用；置于末尾，
    // 未填的既有聚合初始化按默认 0 处理，不影响其余字段的位置初始化
    uint64_t scaleKL1 = 0UL;
};

class TilingCostEvaluator {
public:
    TilingCostEvaluator(const SocSpecifyParams& socParmas);
    ~TilingCostEvaluator() = default;

    bool EvaluateAicTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                         const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    bool EvaluateStreamkCost(const CaseInfo& caseInfo, uint64_t skSingleCoreK, const QuantBatchMatmulInfo& inputInfo,
                             const QuantBatchMatmulV3CompileInfo& compileInfo, StreamKTimeCost& res);

private:
    bool IsValidCaseInfo(const CaseInfo& caseInfo) const;
    bool IsValidSocParams() const;
    double GetRealL2Bw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo) const;
    double GetRealHbmBw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo) const;
    void EsitmateMmadTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo, AicTimeCost& res);

    // 单轮MTE1耗时，主要B4时如果有MTE1指令拆分，需要看是增加了mte1的好时，还是由于issueque问题反压了mte2
    void EstimateMte1Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo, AicTimeCost& res) const;
    double CalcTileMte1Time(const QuantBatchMatmulInfo& inputInfo, uint64_t mDim, uint64_t nDim, uint64_t kDim) const;

    // l2/hbm 带宽由启动核数决定；拆包开销由 EstimateMte2TimeWithBurstMisalign 按流量建模，带宽不折损
    void EstimateMte2Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                          const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    double EstimateMte2TimeWithBurstMisalign(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                             const QuantBatchMatmulV3CompileInfo& compileInfo) const;

    static double CalcOperandMte2MovedBytes(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                            bool isKOuterAxis, uint64_t outerSize, uint64_t outerBase, uint64_t tileCnt,
                                            ge::DataType dtype, bool isDn2nz = false);

    static double CalcPerGroupScaleMovedBytes(const QuantBatchMatmulInfo& inputInfo, bool isKOuterAxis,
                                              double dataBytes, uint64_t outerSize, uint64_t outerBase,
                                              uint64_t scaleKL1, ge::DataType dtype);

    // 单笔 burst 字节数、burst 起始间行距与笔数下，MTE2 实际搬运量与名义搬运量之比
    static double CalcMte2BurstMovedBytesRatio(uint64_t burstBytes, uint64_t stepBytes, uint64_t repeat);

    // dn2nz/nd2nz 连续整块拆分：整块字节数下实际搬运量（仅尾部一次补齐）与名义量之比
    static double CalcMte2ContiguousBlockRatio(uint64_t matrixBytes);

    void EstimateFixpTime(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res);

    void EstimateStreamkAivTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t kCnt, StreamKTimeCost& res);

    SocSpecifyParams socParams_;
};

} // namespace optiling

#endif // TILING_COST_EVALUATOR_H
