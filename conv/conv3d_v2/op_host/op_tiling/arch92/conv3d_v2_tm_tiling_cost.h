/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CONV3D_V2_TM_TILING_COST_H
#define OPS_CONV3D_V2_TM_TILING_COST_H

#include <array>
#include "conv3d_v2_tm_tiling_derive.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
struct CandidateScore {
    double time;
    double scalar;
    bool avoid;
};

constexpr int BUFFER_COUNT = 5; // AL1, BL1, AL0, BL0 and CL0.
namespace cost_model {
enum class PipelineIndex : int64_t { MTE2_INDEX, MTE1_INDEX, CUBE_INDEX, FIXPIPE_INDEX, AIV_INDEX, PIPELINE_COUNT };
// Ascend960DT theoretical profile. Rates are MAC/us or bytes/us per core.
constexpr double GHZ = 1.8;
constexpr double NS_PER_US = 1000.0;
constexpr double CYCLES_PER_US = GHZ * NS_PER_US;
constexpr double MTE2_PORT = 100.0 * CYCLES_PER_US;
constexpr double FIXPIPE_PORT = 256.0 * CYCLES_PER_US;
constexpr double START_US = 1.0;
constexpr double END_US = 0.5;
constexpr double BAD_FACTOR = 0.70;
constexpr double MACS_HF32 = 2048.0;
constexpr double MACS_FP32 = 256.0;
constexpr double MACS_FP16 = 4096.0;
constexpr double L1_BYTES_PER_US = 29491.2 * 1000.0;
constexpr double L2_BYTES_PER_US = 12000.0 * 1000.0;
constexpr double HBM_BYTES_PER_US = 7500.0 * 1000.0;
constexpr int64_t MAX_IRREGULAR_ELEMENTS = 1024;
constexpr int64_t MAX_SHORT_WEIGHT_N = 64;
constexpr double INSTRUCTIONS_PER_CYCLE = 1.15;
constexpr double SCALAR_ISSUE_PER_ITERATION = 37.0;
constexpr double SCALAR_ISSUE_PER_LOAD = 29.0;
constexpr double SCALAR_ISSUE_PER_STORE = 27.0;
constexpr double SCALAR_ISSUE_FIXED = 220.0;
constexpr int64_t SMALL_ROW_BYTES = 1024;

double CubeRate(const PlanParams& params);

struct Rates {
    explicit Rates(int64_t cores);
    double l1;
    double l2;
    double hbm;
};

// Depends on kBL1 and its UB split, not on the representative AIC or its M/N tiles.
double AivTime(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived);

struct Loss {
    double mte2;
    double fixpipe;
    bool avoid;
};

Loss InstructionLoss(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived, int64_t outputBytes);

// Python 3.12 sum() uses compensated addition. All five pipeline costs are nonnegative.
double Serialization(const std::array<double, BUFFER_COUNT>& costs, const TileConfig& tile);
} // namespace cost_model

double CalculateLowerBound(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived,
                           double aivTime);

// Reuse across kL0 < K and all DB variants of a fixed structural candidate.
// ReduceOneK can change MTE1 reuse: rebuild from the updated DerivedInfo when kL0 == K.
struct CandidateTerms {
    double base;
    double cubeResidual;
    double fixResidual;
    double l1Rate;
    int64_t tileBytesPerK;
    int64_t firstBiasBytes;
    int64_t totalK;
    int64_t stores;
    int64_t loads;
    std::array<double, BUFFER_COUNT> penalties;
    bool addMte1;
    bool avoid;
};

CandidateTerms MakeCandidateTerms(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived,
                                  double aivTime);
CandidateScore Evaluate(const CandidateTerms& terms, const TileConfig& tile);

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_CONV3D_V2_TM_TILING_COST_H
