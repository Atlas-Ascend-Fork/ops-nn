/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu_group_quant_tiling_arch92.h
 * \brief Tiling of the hifloat4 quantization path (quant_mode = 1, ascend960dt / ascend960pr) of
 *        SituGluGroupQuant, ported from the SwigluHiF4QuantRegbaseTiling split logic.
 *        It is not registered on its own: Tiling4SituGluGroupQuant routes to it through
 *        RunSituGluGroupQuantHiF4Tiling.
 *
 *        The class and the entry are declared for every CANN version. The implementation is
 *        compiled for CANN 9.3.0 and later only (it needs SocVersion::ASCEND960DT / ASCEND960PR); on older
 *        versions RunSituGluGroupQuantHiF4Tiling rejects every quant_mode = 1 request.
 */

#ifndef QUANT_SITU_GLU_GROUP_QUANT_TILING_ARCH92_H
#define QUANT_SITU_GLU_GROUP_QUANT_TILING_ARCH92_H

#include <cstdint>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "../arch35/situ_glu_group_quant_tiling_arch35.h"

namespace optiling {

// ==================== Tiling Result ====================
// Same field set as SwigluHiF4QuantTilingResult of swiglu_hi_f4_quant.
struct SituGluGroupQuantHiF4TilingResult {
    int64_t basicDimNeg1{512};
    int64_t basicDimNeg2{1};
    int64_t usedCoreNum{0};
    int64_t maxBasicNumUbDimNeg1{0};
    int64_t maxBasicNumUbDimNeg2{0};
    int64_t ubLoopPerRow{0};
    int64_t ubTailPerRow{0};
    int64_t frontCoreNum{0};
    int64_t frontCoreBasicNumDimNeg2{0};
    int64_t frontCoreLoopTimes{0};
    int64_t frontCoreLastLoopBasicNum{0};
    int64_t tailCoreBasicNumDimNeg2{0};
    int64_t tailCoreLoopTimes{0};
    int64_t tailCoreLastLoopBasicNum{0};
};

// ==================== Tiling Class ====================
class SituGluGroupQuantHiF4Tiling {
public:
    SituGluGroupQuantHiF4Tiling(gert::TilingContext* context, const SituGluGroupQuantCompileInfo& compileInfo)
        : context_(context), compileInfo_(compileInfo) {};

    ge::graphStatus DoTiling();

private:
    ge::graphStatus CheckSoc();
    ge::graphStatus ParseAttrs();
    ge::graphStatus ValidateInput();
    ge::graphStatus ValidateOutput();
    ge::graphStatus CalculateTiling();
    ge::graphStatus FillTilingData();
    ge::graphStatus SetParams();
    int64_t GetUbFactorNeg1();
    void SetTilingParamsNeg1();

    gert::TilingContext* context_ = nullptr;
    const SituGluGroupQuantCompileInfo& compileInfo_;

    float beta_{1.0f};
    float linearBeta_{0.0f};
    bool activateLeft_{false};

    int64_t dimNum_ = 0;
    int64_t inputDimNeg1_ = 0;   // 2 * EPR
    int64_t inputDimNeg2_ = 1;   // rows (leading dims merged)
    int64_t outputYDimNeg1_ = 0; // EPR
    int64_t hasGroupIndex_ = 0;  // 1 = optional group_index instantiated
    int64_t groupIndexNum_ = 0;  // group_index length (number of experts)
    int64_t hasWeight_ = 0;      // 1 = optional weight instantiated
    SituGluGroupQuantHiF4TilingResult tilingResult_;
};

// ==================== Entry called by Tiling4SituGluGroupQuant ====================
ge::graphStatus RunSituGluGroupQuantHiF4Tiling(gert::TilingContext* context,
                                               const SituGluGroupQuantCompileInfo& compileInfo);

} // namespace optiling
#endif // QUANT_SITU_GLU_GROUP_QUANT_TILING_ARCH92_H
