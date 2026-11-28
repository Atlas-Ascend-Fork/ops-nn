/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302; // int64 + GM
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB = 303;
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB_INT64 = 304;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataSimt)
TILING_DATA_FIELD_DEF(int64_t, cumSumCoreNum);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreTailUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreTailUbFactors);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, rank);
TILING_DATA_FIELD_DEF(int64_t, axis);
TILING_DATA_FIELD_DEF(int64_t, repeatAxisSize);
TILING_DATA_FIELD_DEF(int64_t, totalRepeatSum);
TILING_DATA_FIELD_DEF(int64_t, totalOutSize);
TILING_DATA_FIELD_DEF(int64_t, isRepeatScalar);
TILING_DATA_FIELD_DEF(int64_t, srcRowTabOffset);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, outStrides);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, xStrides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_301, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_302, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_303, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_304, RepeatInterleaveTilingKernelDataSimt)

class RepeatInterleaveTilingKernelSimt : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelSimt(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelSimt() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    void CalcOutStrides();
    void CalcUseInt64();
    bool BuildMergedView();
    void UseOriginalView();
    void DumpSimtTilingInfo();

private:
    bool useInt64_{false};
    int64_t outStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t totalOutSize_{0};
    int64_t formerCoreOutNum_{0};
    int64_t tailCoreOutNum_{0};
    int64_t isRepeatScalar_{0};
    int64_t repeatsCount_{-1};
    int64_t prefixInUb_{0};
    int64_t maxPrefixByUb_{0};
    int64_t maxPrefixInUb_{0};
    int64_t srcRowTabOffset_{0};
    int64_t simtRank_{0};
    int64_t simtAxis_{0};
    int64_t simtXStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t simtOutStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t repeatAxisSize_{0};
    int64_t totalRepeatSum_{0};
};
} // namespace optiling
#endif
