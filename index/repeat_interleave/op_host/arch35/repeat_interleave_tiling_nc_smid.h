/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_SMID_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_SMID_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t MAX_DIM_NUM = 4;
constexpr int64_t SMID_MAX_TAIL_DIM_NUM = 3;
constexpr int64_t SMID_MAX_OUTER_DIM_NUM = 3;
constexpr int64_t REPEAT_INTERLEAVE_SMID_TILING_KEY = 103;
constexpr int64_t REPEAT_INTERLEAVE_SMID_TILING_KEY_CUMSUMINUB = 104;
constexpr int64_t REPEAT_INTERLEAVE_SMID_TILING_KEY_PREFIX_UB = 105;
constexpr int64_t PREFIX_SCAN_REPEATS_BYTES = 512;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataNc)
TILING_DATA_FIELD_DEF(int64_t, axisLen);
TILING_DATA_FIELD_DEF(int64_t, axisStride);
TILING_DATA_FIELD_DEF(int64_t, outerDimNum);
TILING_DATA_FIELD_DEF_ARR(int64_t, SMID_MAX_OUTER_DIM_NUM, outerDimSize);
TILING_DATA_FIELD_DEF_ARR(int64_t, SMID_MAX_OUTER_DIM_NUM, outerDimStride);
TILING_DATA_FIELD_DEF(int64_t, totalOutAxis);
TILING_DATA_FIELD_DEF(int64_t, tailDimNum);
TILING_DATA_FIELD_DEF_ARR(int64_t, SMID_MAX_TAIL_DIM_NUM, tailDimSize);
TILING_DATA_FIELD_DEF_ARR(int64_t, SMID_MAX_TAIL_DIM_NUM, tailDimStride);
TILING_DATA_FIELD_DEF(int64_t, dmaLevel);
TILING_DATA_FIELD_DEF(int64_t, alignUnitSize);
TILING_DATA_FIELD_DEF(int64_t, copyBlockSize);
TILING_DATA_FIELD_DEF(int64_t, repeatCapacity);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
TILING_DATA_FIELD_DEF(int64_t, colTileElemCount);
TILING_DATA_FIELD_DEF(int64_t, repeatScalarValue);
TILING_DATA_FIELD_DEF(int64_t, cumSumCoreNum);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreTailUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreTailUbFactors);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_103, RepeatInterleaveTilingKernelDataNc)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_104, RepeatInterleaveTilingKernelDataNc)

class RepeatInterleaveTilingKernelNc : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelNc(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelNc() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void DumpTilingInfo() override;

private:
    void ComputeRowDims();
    void ComputeRowGroup();
    int64_t GetMaxInputElement();
    void ComputeNddmaPlan(int64_t targetTileSize);
    int64_t ComputeDesiredColTile();
    void FinalizeColTile(int64_t targetTileSize);
    void SaveTilingData();

    int64_t outerCount_{1};
    int64_t outerDimNum_{0};
    int64_t outerDimSize_[SMID_MAX_OUTER_DIM_NUM] = {0, 0, 0};
    int64_t outerDimStride_[SMID_MAX_OUTER_DIM_NUM] = {0, 0, 0};
    int64_t axisLen_{1};
    int64_t axisStride_{0};
    int64_t rowCount_{0};
    int64_t rowElemCount_{1};
    int64_t tailDimNum_{0};
    int64_t tailDimSize_[SMID_MAX_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t tailDimStride_[SMID_MAX_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t alignUnitSize_{1};
    int64_t copyBlockSize_{1};
    int64_t dmaLevel_{1};
    int64_t maxUbElems_{1};
    int64_t elemBytes_{1};
    int64_t repeatElemBytes_{1};
    int64_t xInCapacity_{1};
    int64_t repeatCapacity_{1};
    int64_t rowGroupNum_{1};
    int64_t desiredColTileNum_{1};
    int64_t colTileNum_{1};
    int64_t colTileElemCount_{1};
    int64_t rowsPerCore_{1};
    int64_t tailCoreRows_{1};
    int64_t repeatScalarValue_{-1};
    int64_t prefixMode_{REPEAT_INTERLEAVE_SMID_TILING_KEY};
    int64_t totalOutAxis_{0};
    RepeatInterleaveTilingKernelDataNc tilingData_;
};
} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_SMID_H_
