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
 * \file repeat_interleave_tiling_fast.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_FAST_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_FAST_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RepeatInterleaveFastData)
TILING_DATA_FIELD_DEF(int64_t, rows);
TILING_DATA_FIELD_DEF(int64_t, width);
TILING_DATA_FIELD_DEF(int64_t, strips);
TILING_DATA_FIELD_DEF(uint32_t, group);
TILING_DATA_FIELD_DEF(uint32_t, tileBytes);
TILING_DATA_FIELD_DEF(uint32_t, copies);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_701, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_702, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_703, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_704, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_705, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_706, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_707, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_708, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_709, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_710, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_711, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_712, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_713, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_714, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_715, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_716, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_717, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_718, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_719, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_720, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_721, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_722, RepeatInterleaveFastData)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_723, RepeatInterleaveFastData)

class RepeatInterleaveTilingKernelFast : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelFast(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}

private:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    bool IsDenseView() const;
    int64_t TileFastRows(int64_t rows, int64_t width, int64_t rep);
    int64_t TileVectors(int64_t inputBytes, int64_t rep, bool last);
    int64_t TileWide(int64_t rows, int64_t width, int64_t rep);

    uint64_t fastKey_{0};
    int64_t fastWidth_{0};
    int64_t fastGroup_{0};
    int64_t fastStrips_{1};
    int64_t fastTile_{0};
};
} // namespace optiling
#endif
