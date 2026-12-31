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
 * \file scatter_non_aliasing_add_tiling_base.h
 * \brief ascendc scatter non aliasing add tiling h
 */

#ifndef SCATTER_NON_ALIASING_ADD_TILING_BASE_H
#define SCATTER_NON_ALIASING_ADD_TILING_BASE_H
#pragma once
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

constexpr uint16_t OPTILING_MAX_RANK_COUNT = 8;
constexpr uint16_t OPTILING_MAX_SHAPE_RANK = 8;
/////////////////////////////////////
// tilingdata define
/////////////////////////////////////
struct ScatterNonAliasingAddTilingData {
    uint64_t blockNum;
    uint32_t rankSize;
    uint64_t blockTilingSize;
    uint64_t tailBlockTilingSize;
    uint32_t ubTilingSize;
    uint64_t sliceSize;
    uint64_t outPutShape[OPTILING_MAX_SHAPE_RANK];
    uint64_t strideList[OPTILING_MAX_RANK_COUNT];
    uint64_t indiceCastMode;
    int64_t varInAxis;
    int64_t indexRankSize;
    int64_t afterAxis;
    int64_t updateLoopSize;
    int64_t updateTailNum;
    int64_t indicesLoopSize;
    int64_t indiceTailNum;
    int64_t usedCoreNumBefore;
    int64_t indicesFactor;
    int64_t afterAxisFactor;
    int64_t eachCoreAfterAxisCount;
    int64_t tailCoreAfterAxisCount;
    int64_t tailUpdateLoopSize;
    int64_t tailUpdateAxisNum;
    int64_t eachCoreIndexCount;
    int64_t tailCoreIndexCount;
    int64_t isSplitAfterAxis;
    int64_t isSimdNonDeterminstic;
    int64_t isSort;
    int64_t singleCol;
    int64_t smallSliceMode;
    uint64_t totalVarElements;
};

class ScatterNonAliasingAddSimtTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit ScatterNonAliasingAddSimtTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context)
    {}
#ifdef DAVID_FPGA
    uint32_t maxThread_{128};
#else
    uint32_t maxThread_{1024};
#endif
    uint64_t coreNum_;
    uint64_t ubSize_;

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    uint32_t GetSortTmpSize(ge::DataType dataType, uint32_t lastAxisNum, bool isDescend);
    void DoOpTilingSplitAfter();
    void DoOpTilingSimdSplitIndices();
    void DoOpTilingSplitIndicesSingleCol();
    void DoOpTilingForSimdNonDetermin();
    void SelectTiling();
    void DumpTilingInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetCastType();

    // customized functions
    ge::graphStatus GenerateTilingKey();

private:
    ge::graphStatus UbTiling();
    void BlockTiling();
    void SetTilingData();
    void SetStride();
    std::string TilingDataToString();

private:
    int64_t totalCoreNum_{0};
    ge::DataType updateDtype_;
    ge::DataType indiceDtype_;
    ge::DataType indiceCastDtype_;
    uint64_t indiceCastMode_ = 0; // 0: 不Cast；1：int32 Cast int16；2：int64 Cast int32；3：int64 Cast int16
    uint64_t updateShapeSize{0};
    uint64_t indiceShapeSize{0};
    uint64_t varDimNum_{0};
    uint64_t outputShapeSize = 1;
    uint64_t alignFactor{0};
    uint64_t blockNum{0};
    uint64_t blockTilingSize{0};
    uint64_t tailBlockTilingSize{0};
    uint32_t ubTilingSize{0};
    uint32_t rankSize_{0};
    uint64_t sliceSize{0};
    uint64_t strideList[OPTILING_MAX_RANK_COUNT] = {0};
    uint64_t outPutShape[OPTILING_MAX_SHAPE_RANK] = {0};
    uint64_t workspaceSize{0};

    int64_t indicesAxis_ = 0;
    int64_t varInAxis_ = 1;
    int64_t updatesInAxis_ = 1;
    int64_t afterAxis_ = 1;
    int64_t varTypeSize_ = 0;
    int64_t indicesTypeSize_ = 0;
    int64_t indiceCastDtypeSize_ = 0;
    int64_t indicesFactor_ = 0;
    int64_t afterAxisFactor_ = 0;
    int64_t usedCoreNumBefore_ = 0;
    int64_t eachCoreAfterAxisCount_ = 0;
    int64_t tailCoreAfterAxisCount_ = 0;
    int64_t updateLoopSize_ = 0;
    int64_t updateTailNum_ = 0;
    int64_t indicesLoopSize_ = 0;
    int64_t indiceTailNum_ = 0;
    int64_t tailUpdateLoopSize_ = 0;
    int64_t tailUpdateTailNum_ = 0;
    int64_t isSplitAfterAxis_ = 0;

    int64_t eachCoreIndexCount_ = 0;
    int64_t tailCoreIndexCount_ = 0;
    int64_t isSimdNonDeterminstic_ = 0;
    int64_t isSort_ = 0;
    int64_t singleCol_ = 0;
    bool isAscend960DT_ = false;

    const char* opName = "ScatterNonAliasingAdd";
    ScatterNonAliasingAddTilingData tilingData;
};

} // namespace optiling
#endif // SCATTER_NON_ALIASING_ADD_TILING_BASE_H
