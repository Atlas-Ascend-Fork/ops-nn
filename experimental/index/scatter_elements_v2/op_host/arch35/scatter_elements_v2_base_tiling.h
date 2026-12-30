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
 * \file scatter_elements_v2_base_tiling.h
 * \brief Shared arch35 compile info and base tiling class for ScatterElementsV2.
 */
#ifndef SCATTER_ELEMENTS_V2_BASE_TILING_H
#define SCATTER_ELEMENTS_V2_BASE_TILING_H

#include <cstdint>
#include <vector>
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "../../common/scatter_elements_v2_attr_defaults.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;

constexpr int16_t TILING_ARRAY_LEN = 7;
constexpr int64_t DATA_IDX = 0;
constexpr int64_t INDICES_IDX = 1;
constexpr int64_t UPDATES_IDX = 2;
constexpr int64_t ATTR_AXIS_IDX = 0;
constexpr int64_t ATTR_REDUCTION_IDX = 1;
constexpr int64_t ATTR_SCALAR_BITS_IDX = 3;

constexpr uint64_t REDUCTION_NONE = 0;
constexpr uint64_t REDUCTION_ADD = 1;
constexpr uint64_t REDUCTION_MUL = 2;

constexpr int64_t MAX_INT32_NUM = 2147483647;
constexpr int64_t DETERM_DCACHE_SIZE = 32768; // 32K
constexpr int64_t SIMT_UB_RES_SIZE = 640;
constexpr int64_t ASCENDC_TOOLS_WORKSPACE = 16777216; // 16M

struct ScatterElementsV2CompileInfoArch35 {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
    uint32_t workspaceSize = 0;
};

class ScatterElementsV2Arch35BaseTiling : public TilingBaseClass {
public:
    explicit ScatterElementsV2Arch35BaseTiling(gert::TilingContext* context) : TilingBaseClass(context) {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckInputShape();
    ge::graphStatus CheckXDtype(const ge::DataType dtype);
    bool CompareShape(const gert::Shape& shape1, const gert::Shape& shape2, int16_t dim = -1);
    void ComputeShape(const gert::Shape& dataShape, const gert::Shape& indicesShape, const gert::Shape& updatesShape);
    uint64_t GetStride(const std::vector<uint64_t>& shapeList, int16_t start);
    void ComputeStride();

    int16_t dim_ = 0;
    int16_t rank_ = 1;
    int16_t origRank_ = 1;
    int64_t platformUbSize_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t allAxis_ = 1;
    int64_t dataAxis_ = 1;
    int64_t updatesAxis_ = 1;
    int64_t scalarBits_ = ScatterElementsV2AttrDefaults::SCALAR_BITS;
    bool isScalarUpdates_ = false;
    bool indicesUpdatesSameShape_ = false;
    bool isDeterministicRequested_ = false;
    int32_t shapeMode_ = 0; // 0=SAME, 1=SUBSET
    uint64_t reduction_ = 0;
    uint64_t typeSize_ = 0;
    std::vector<uint64_t> dataCurSize_;
    std::vector<uint64_t> indicesCurSize_;
    std::vector<uint64_t> updatesCurSize_;
    uint64_t dataStride_[TILING_ARRAY_LEN] = {1, 1, 1, 1, 1, 1, 1};
    uint64_t indicesStride_[TILING_ARRAY_LEN] = {1, 1, 1, 1, 1, 1, 1};
    uint64_t updatesStride_[TILING_ARRAY_LEN] = {1, 1, 1, 1, 1, 1, 1};
    ge::DataType dtype_ = ge::DT_UNDEFINED;
    ge::DataType indicesDtype_ = ge::DT_UNDEFINED;
};
} // namespace optiling
#endif // SCATTER_ELEMENTS_V2_BASE_TILING_H
