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
 * \file index_tiling.h
 * \brief Common compile info and base class for Index tiling
 */
#ifndef OPS_NN_PRIVATE_INDEX_INDEX_OP_HOST_ARCH35_INDEX_TILING_H_
#define OPS_NN_PRIVATE_INDEX_INDEX_OP_HOST_ARCH35_INDEX_TILING_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/op_const_def.h"
#include "tiling/tiling_api.h"

namespace optiling {
constexpr uint32_t INDEX_MAX_DIM = 8;
constexpr uint32_t INDEX_LIMIT_DIM = 5;
constexpr uint32_t INDEX_SIMT_DCACHE_SIZE = 128 * 1024;
constexpr uint32_t INDEX_NOCON_DCACHE_SIZE = 32 * 1024;
constexpr uint64_t INDEX_POINT_GATHER_MAX_COUNT = 4096;
#ifdef DAVID_FPGA
constexpr uint32_t INDEX_MAX_THREAD = 128;
constexpr uint32_t INDEX_LIMIT_THREAD = 64;
#else
constexpr uint32_t INDEX_MAX_THREAD = 512;
constexpr uint32_t INDEX_LIMIT_THREAD = 256;
#endif

// Report missing compile information or an invalid core count consistently across tiling templates.
inline void ReportIndexTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "Index", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

// view 输入按逻辑 shape 计算，避免把底层 storage 形状误用于索引与输出大小。
inline const gert::Shape& GetIndexShape(const gert::StorageShape* shape, bool isView)
{
    return isView ? shape->GetShape() : shape->GetStorageShape();
}

struct IndexCompileInfo {
    int32_t task_align;
    int32_t core_num;
    int32_t available_size;
    int32_t indices_num;
    int32_t align_num;
    int32_t after_v200;
    uint64_t ubSize;
};

bool AreIndexInputsContinuous(gert::TilingContext* context, uint32_t indicesNum);

inline bool IndicesNeedBroadcast(gert::TilingContext* context, size_t indicesIdx, uint32_t indicesNum)
{
    if (indicesNum <= 1) {
        return false;
    }
    auto firstShape = context->GetDynamicInputShape(indicesIdx, 0);
    if (firstShape == nullptr) {
        return false;
    }
    const auto& first = firstShape->GetShape();
    for (uint32_t j = 1; j < indicesNum; ++j) {
        auto curShape = context->GetDynamicInputShape(indicesIdx, j);
        if (curShape == nullptr) {
            return false;
        }
        if (curShape->GetShape() != first) {
            return true;
        }
    }
    return false;
}

class IndexTilingCommon : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit IndexTilingCommon(gert::TilingContext* context) : TilingBaseClass(context) {}

protected:
    ge::graphStatus GetPlatformInfo() override
    {
        auto platformPtr = context_->GetPlatformInfo();
        if (platformPtr == nullptr) {
            auto compileInfoPtr = static_cast<const IndexCompileInfo*>(context_->GetCompileInfo());
            OP_CHECK_IF(compileInfoPtr == nullptr,
                        ReportIndexTilingStageError(
                            context_->GetNodeName(),
                            "GetPlatformInfo: compile info is null while platform info is absent; the tiling "
                            "framework contract is broken"),
                        return ge::GRAPH_FAILED);
            coreNum_ = compileInfoPtr->core_num;
            ubSize_ = compileInfoPtr->ubSize;
        } else {
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
            coreNum_ = ascendcPlatform.GetCoreNumAiv();
            uint64_t ubSizePlatform;
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
            ubSize_ = ubSizePlatform;
        }
        OP_CHECK_IF(coreNum_ == static_cast<uint64_t>(0),
                    ReportIndexTilingStageError(context_->GetNodeName(),
                                                "GetPlatformInfo: coreNum is 0, expected > 0; check the SoC platform "
                                                "info and the OPP package"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    bool IsAscend950() const
    {
        auto platformPtr = context_->GetPlatformInfo();
        if (platformPtr == nullptr) {
            return false;
        }
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        return ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_3510;
    }

    static bool CanGatherPoints(ge::DataType dtype, uint64_t count)
    {
        return count > 0 && count <= INDEX_POINT_GATHER_MAX_COUNT &&
               (dtype == ge::DT_FLOAT || dtype == ge::DT_BF16 || dtype == ge::DT_INT64);
    }

    bool IsCapable() override { return true; }

    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }

    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }

    ge::graphStatus GetWorkspaceSize() override
    {
        size_t* workspace = context_->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
        workspace[0] = SYS_WORKSPACE;
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GenXDtype(uint64_t factor = 1) const
    {
        auto firstInput = context_->GetInputDesc(0);
        if (firstInput == nullptr) {
            OP_LOGE("IndexTilingCommon", "input desc is null");
            return 0;
        }
        auto paramsDtype = firstInput->GetDataType();
        uint64_t xDType = 1;
        if (paramsDtype == ge::DT_INT64 || paramsDtype == ge::DT_COMPLEX64) {
            xDType = DTYPE_SIZE_B64;
        } else if (paramsDtype == ge::DT_INT32 || paramsDtype == ge::DT_FLOAT) {
            xDType = DTYPE_SIZE_B32;
        } else if (paramsDtype == ge::DT_FLOAT16 || paramsDtype == ge::DT_BF16) {
            xDType = DTYPE_SIZE_B16;
        } else if (paramsDtype == ge::DT_INT8 || paramsDtype == ge::DT_BOOL || paramsDtype == ge::DT_UINT8) {
            xDType = DTYPE_SIZE_B8;
        } else {
            OP_LOGE_FOR_INVALID_DTYPE("IndexTilingCommon", "x", Ops::Base::ToString(paramsDtype).c_str(),
                                      "DT_INT64, DT_COMPLEX64, DT_INT32, DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, "
                                      "DT_BOOL, DT_UINT8");
            return 0;
        }
        return xDType * factor;
    }

protected:
    // 按末轴字节对齐尝试提升分块因子（优先 16B，其次 8/4/2B），返回提升倍数，0 表示无需提升
    uint64_t ParamsDtypeImprove(uint64_t lastDimSize, uint64_t dataTypeBytes);

    // 校验 x dtype 并按末轴对齐提升分块因子；返回 0 表示 dtype 非法，>1 为提升倍数，1 表示无需提升
    uint64_t ImproveLastAxisDtype(uint64_t* inputShapes, uint32_t inputDimNum, uint64_t& inputLength,
                                  uint64_t& outputLength);

    static constexpr uint64_t DTYPE_SIZE_B8 = 1;
    static constexpr uint64_t DTYPE_SIZE_B16 = 2;
    static constexpr uint64_t DTYPE_SIZE_B32 = 4;
    static constexpr uint64_t DTYPE_SIZE_B64 = 8;
    static constexpr uint64_t DTYPE_SIZE_B128 = 16;
    static constexpr size_t SYS_WORKSPACE = 0;
    uint64_t coreNum_{0};
    uint64_t ubSize_{0};
};

} // namespace optiling
#endif // OPS_NN_PRIVATE_INDEX_INDEX_OP_HOST_ARCH35_INDEX_TILING_H_
