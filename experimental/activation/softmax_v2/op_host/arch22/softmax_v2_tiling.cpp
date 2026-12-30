/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file softmax_v2_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <limits>
#include <set>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/softmax_v2_tiling_data.h"
#include "../../op_kernel/softmax_v2_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;
const uint32_t BLOCK_DIM = 8;
const uint32_t DOUBLE = 2; // 倍增的参数
static inline uint64_t AlignUp(uint64_t x, uint64_t a)
{
    if (a == 0) {
        return x;
    }
    return (x + a - 1) / a * a;
}

constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr uint32_t MAX_TILING_ELEMENTS = 4294967295U;
constexpr int64_t MAX_TILING_DIM = 2147483647LL;
constexpr int64_t DEFAULT_SOFTMAX_DIM = 3;
constexpr int32_t MAX_SOFTMAX_RANK = 4;
constexpr uint32_t BATCH_MODE = 1;

struct SoftmaxV2CompileInfo {};

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    totalIdx = inputX->GetStorageShape().GetShapeSize();
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, uint64_t sumspace, uint32_t typeSize)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    constexpr uint64_t WORKSPACE_ARRAYS = 2;
    OP_CHECK_IF(typeSize == 0 || sumspace > std::numeric_limits<uint64_t>::max() / typeSize,
                OP_LOGE(context, "reduction workspace size overflows"), return ge::GRAPH_FAILED);
    const uint64_t arrayBytes = sumspace * typeSize;
    OP_CHECK_IF(arrayBytes > std::numeric_limits<uint64_t>::max() / WORKSPACE_ARRAYS,
                OP_LOGE(context, "reduction workspace size overflows"), return ge::GRAPH_FAILED);
    const uint64_t operatorWorkspace = std::max<uint64_t>(WS_SYS_SIZE, WORKSPACE_ARRAYS * arrayBytes);
    OP_CHECK_IF(operatorWorkspace > std::numeric_limits<uint64_t>::max() - sysWorkspaceSize,
                OP_LOGE(context, "workspace size overflows"), return ge::GRAPH_FAILED);
    const uint64_t workspaceSize = operatorWorkspace + sysWorkspaceSize;
    OP_CHECK_IF(workspaceSize > std::numeric_limits<size_t>::max(),
                OP_LOGE(context, "workspace size does not fit platform size"), return ge::GRAPH_FAILED);
    currentWorkspace[0] = static_cast<size_t>(workspaceSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetReductionDim(gert::TilingContext* context, int32_t rank, int64_t& dim)
{
    // Legacy descriptors contain only dim. The shared schema appends it after axes and half_to_float.
    constexpr size_t DIM_INDEX = 2;
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    const size_t count = attrs->GetAttrNum();
    if (count == 1) {
        const auto* legacyDim = attrs->GetInt(0);
        if (legacyDim != nullptr) {
            dim = *legacyDim;
        }
        return ge::GRAPH_SUCCESS;
    }

    const auto* promote = attrs->GetBool(1);
    OP_CHECK_IF(promote != nullptr && *promote, OP_LOGE(context, "910B does not support half_to_float"),
                return ge::GRAPH_FAILED);
    const auto* explicitDim = count > DIM_INDEX ? attrs->GetInt(DIM_INDEX) : nullptr;
    if (explicitDim != nullptr) {
        dim = *explicitDim;
    } else {
        // aclnnSoftmax passes a one-element axes list. Only this form permits negative axes.
        const auto* axes = attrs->GetListInt(0);
        OP_CHECK_IF(axes != nullptr && axes->GetSize() > 1, OP_LOGE(context, "910B requires a single axis"),
                    return ge::GRAPH_FAILED);
        if (axes != nullptr && axes->GetSize() == 1) {
            const int64_t axis = axes->GetData()[0];
            dim = axis < 0 ? axis + rank : axis;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus SoftmaxV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    SoftmaxV2TilingData* tiling = context->GetTilingData<SoftmaxV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SoftmaxV2TilingData), 0, sizeof(SoftmaxV2TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto xStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const auto xShape = xStorageShape->GetOriginShape();
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const auto inputDataType = xDesc->GetDataType();
    uint32_t typeSize = sizeof(float);
    switch (inputDataType) {
        case ge::DT_FLOAT16:
            typeSize = sizeof(uint16_t);
            break;
        case ge::DT_FLOAT:
            typeSize = sizeof(float);
            break;
        default: // 不支持的数据类型
            return ge::GRAPH_FAILED;
    }
    // 第一个输入 ->得到输入的形状 -> 每个维度相乘
    const int64_t shapeSize = xShape.GetShapeSize();
    OP_CHECK_IF(shapeSize <= 0 || static_cast<uint64_t>(shapeSize) > MAX_TILING_ELEMENTS,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "x", std::to_string(shapeSize),
                                                          "the element count must be positive and fit uint32"),
                return ge::GRAPH_FAILED);
    uint32_t totalLengthx = static_cast<uint32_t>(shapeSize);
    uint32_t totalLengthz = totalLengthx;
    int32_t dimNum = xShape.GetDimNum();
    const std::string rankRange = "[1, " + std::to_string(MAX_SOFTMAX_RANK) + "]";
    OP_CHECK_IF(dimNum < 1 || dimNum > MAX_SOFTMAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(dimNum), rankRange.c_str()),
                return ge::GRAPH_FAILED);
    int64_t dimAttr = DEFAULT_SOFTMAX_DIM;
    if (GetReductionDim(context, dimNum, dimAttr) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(dimAttr < 0 || dimAttr >= dimNum,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "dim", std::to_string(dimAttr),
                                                      "must be in [0, rank-1]"),
                return ge::GRAPH_FAILED);
    const int32_t dim = static_cast<int32_t>(dimAttr);
    int dimarr[MAX_SOFTMAX_RANK] = {};
    for (int i = 0; i < dimNum; i++) {
        const int64_t dimValue = xShape.GetDim(i);
        OP_CHECK_IF(dimValue <= 0 || dimValue > MAX_TILING_DIM,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x dim", std::to_string(dimValue),
                                                          "must be positive and fit int32"),
                    return ge::GRAPH_FAILED);
        dimarr[i] = static_cast<int>(dimValue);
    }
    uint32_t rows = 1;
    // 总的行数
    for (int i = 0; i < dimNum - 1; i++) {
        rows = rows * dimarr[i];
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // 第一次求和的空间大小--除开选择的维度其余的相乘
    uint32_t sumspace = totalLengthx / static_cast<uint32_t>(dimarr[dim]);
    uint32_t sumspacerows = sumspace / static_cast<uint32_t>(dimarr[dimNum - 1]);

    OP_CHECK_IF(GetWorkspaceSize(context, sumspace, typeSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // A non-last-axis reduction is represented by a contiguous outer slice
    // containing the reduction axis and all following dimensions. Keep every
    // complete outer slice on one core so the upstream 910B kernel's workspace
    // writes have exclusive ownership. Choose a divisor of the outer-slice
    // count so the existing launcher-compatible partition remains exact.
    uint32_t launchBlockNum = BLOCK_DIM;
    if (dim != dimNum - 1) {
        uint32_t outerSlices = 1;
        for (int i = 0; i < dim; ++i) {
            outerSlices *= static_cast<uint32_t>(dimarr[i]);
        }
        launchBlockNum = std::min<uint32_t>(BLOCK_DIM, outerSlices);
        while (launchBlockNum > 1 && outerSlices % launchBlockNum != 0) {
            --launchBlockNum;
        }
    }
    uint32_t big_core_num = rows % launchBlockNum;
    uint32_t small_core_num = launchBlockNum - big_core_num;
    uint32_t small_tile_length = rows / launchBlockNum;   // 小核分到的行数
    uint32_t big_tile_length = rows / launchBlockNum + 1; // 大核分到的行数

    // 核内划分
    int64_t core_tile_x1 = 1; // 对行维度进行划分
    // ub内的数据划分-- 考虑temp就是第一次循环需要求和的数量
    auto FitsUB = [&](int64_t tile_x1) -> bool {
        (void)tile_x1;
        const uint64_t rowBytes = AlignUp(static_cast<uint64_t>(dimarr[dimNum - 1]) * typeSize, BLOCK_SIZE);
        // Six double-buffered queues plus two temporary row buffers are
        // allocated by SoftmaxV2::Init.
        constexpr uint64_t UB_ROW_BUFFERS = BUFFER_NUM * 6 + 2;
        const uint64_t total = rowBytes * UB_ROW_BUFFERS;
        return total <= ubSize;
    };

    while (FitsUB(core_tile_x1) && core_tile_x1 * DOUBLE < big_tile_length) { // 调整核内分块参数以适应UB
        core_tile_x1 *= DOUBLE;                                               // 倍增
    }
    if (core_tile_x1 != 1) {    // 判断是否倍增了
        core_tile_x1 /= DOUBLE; // 溯到倍增前的结果
    }
    if (!FitsUB(core_tile_x1)) {
        return ge::GRAPH_FAILED;
    }

    uint32_t small_tile_times = small_tile_length / core_tile_x1;
    uint32_t big_tile_times = big_tile_length / core_tile_x1;
    uint32_t small_tail_num = small_tile_length % core_tile_x1;
    uint32_t big_tail_num = big_tile_length % core_tile_x1;
    if (small_tile_length == 0) {
        small_tile_times = 0;
        small_tail_num = 0;
    } else if (small_tail_num != 0) {
        small_tile_times++;
    } else {
        small_tail_num = core_tile_x1;
    }
    if (big_tail_num != 0) {
        big_tile_times++;
    } else {
        big_tail_num = core_tile_x1;
    }

    // 求和的次数
    uint32_t sumtimes = dimarr[dim];
    // 求和空间的份数
    // 如果为零 则默认为1 ，否则为之前维度的乘积，
    uint32_t partnum = 1;
    if (dim != 0) {
        for (int i = 0; i < dim; ++i) {
            partnum *= static_cast<uint32_t>(dimarr[i]);
        }
    }
    // 每次可以搬的元素个数
    // 如果为最后一个，则每次搬运一个，否则为之后所有维度的乘积
    uint32_t elenum = 1;
    if (dim == dimNum - 1) {
        elenum = 1;
    } else {
        for (int i = dim + 1; i < dimNum; i++) {
            elenum = elenum * dimarr[i];
        }
    }

    tiling->sumtimes = dim;
    tiling->small_tile_times = small_tile_times;
    tiling->big_tile_times = big_tile_times;
    tiling->small_tail_num = small_tail_num;
    tiling->big_tail_num = big_tail_num;
    tiling->totalLengthx = totalLengthx;
    tiling->totalLengthz = totalLengthz;
    tiling->big_core_num = big_core_num;
    tiling->small_core_num = small_core_num;
    tiling->small_tile_length = small_tile_length;
    tiling->big_tile_length = big_tile_length;
    tiling->core_tile_x1 = core_tile_x1;
    tiling->dimNum = dimNum;
    for (int i = 0; i < dimNum; ++i) {
        tiling->dimarr[i] = dimarr[i];
    }
    tiling->dim = dim;
    tiling->sumtimes = sumtimes;
    tiling->partnum = partnum;
    tiling->elenum = elenum;
    tiling->sumspace = sumspace;
    tiling->sumspacerows = sumspacerows;
    tiling->rows = rows;
    const ge::graphStatus scheduleStatus = context->SetScheduleMode(BATCH_MODE);
    OP_CHECK_IF(scheduleStatus != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "failed to set batch schedule mode"),
                return ge::GRAPH_FAILED);
    const ge::graphStatus blockStatus = context->SetBlockDim(launchBlockNum);
    OP_CHECK_IF(blockStatus != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "failed to set block dim"), return ge::GRAPH_FAILED);
    const ge::graphStatus keyStatus = context->SetTilingKey(0);
    OP_CHECK_IF(keyStatus != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "failed to set tiling key"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(SoftmaxV2).Tiling(SoftmaxV2TilingFunc);
} // namespace optiling
