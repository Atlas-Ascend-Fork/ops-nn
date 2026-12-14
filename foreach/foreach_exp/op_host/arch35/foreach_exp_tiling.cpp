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
 * \file foreach_exp_tiling.cpp
 * \brief tiling implementation for foreach_exp (arch35 / Ascend950)
 */

#include <algorithm>
#include <limits>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/foreach_exp_tiling_data.h"
#include "../../op_kernel/arch35/foreach_exp_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t INPUT_IDX_0 = 0;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t MIN_PER_CORE = 1024;
constexpr int32_t MAX_TENSOR_NUM = 256;
constexpr size_t MAX_DIM_NUM = 8U;
// Large-list / large-tensor fallback to the per-tensor path.
constexpr int64_t FLAT_MAX_TOTAL = 4 * 1024 * 1024;
constexpr int64_t LEGACY_MIN_TENSOR_ELEMS = 64 * 1024;
constexpr int64_t SIMT_THREAD_NUM = static_cast<int64_t>(FOREACH_EXP_SIMT_THREAD_NUM);

struct ForeachExpCompileInfo {};

static bool IsSupportedInputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 || dtype == ge::DT_INT16 ||
           dtype == ge::DT_INT8 || dtype == ge::DT_UINT8;
}

static ge::DataType GetExpectedOutputDtype(ge::DataType inputDtype)
{
    if (inputDtype == ge::DT_INT16 || inputDtype == ge::DT_INT8 || inputDtype == ge::DT_UINT8) {
        return ge::DT_FLOAT;
    }
    return inputDtype;
}

static ge::graphStatus ValidateForeachExp(gert::TilingContext* context)
{
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto instanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, instanceInfoPtr);
    uint64_t tensorNum = instanceInfoPtr->GetInstanceNum();
    // Check that x has at most 256 tensors; an empty list is allowed.
    OP_CHECK_IF(tensorNum > static_cast<uint64_t>(MAX_TENSOR_NUM),
                OP_LOGE_FOR_INVALID_TENSORNUM(context->GetNodeName(), "x", static_cast<int64_t>(tensorNum),
                                              ("within the range [0, " + std::to_string(MAX_TENSOR_NUM) + "]").c_str()),
                return ge::GRAPH_FAILED);
    // Check that x and y have the same number of tensors.
    OP_CHECK_IF(context->GetComputeNodeOutputNum() != tensorNum,
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    context->GetNodeName(), "x and y",
                    (std::to_string(tensorNum) + " and " + std::to_string(context->GetComputeNodeOutputNum())).c_str(),
                    "The tensor nums in {x, y} must be the same"),
                return ge::GRAPH_FAILED);

    ge::DataType listDtype = ge::DT_UNDEFINED;
    int64_t totalElements = 0;
    for (uint64_t i = 0; i < tensorNum; i++) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, i);
        auto inputShape = context->GetDynamicInputShape(INPUT_IDX_0, i);
        // Check that the desc and shape of x are not null.
        OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context, "Missing compile-time descriptor for x[%lu].", i),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(inputShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), "x[" + std::to_string(i) + "] shape"),
                    return ge::GRAPH_FAILED);

        ge::DataType inputDtype = inputDesc->GetDataType();
        // Check that the dtype of x is supported.
        OP_CHECK_IF(!IsSupportedInputDtype(inputDtype),
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                              ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
                                              "FP32, FP16, BF16, INT16, INT8 or UINT8"),
                    return ge::GRAPH_FAILED);
        if (listDtype == ge::DT_UNDEFINED) {
            listDtype = inputDtype;
        } else {
            // Check that all tensors in x share the same dtype.
            OP_CHECK_IF(inputDtype != listDtype,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            context->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
                            ("The dtypes of all tensors in the tensor list must be the same. "
                             "Currently, the dtype of the " +
                             std::to_string(i) + "th tensor is inconsistent with that (" +
                             ge::TypeUtils::DataTypeToSerialString(listDtype) + ") of other tensors")
                                .c_str()),
                        return ge::GRAPH_FAILED);
        }

        const gert::Shape& inputStorageShape = inputShape->GetStorageShape();
        // Check that the number of dims of x does not exceed 8.
        OP_CHECK_IF(inputStorageShape.GetDimNum() > MAX_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(inputStorageShape.GetDimNum()).c_str(),
                        ("The shape dim of the " + std::to_string(i) +
                         "th tensor in the tensor list should be less than or equal to " + std::to_string(MAX_DIM_NUM))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        int64_t dataCount = inputStorageShape.GetShapeSize();
        // Check that the element count of x is non-negative and the total does not overflow.
        OP_CHECK_IF(dataCount < 0 || totalElements > std::numeric_limits<int64_t>::max() - dataCount,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(dataCount).c_str(),
                        ("The shape size of the " + std::to_string(i) +
                         "th tensor in the tensor list must be 0 or a positive number, and the total element "
                         "count of the tensor list must not overflow")
                            .c_str()),
                    return ge::GRAPH_FAILED);
        totalElements += dataCount;

        auto outputDesc = context->GetOutputDesc(i);
        auto outputShape = context->GetOutputShape(i);
        // Check that the desc and shape of y are not null.
        OP_CHECK_IF(outputDesc == nullptr, OP_LOGE(context, "Missing compile-time descriptor for y[%lu].", i),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(outputShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), "y[" + std::to_string(i) + "] shape"),
                    return ge::GRAPH_FAILED);
        ge::DataType expectedOutputDtype = GetExpectedOutputDtype(listDtype);
        // Check that the dtype of y follows the pairing rule (INT16/INT8/UINT8 input maps to FP32).
        OP_CHECK_IF(
            outputDesc->GetDataType() != expectedOutputDtype,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), "y", ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str(),
                ("The dtype of y must be " + ge::TypeUtils::DataTypeToSerialString(expectedOutputDtype) +
                 " when the dtype of x is " + ge::TypeUtils::DataTypeToSerialString(listDtype))
                    .c_str()),
            return ge::GRAPH_FAILED);
        const gert::Shape& outputStorageShape = outputShape->GetStorageShape();
        // Check that the number of dims of y does not exceed 8.
        OP_CHECK_IF(outputStorageShape.GetDimNum() > MAX_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "y", std::to_string(outputStorageShape.GetDimNum()).c_str(),
                        ("The shape dim of the " + std::to_string(i) +
                         "th tensor in tensor list y must be less than or equal to " + std::to_string(MAX_DIM_NUM))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        // Check that the shape of y is identical to that of x at the same position.
        OP_CHECK_IF(outputStorageShape != inputStorageShape,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "y", Ops::Base::ToString(outputStorageShape).c_str(),
                        ("The shape of the tensor y[" + std::to_string(i) +
                         "]:" + Ops::Base::ToString(outputStorageShape) + " must be same as that of the tensor x[" +
                         std::to_string(i) + "]:" + Ops::Base::ToString(inputStorageShape))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "Expected a positive AIV core count, but got 0."),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "Expected a positive UB capacity, but got 0 bytes."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachExpTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachExp(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize;
    int64_t coreNum;
    const auto platformStatus = GetPlatformInfo(context, ubSize, coreNum);
    if (platformStatus != ge::GRAPH_SUCCESS) {
        return platformStatus;
    }

    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto idxInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxInstanceInfoPtr);
    uint64_t tensorNum = idxInstanceInfoPtr->GetInstanceNum();

    ge::DataType dataType = ge::DT_UNDEFINED;
    if (tensorNum > 0) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, 0);
        OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context, "Missing compile-time descriptor for x[0]."),
                    return ge::GRAPH_FAILED);
        dataType = inputDesc->GetDataType();
    }

    ForeachExpTilingData* tiling = context->GetTilingData<ForeachExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ForeachExpTilingData), 0, sizeof(ForeachExpTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->header.tensorCount = static_cast<int32_t>(tensorNum);
    int64_t totalElements = 0;
    int64_t maxTensorElements = 0;

    for (uint64_t i = 0; i < tensorNum; i++) {
        auto shapePtr = context->GetDynamicInputShape(INPUT_IDX_0, i);
        OP_CHECK_IF(shapePtr == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "inputShape",
                                                             std::string("The input shape at tensor index ") +
                                                                 std::to_string(i) +
                                                                 " is unavailable; check Tiling context metadata"),
                    return ge::GRAPH_FAILED);
        auto storageShape = shapePtr->GetStorageShape();
        int64_t numel = storageShape.GetShapeSize();
        totalElements += numel;
        maxTensorElements = std::max(maxTensorElements, numel);
        tiling->prefix[i + 1] = totalElements;
    }
    tiling->header.totalElements = totalElements;
    tiling->header.useLegacy = (totalElements > FLAT_MAX_TOTAL || maxTensorElements >= LEGACY_MIN_TENSOR_ELEMS) ? 1 : 0;

    if (totalElements == 0) {
        tiling->header.needCoreNum = 1;
        context->SetBlockDim(1);
    } else {
        int64_t needCoreNum = std::min(coreNum, Ops::Base::CeilDiv(totalElements, MIN_PER_CORE));
        tiling->header.needCoreNum = static_cast<int32_t>(needCoreNum);
        context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    }
    // Tensor-dense lists (tensorCount >= needCoreNum) map tensors to thread groups directly, so the
    // kernel skips both the per-block prefix scan and the per-thread prefix binary search. It is only
    // enabled when the busiest thread handles no more elements than the flat-slice path would give it
    // (+1 for rounding), so a skewed list with one large tensor never gets slower than flat.
    tiling->header.useTensorOwned = 0;
    const int64_t needCoreNum = tiling->header.needCoreNum;
    if (tiling->header.useLegacy == 0 && tiling->header.tensorCount >= needCoreNum) {
        const int64_t tensorsPerBlock = Ops::Base::CeilDiv(static_cast<int64_t>(tiling->header.tensorCount),
                                                           needCoreNum);
        const int64_t threadsPerTensor = SIMT_THREAD_NUM / tensorsPerBlock;
        const int64_t sliceElemsPerCore = Ops::Base::CeilDiv(totalElements, needCoreNum);
        const int64_t flatElemsPerThread = Ops::Base::CeilDiv(sliceElemsPerCore, SIMT_THREAD_NUM);
        tiling->header.useTensorOwned = (Ops::Base::CeilDiv(maxTensorElements, threadsPerTensor) <=
                                         flatElemsPerThread + 1) ?
                                            1 :
                                            0;
    }

    OP_LOGI(context,
            "tiling: tensorNum=%lu, totalElements=%ld, maxTensorElements=%ld, useLegacy=%d, useTensorOwned=%d, "
            "blockDim=%d",
            tensorNum, totalElements, maxTensorElements, tiling->header.useLegacy, tiling->header.useTensorOwned,
            tiling->header.needCoreNum);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));

    // The route is part of the tiling key so that each kernel variant copies the tiling data
    // exactly once: the tensor-owned variant only needs the header, the legacy / flat variant
    // needs the full struct.
    const uint32_t route = (tiling->header.useTensorOwned != 0) ? FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED :
                                                                  FOREACH_EXP_TPL_ROUTE_FULL;
    uint64_t tilingKey = 0;
    if (tensorNum == 0) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT, route);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT, route);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT16, route);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_BF16, route);
    } else if (dataType == ge::DT_INT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_INT16, route);
    } else if (dataType == ge::DT_INT8) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_INT8, route);
    } else if (dataType == ge::DT_UINT8) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_UINT8, route);
    } else {
        OP_LOGE(context, "No tiling key for validated x dtype %s.",
                ge::TypeUtils::DataTypeToSerialString(dataType).c_str());
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForForeachExp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachExp).Tiling(ForeachExpTilingFunc).TilingParse<ForeachExpCompileInfo>(TilingParseForForeachExp);

} // namespace optiling
