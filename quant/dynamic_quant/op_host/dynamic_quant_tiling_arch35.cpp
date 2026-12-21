/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file dynamic_quant_tiling_arch35.cpp
 * \brief
 */
#include "dynamic_quant_tiling_arch35.h"

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "platform/platform_infos_def.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "quant/dynamic_quant/op_kernel/arch35/dynamic_quant_struct.h"
#include "quant/dynamic_quant/op_kernel/arch35/dynamic_quant_arch35_tilingdata.h"

using namespace ge;
using namespace AscendC;
using namespace DynamicQuantOp;

namespace optiling {
constexpr uint32_t OUTPUT_NUM_DYNAMIC_QUANT_V2 = 3;
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t SMOOTH_INDEX = 1;
constexpr uint32_t GROUP_INDEX = 2;
constexpr uint32_t DST_TYPE_ATTR_INDEX = 0;
constexpr uint32_t IS_SYMMETRICAL_ATTR_INDEX = 1;
constexpr uint32_t QUANT_MODE_ATTR_INDEX = 2;
constexpr uint32_t DST_TYPE_MAX_ATTR_INDEX = 3;
constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t SCALE_INDEX = 1;
constexpr uint32_t OFFSET_INDEX = 2;
constexpr uint32_t ONE = 1;
constexpr uint32_t DOUBLE = 2;
constexpr uint32_t FOURBLE = 4;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16777216;
constexpr uint32_t COMPARE_INT = 255;
constexpr uint32_t RESERVED_LENGTH = 1024;
constexpr uint32_t MAX_EXPERT_NUM = 1024;
constexpr uint32_t MOE_SMOOTH_NUM = 2;
constexpr int64_t TILING_KEY_EMPTY_TENSOR = 999;
constexpr int64_t EVEN_FACTOR = 2;
constexpr uint32_t FLOAT_NUM_ONE_RPT = 128;
constexpr uint32_t ASYMMETRICAL = 2;
constexpr uint32_t USE_BUFFER_NUM = 2;
constexpr uint32_t SUM_INPUT_OUTPUT_NUM = 2;
// optional B16 smooth is 2 bytes
constexpr uint64_t SMOOTH_BYTES_SIZE = 2;
// B16 x is 2 bytes, B8/B4 y is 1 bytes, B32 scale is 4 bytes
constexpr uint64_t REQUIRED_BYTES_SIZE = 7;
// offset B32 offset is 4 bytes
constexpr uint64_t OFFSET_BYTES_SIZE = 4;
// double buffer offset B32 offset is 4 bytes
constexpr uint64_t DB_OFFSET_BYTES_SIZE = 8;
// double buffer optional B16 smooth is 4 bytes
constexpr uint64_t DB_SMOOTH_BYTES_SIZE = 4;
// double buffer B16 x, B8/B4 y, B32 scale are 14 bytes
constexpr uint64_t DB_REQUIRED_BYTES_SIZE = 14;
static map<const ge::DataType, const uint32_t> g_dTypeLen = {{ge::DT_INT32, 4}, {ge::DT_INT64, 8}};

// perchannel constants
// each element is 2 byte, so n base size is 128 elements for one register.
constexpr uint32_t SPLIT_M_SCHEDULE_MODE = 1;
constexpr uint32_t PER_CHANNEL_EXCLUDE_DIM = 2;
constexpr uint32_t PER_CHANNEL_N_BASE_SIZE = 64;
// perchannel UB 预留倍数（scale/offset/col_max/col_min 等 float buffer 的预留空间系数）
constexpr uint32_t PER_CHANNEL_RESERVED_FACTOR = 8;
// perchannel float buffer 数量：col_max、col_min、scale、offset
constexpr uint32_t PER_CHANNEL_FLOAT_BUF_NUM = 4;
// perchannel 模板择优阈值：split_m 核利用率需比 recompute 高出该幅度才切换，
// 避免在两者接近时引入 split_m 的额外 SyncAll 与 workspace 开销
constexpr double PER_CHANNEL_UTIL_MARGIN = 0.1;
// row 对齐到 16 字节
constexpr uint32_t ROW_ALIGN_SIZE = 16;
// 输出 row 对齐到 32 字节，INT4 输出对齐到 64 字节
constexpr uint32_t OUTPUT_ROW_ALIGN_SIZE = 32;
constexpr uint32_t OUTPUT_ROW_ALIGN_SIZE_INT4 = 64;
// pertoken 开 double buffer 时 scale/offset 两个队列的 UB 上界：
// 2 buffer * align8(multiRowNum <= 255) 个 float * 4 字节 * 2 个队列
constexpr uint64_t PT_DB_CONST_BYTES = 4096;
// pertoken 开 double buffer 时额外预留：该路径会把 UB 用到接近上限，需覆盖各队列 32 字节对齐
// 和框架开销（原有分支估算保守，实际占用远低于上限，RESERVED_LENGTH 未被真正压满）
constexpr uint64_t PT_DB_RESERVED_BYTES = 2048;
// UB 队列平滑 buffer 系数
constexpr uint32_t SMOOTH_QUEUE_FACTOR = 2;
// UB 队列主 buffer 系数
constexpr uint32_t MAIN_QUEUE_FACTOR = 4;
// INT4 偶数对齐位掩码
constexpr uint32_t EVEN_ALIGN_MASK = 1;
// batch mode 调度模式
constexpr uint32_t BATCH_SCHEDULE_MODE = 1;
constexpr int64_t REDUCE_SCALAR_QUEUE_BYTES = 256;

static int64_t GetReduceUbBytes(int64_t elements, int64_t vectorBytes, bool isSymmetrical)
{
    const int64_t inputBytes = elements * static_cast<int64_t>(sizeof(float));
    const int64_t alignedBytes = (inputBytes + vectorBytes - 1) / vectorBytes * vectorBytes;
    // Per buffer: scale output and partial write, or six scalar queues for max/min and offset.
    return isSymmetrical ? 2 * REDUCE_SCALAR_QUEUE_BYTES + alignedBytes :
                           6 * REDUCE_SCALAR_QUEUE_BYTES + 2 * alignedBytes;
}

constexpr float HIFLOAT8_MAX_VALUE = 32768.0;
constexpr float FLT_EPSILON = 1e-6f;

template <uint32_t base, typename T = uint32_t>
auto AlignUp(T a) -> T
{
    return (a + base - 1) / base * base;
}

// 计算任务块分配到 vectorCoreNum 个核时的核利用率。
// 块数能被核数整除时利用率最高（100%），否则关键核要多处理一块，其余核空等。
// 例如 64 块分到 56 核：8 核做 2 块、48 核做 1 块，利用率 = 64 / (56 * 2) = 57.1%。
static double CalcCoreUtilization(int64_t totalBlocks, int64_t coreNum)
{
    if (totalBlocks <= 0 || coreNum <= 0) {
        return 0.0;
    }
    int64_t blocksPerCore = Ops::Base::CeilDiv(totalBlocks, coreNum);
    return static_cast<double>(totalBlocks) / static_cast<double>(coreNum * blocksPerCore);
}

void DynamicQuantRegbaseTiling::SetTilingKey(gert::TilingContext* context) const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint32_t>(useDb), quantMode_, static_cast<uint32_t>(hasSmooth),
                                            static_cast<uint32_t>(isSymmetrical_));
    OP_LOGD(context, "regbase tilingKey is %lu", tilingKey);
    context->SetTilingKey(tilingKey);
}
ge::graphStatus DynamicQuantRegbaseTiling::CheckOpDim(const gert::StorageShape* shape1,
                                                      const gert::StorageShape* shape2, int64_t shape1Dim,
                                                      int64_t shape2Dim) const
{
    // 检查两个Tensor的shape是否一样
    if (shape1Dim != shape2Dim) {
        return ge::GRAPH_FAILED;
    }

    for (int64_t i = 0; i < shape1Dim; i++) {
        if (shape1->GetStorageShape().GetDim(i) != shape2->GetStorageShape().GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 检查输入的shape是否符合要求，设置groupNum
ge::graphStatus DynamicQuantRegbaseTiling::CheckOpInputShape(const gert::TilingContext* context)
{
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    size_t xSizeNum = xShape->GetStorageShape().GetShapeSize();
    isEmptyTensor = (xSizeNum == 0UL);

    if (xDimNum <= 1UL) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDimNum),
                                                 "The shape dim of x must be greater than or equal to 2");
        return ge::GRAPH_FAILED;
    }
    int64_t xDimLast = xShape->GetStorageShape().GetDim(xDimNum - 1);
    int64_t xDimSecendToLast = xShape->GetStorageShape().GetDim(xDimNum - PER_CHANNEL_EXCLUDE_DIM);
    OP_CHECK_IF((!isEmptyTensor && xDimLast > static_cast<int64_t>(UINT32_MAX)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDimLast),
                                                      "The last dim of x must be less than or equal to UINT32_MAX"),
                return ge::GRAPH_FAILED);

    if (yDtype == ge::DT_INT4) {
        OP_CHECK_IF((xDimLast % EVEN_FACTOR),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "x", Ops::Base::ToString(xShape->GetStorageShape()),
                        "When the yDtype is DT_INT4, the tail axis of x must be an even number"),
                    return ge::GRAPH_FAILED);
    }

    auto smoothShape = context->GetOptionalInputShape(SMOOTH_INDEX);
    if (smoothShape != nullptr) {
        auto groupShape = context->GetOptionalInputShape(GROUP_INDEX);
        if (groupShape != nullptr) {
            groupNum = groupShape->GetStorageShape().GetDim(groupShape->GetStorageShape().GetDimNum() - 1);
            OP_CHECK_IF(
                (groupNum <= 0 || groupNum > MAX_EXPERT_NUM),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "group_index", std::to_string(groupNum),
                                                      "The value of group_index must be within the range [1, 1024]"),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                (groupNum > 0 && isPerChannel_),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "groupNum", std::to_string(groupNum),
                    "The value of groupNum must be less than or equal to 0 when the quantization mode is perchannel"),
                return ge::GRAPH_FAILED);
        }

        size_t smoothDimNum = smoothShape->GetStorageShape().GetDimNum();
        // 针对moe场景下的校验
        if (groupNum >= 1) {
            OP_CHECK_IF((smoothDimNum != MOE_SMOOTH_NUM),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            context->GetNodeName(), "smooth_scales", std::to_string(smoothDimNum),
                            "When groupNum is more than 0, the shape dim of smooth_scales must be equal to 2"),
                        return ge::GRAPH_FAILED);
            int64_t smoothDimFirst = smoothShape->GetStorageShape().GetDim(0);
            if (groupNum != smoothDimFirst) {
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "smooth_scales, group_index",
                    std::to_string(smoothDimFirst) + ", " + std::to_string(groupNum),
                    "The value of smooth_scales first dim and group_num must be the same");
                return ge::GRAPH_FAILED;
            }
        } else {
            if (smoothDimNum != 1UL) {
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "smooth_scales",
                                                         std::to_string(smoothDimNum),
                                                         "The shape dim of smooth_scales must be 1");
                return ge::GRAPH_FAILED;
            }
        }
        int64_t smoothDimLast = smoothShape->GetStorageShape().GetDim(smoothDimNum - 1);
        if (!isPerChannel_ && xDimLast != smoothDimLast) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "x, smooth_scales",
                std::to_string(xDimLast) + ", " + std::to_string(smoothDimLast),
                "The shapes of x and smooth_scales on the last dim must be the same");
            return ge::GRAPH_FAILED;
        }
        if (isPerChannel_ && xDimSecendToLast != smoothDimLast) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "x, smooth_scales",
                std::to_string(xDimSecendToLast) + ", " + std::to_string(smoothDimLast),
                "[-2] dim of x must be equal to [-1] dim of smooth_scales when quant_mode is perchannel");
            return ge::GRAPH_FAILED;
        }
        hasSmooth = true;
    }
    return ge::GRAPH_SUCCESS;
}

// 检查输出shape
ge::graphStatus DynamicQuantRegbaseTiling::CheckOpOutputShape(const gert::TilingContext* context) const
{
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    auto yShape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    size_t yDimNum = yShape->GetStorageShape().GetDimNum();
    // 检查x和y
    OP_CHECK_IF((CheckOpDim(xShape, yShape, xDimNum, yDimNum) != ge::GRAPH_SUCCESS),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x, y",
                                                       Ops::Base::ToString(xShape->GetStorageShape()) + ", " +
                                                           Ops::Base::ToString(yShape->GetStorageShape()),
                                                       "The shapes of x and y must be the same"),
                return ge::GRAPH_FAILED);

    // 检查x和scale
    auto scaleShape = context->GetOutputShape(SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    size_t scaleDimNum = scaleShape->GetStorageShape().GetDimNum();

    if (quantMode_ == TPL_PER_TENSOR_FULL_LOAD) {
        OP_CHECK_IF(scaleDimNum != 1 || scaleShape->GetStorageShape().GetDim(0) != 1,
                    OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), "scale",
                                              Ops::Base::ToString(scaleShape->GetStorageShape()), "[1]"),
                    return ge::GRAPH_FAILED);
    } else if (isPerChannel_) {
        // check batch dims
        OP_CHECK_IF(
            (CheckOpDim(xShape, scaleShape, xDimNum - PER_CHANNEL_EXCLUDE_DIM, scaleDimNum - 1) != ge::GRAPH_SUCCESS),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "scale, x",
                                                   Ops::Base::ToString(scaleShape->GetStorageShape()) + ", " +
                                                       Ops::Base::ToString(xShape->GetStorageShape()),
                                                   "The shapes of scale excluding the last dim and the shape of x "
                                                   "excluding the last two dims must be the same"),
            return ge::GRAPH_FAILED);
        // check last dim
        OP_CHECK_IF(
            (xShape->GetStorageShape().GetDim(xDimNum - 1) != scaleShape->GetStorageShape().GetDim(scaleDimNum - 1)),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "scale, x",
                std::to_string(scaleShape->GetStorageShape().GetDim(scaleDimNum - 1)) + ", " +
                    std::to_string(xShape->GetStorageShape().GetDim(xDimNum - 1)),
                "Shape[-1] of scale must be equal to Shape[-1] of x"),
            return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(
            (CheckOpDim(xShape, scaleShape, xDimNum - 1, scaleDimNum) != ge::GRAPH_SUCCESS),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "scale, x",
                                                   Ops::Base::ToString(scaleShape->GetStorageShape()) + ", " +
                                                       Ops::Base::ToString(xShape->GetStorageShape()),
                                                   "The shapes of scale and x excluding the last dim must be the same"),
            return ge::GRAPH_FAILED);
    }

    // 检查scale和offset
    if (context->GetComputeNodeOutputNum() == OUTPUT_NUM_DYNAMIC_QUANT_V2) {
        auto offsetShape = context->GetOutputShape(OFFSET_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, offsetShape);
        OPS_ERR_IF(scaleShape->GetStorageShape() != offsetShape->GetStorageShape(),
                   OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "scale, offset",
                                                          Shape2String(scaleShape->GetStorageShape()) + ", " +
                                                              Shape2String(offsetShape->GetStorageShape()),
                                                          "The shapes of scale and offset must be the same"),
                   return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

// 检查算子全部变量的shape
ge::graphStatus DynamicQuantRegbaseTiling::CheckOpShape(const gert::TilingContext* context)
{
    OP_CHECK_IF((CheckOpInputShape(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "input shape check failed!"), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckOpOutputShape(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "output shape check failed!"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 检查输出的数据类型
ge::graphStatus DynamicQuantRegbaseTiling::CheckOutputDtype(const gert::TilingContext* context)
{
    auto yDesc = context->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    yDtype = yDesc->GetDataType();
    std::vector<ge::DataType> ySupportDtype = {ge::DT_INT8, ge::DT_INT4, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2,
                                               ge::DT_HIFLOAT8};
    if (std::find(ySupportDtype.begin(), ySupportDtype.end(), yDtype) == ySupportDtype.end()) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "y",
                                  ge::TypeUtils::DataTypeToSerialString(static_cast<ge::DataType>(yDtype)),
                                  "DT_INT8, DT_INT4, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_HIFLOAT8");
        return ge::GRAPH_FAILED;
    }

    auto scaleDesc = context->GetOutputDesc(SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleDesc);
    auto scaleDtype = scaleDesc->GetDataType();
    if (scaleDtype != ge::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "scale", ge::TypeUtils::DataTypeToSerialString(scaleDtype),
                                  "DT_FLOAT");
        return ge::GRAPH_FAILED;
    }

    if (context->GetComputeNodeOutputNum() == OUTPUT_NUM_DYNAMIC_QUANT_V2) {
        auto offsetDesc = context->GetOutputDesc(OFFSET_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, offsetDesc);
        auto offsetDtype = scaleDesc->GetDataType();
        if (offsetDtype != ge::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "offset",
                                      ge::TypeUtils::DataTypeToSerialString(offsetDtype), "DT_FLOAT");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 检查输入的数据类型
ge::graphStatus DynamicQuantRegbaseTiling::CheckInputDtype(const gert::TilingContext* context)
{
    auto xDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    auto xDtype = xDesc->GetDataType();
    if (xDtype != ge::DataType::DT_FLOAT16 && xDtype != ge::DataType::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype),
                                  "DT_FLOAT16, DT_BF16");
        return ge::GRAPH_FAILED;
    }

    auto smoothDesc = context->GetOptionalInputDesc(SMOOTH_INDEX);
    if (smoothDesc != nullptr) {
        auto smoothDtype = smoothDesc->GetDataType();
        if (smoothDtype != ge::DataType::DT_FLOAT16 && smoothDtype != ge::DataType::DT_BF16) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "smooth_scale",
                                      ge::TypeUtils::DataTypeToSerialString(smoothDtype), "DT_FLOAT16, DT_BF16");
            return ge::GRAPH_FAILED;
        }
        if (xDtype != smoothDtype) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x, smooth_scales",
                                                   ge::TypeUtils::DataTypeToSerialString(xDtype) + ", " +
                                                       ge::TypeUtils::DataTypeToSerialString(smoothDtype),
                                                   "The dtype of x must be the same as the dtype of smooth_scales");
            return ge::GRAPH_FAILED;
        }
        auto groupDesc = context->GetOptionalInputDesc(GROUP_INDEX);
        if (groupDesc != nullptr) {
            auto groupDtype = groupDesc->GetDataType();
            if (groupDtype != ge::DataType::DT_INT32) {
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "group_index",
                                          ge::TypeUtils::DataTypeToSerialString(groupDtype), "DT_INT32");
                return ge::GRAPH_FAILED;
            }
            groupDtypeSize = g_dTypeLen[groupDtype];
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 检查attr是否符合要求
ge::graphStatus DynamicQuantRegbaseTiling::CheckAttrs(const gert::TilingContext* context)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int32_t* dstTypePtr = attrs->GetAttrPointer<int32_t>(DST_TYPE_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstTypePtr);
    int32_t dstType = *dstTypePtr;
    if (dstType != yDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "dst_type, y",
            ge::TypeUtils::DataTypeToSerialString(static_cast<ge::DataType>(dstType)) + ", " +
                ge::TypeUtils::DataTypeToSerialString(static_cast<ge::DataType>(yDtype)),
            "The dtypes of dst_type and y must be the same");
        return ge::GRAPH_FAILED;
    }

    // check dynamicquantv2 attr
    if (context->GetComputeNodeOutputNum() == OUTPUT_NUM_DYNAMIC_QUANT_V2) {
        // get and check quant mode
        const char* quantModeAttr = attrs->GetAttrPointer<char>(QUANT_MODE_ATTR_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, quantModeAttr);

        // 获取dstTypeMax的值
        const float* dstTypeMaxAttr = attrs->GetAttrPointer<float>(DST_TYPE_MAX_ATTR_INDEX);
        dstTypeMax = (dstTypeMaxAttr != nullptr) ? *dstTypeMaxAttr : 0.0f;

        // Negated range check also rejects NaN.
        if (!(dstTypeMax >= 0.0f && dstTypeMax <= HIFLOAT8_MAX_VALUE)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "dst_type_max", std::to_string(dstTypeMax),
                                                  "The value of dst_type_max must be within the range [0, 32768]");
            return ge::GRAPH_FAILED;
        }

        if (std::fabs(dstTypeMax) < FLT_EPSILON) {
            dstTypeMax = HIFLOAT8_MAX_VALUE;
        }

        std::string quantModeStr = quantModeAttr;
        if (quantModeStr == "pertoken") {
            quantMode_ = TPL_COMMON_FULL_LOAD;
        } else if (quantModeStr == "pertensor") {
            quantMode_ = TPL_PER_TENSOR_FULL_LOAD;
        } else if (quantModeStr == "perchannel") {
            // quantMode_ will be computed later
            isPerChannel_ = true;
        } else {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "quant_mode", quantModeStr,
                                                  "The value of quant_mode must be pertoken, pertensor or perchannel");
            return ge::GRAPH_FAILED;
        }

        // get and check is_symmetrical
        const bool* isSymmetricalAttr = attrs->GetAttrPointer<bool>(IS_SYMMETRICAL_ATTR_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, isSymmetricalAttr);
        isSymmetrical_ = isSymmetricalAttr == nullptr ? false : *isSymmetricalAttr;
    }

    return ge::GRAPH_SUCCESS;
}

// 检查所有变量是否符合要求
ge::graphStatus DynamicQuantRegbaseTiling::CheckOpParams(const gert::TilingContext* context)
{
    OP_CHECK_IF((CheckInputDtype(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "x or smooth_scales dtype is invalid."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckOutputDtype(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "op output dtype is invalid."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckAttrs(context) != ge::GRAPH_SUCCESS), OP_LOGE_WITHOUT_REPORT(context, "op attrs are invalid."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckOpShape(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "input or output shape is invalid."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 重置大shape变量
void DynamicQuantRegbaseTiling::ResetLargeTilingParams()
{
    useDb = false;
    isEmptyTensor = false;
    innerLoopEle = 0UL;
    innerLoopTimes = 0UL;
    innerLoopTail = 0UL;
    groupNum = 0UL;
    groupDtypeSize = 0UL;
    hasSmooth = false;
    quantMode_ = 0UL;
    dstTypeMax = HIFLOAT8_MAX_VALUE;
    isPerChannel_ = false;

    mLen = 0;
    nLen = 0;
    totalBatchLen = 0;
    nBlockSize = 1;
    nBlockNum = 1;
    mBlockSize = 0;
    mBlockNum = 1;
    totalBlockNum = 0;
    blockPerHead = 0;
    blockPerTail = 0;
    nBaseLoopNum = 1;
    batchBlockSize = 1;
    batchTailBlockSize = 1;
    batchBlockNum = 1;
}

// 打印tiling参数
void DynamicQuantRegbaseTiling::PrintTilingData(gert::TilingContext* context) const
{
    DynamicQuantTilingDataArch35* tilingDataPtr = context->GetTilingData<DynamicQuantTilingDataArch35>();
    OP_LOGD(context,
            "tilingData is coreNum:%ld, rowLen:%ld, headCoreNum:%ld, rowPerHeadCore:%ld, "
            "rowPerTailCore:%ld, multiRowNumHeadCore:%ld, multiRowNumTailCore:%ld, "
            "innerLoopEle:%ld, innerLoopTimes:%ld, innerLoopTail:%ld, groupNum:%ld, hasSmooth:%ld, dstTypeMax:%f",
            tilingDataPtr->coreNum, tilingDataPtr->rowLen, tilingDataPtr->headCoreNum, tilingDataPtr->rowPerHeadCore,
            tilingDataPtr->rowPerTailCore, tilingDataPtr->multiRowNumHeadCore, tilingDataPtr->multiRowNumTailCore,
            tilingDataPtr->innerLoopEle, tilingDataPtr->innerLoopTimes, tilingDataPtr->innerLoopTail,
            tilingDataPtr->groupNum, tilingDataPtr->hasSmooth, tilingDataPtr->dstTypeMax);
}

// 赋值tiling参数
void DynamicQuantRegbaseTiling::SetTilingData(gert::TilingContext* context) const
{
    SetTilingKey(context);
    DynamicQuantTilingDataArch35* tilingDataPtr = context->GetTilingData<DynamicQuantTilingDataArch35>();
    tilingDataPtr->coreNum = coreNum;
    tilingDataPtr->rowLen = rowLen;
    tilingDataPtr->headCoreNum = headCoreNum;
    tilingDataPtr->rowPerHeadCore = rowPerHeadCore;
    tilingDataPtr->rowPerTailCore = rowPerTailCore;
    tilingDataPtr->multiRowNumHeadCore = multiRowNumHeadCore;
    tilingDataPtr->multiRowNumTailCore = multiRowNumTailCore;
    tilingDataPtr->innerLoopEle = innerLoopEle;
    tilingDataPtr->innerLoopTimes = innerLoopTimes;
    tilingDataPtr->innerLoopTail = innerLoopTail;
    tilingDataPtr->groupNum = groupNum;
    tilingDataPtr->hasSmooth = hasSmooth ? 1L : 0L;
    tilingDataPtr->dstTypeMax = dstTypeMax;
}

// 处理空Tensor的tiling
ge::graphStatus DynamicQuantRegbaseTiling::DoEmptyTensorTiling(gert::TilingContext* context) const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(0U, TPL_EMPTY_TENSOR, 0U, 0U);
    OP_LOGD(context, "DoEmptyTensorTiling, the last dim must be 0, tilingKey is %lu", tilingKey);
    context->SetTilingKey(tilingKey);

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workSpaces);
    workSpaces[0] = SYS_WORKSPACE_SIZE;
    context->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}

// 设置rowLen为x的最后一维
// 设置headCoreNum，headCore的数量
// 设置rowPerHeadCore、rowPerTailCore，每个核处理的row数量，如果有tailCore的话，headCore处理的row比tailCore多一个
// 设置coreNum,最红使用的核数
void DynamicQuantRegbaseTiling::CalculateCoreNum(const gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    rowLen = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1);
    // 获取输入x的维度x-1
    size_t dimNum = xShape->GetStorageShape().GetDimNum() - 1;
    int64_t tempHeadCoreNum = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(dimNum); i++) {
        tempHeadCoreNum *= xShape->GetStorageShape().GetDim(i);
    }
    // 设置rowNum为x除了最后一维以外所有维度的乘积
    rowNum = tempHeadCoreNum;
    headCoreNum = rowNum % vectorCoreNum;
    rowPerHeadCore = (rowNum + vectorCoreNum - 1) / vectorCoreNum;
    rowPerTailCore = rowNum / vectorCoreNum;
    coreNum = std::max<int64_t>(std::min<int64_t>(vectorCoreNum, rowNum), ONE);
}

// 设置useDb，打开DB的情况
// 设置quantMode_
// 对于大shape设置innerLoopEle、innerLoopTimes、innerLoopTail、multiRowNumHeadCore、multiRowNumTailCore
// 对于全载场景，设置multiRowNumHeadCore、multiRowNumTailCore，每次UB搬运处理的row数量
ge::graphStatus DynamicQuantRegbaseTiling::CalculateTilingData(gert::TilingContext* context)
{
    // 每个row的元素数量对齐16
    int64_t alignedRowLen = AlignUp<ROW_ALIGN_SIZE>(rowLen);
    int64_t maxUseUbSize = ubSize - RESERVED_LENGTH;
    int64_t smoothBuffer = (hasSmooth ? 1UL : 0UL);
    int64_t offsetBuffer = 1UL;
    // pertoken：非 pertensor、非 MOE，perchannel 在上层已分流到 CalculateTilingDataForPerChannel
    // 必须在 quantMode_ 被改写前取值
    const bool isPerToken = (quantMode_ == TPL_COMMON_FULL_LOAD && groupNum == 0);
    const bool isPerTensor = (quantMode_ == TPL_PER_TENSOR_FULL_LOAD);

    int64_t calcSize = alignedRowLen *
                       (smoothBuffer * SMOOTH_BYTES_SIZE + REQUIRED_BYTES_SIZE + offsetBuffer * OFFSET_BYTES_SIZE);
    // 如果开double buffer的话，buffer一次处理的数量会有变化
    int64_t calcDbSize = alignedRowLen * (smoothBuffer * DB_SMOOTH_BYTES_SIZE + DB_REQUIRED_BYTES_SIZE +
                                          offsetBuffer * DB_OFFSET_BYTES_SIZE);
    const bool usePertenMulticore = isPerToken && rowNum <= vectorCoreNum / DOUBLE &&
                                    calcSize >= FOURBLE * maxUseUbSize;
    int64_t vectorBytes = 0;
    if (isPerTensor || usePertenMulticore) {
        vectorBytes = Ops::Base::GetVRegSize(context);
        OP_CHECK_IF(vectorBytes < static_cast<int64_t>(sizeof(float)),
                    OP_LOGE(context, "Invalid vector register size: %ld.", vectorBytes), return ge::GRAPH_FAILED);
    }
    const int64_t reduceUbBytes = isPerTensor ? GetReduceUbBytes(coreNum, vectorBytes, isSymmetrical_) : 0;
    // The MoE full-load template also holds the group indices in UB.
    const int64_t groupUbBytes = isPerTensor ?
                                     AlignUp<OUTPUT_ROW_ALIGN_SIZE>(groupNum * static_cast<int64_t>(sizeof(int32_t))) :
                                     0;

    // 一个UB装不下一个row的情况
    // 一个UB可以装下一个row，但是无法开启double buffer
    // 一个UB可以装下一个row，但是可以开启double buffer
    if (calcSize > maxUseUbSize - reduceUbBytes - groupUbBytes) {
        // pertoken 场景下，若 token 数 <= 核数的一半，尾轴多核切分以利用更多核
        if (usePertenMulticore) {
            return CalculateTilingForPertenLargeMulticore(maxUseUbSize, smoothBuffer, vectorBytes);
        }
        int64_t calcLargeBuf = DOUBLE * (smoothBuffer * SMOOTH_QUEUE_FACTOR +
                                         MAIN_QUEUE_FACTOR); // for inQueue,outQueue&smoothQueue DB
        maxUseUbSize -= RESERVED_LENGTH;                     // for scaleQueue DB
        useDb = true;
        innerLoopEle = maxUseUbSize / calcLargeBuf / FLOAT_NUM_ONE_RPT * FLOAT_NUM_ONE_RPT;
        if (isPerTensor) {
            // X/smooth are B16 and the output queue uses at most one byte per element.
            const int64_t queueBytesPerElement = DOUBLE * (DOUBLE * (ONE + smoothBuffer) + ONE);
            const int64_t reduceCapacity = (ubSize - RESERVED_LENGTH - DOUBLE * reduceUbBytes) / queueBytesPerElement /
                                           FLOAT_NUM_ONE_RPT * FLOAT_NUM_ONE_RPT;
            innerLoopEle = std::min(innerLoopEle, reduceCapacity);
        }
        OP_CHECK_IF(innerLoopEle <= 0, OP_LOGE(context, "Insufficient UB for DynamicQuant large-shape tiling."),
                    return ge::GRAPH_FAILED);
        innerLoopTimes = rowLen / innerLoopEle;
        innerLoopTail = rowLen % innerLoopEle;
        multiRowNumHeadCore = std::min<int64_t>(COMPARE_INT, std::min<int64_t>(ONE, rowPerHeadCore));
        multiRowNumTailCore = std::min<int64_t>(COMPARE_INT, std::min<int64_t>(ONE, rowPerTailCore));

        if (quantMode_ != TPL_PER_TENSOR_FULL_LOAD) {
            quantMode_ = groupNum > 0 ? TPL_MOE_LARGE_SHAPE : TPL_COMMON_LARGE_SHAPE;
        } else {
            quantMode_ = groupNum > 0 ? TPL_MOE_PER_TENSOR_LARGE_SHAPE : TPL_PER_TENSOR_LARGE_SHAPE;
        }
    } else if (calcDbSize > maxUseUbSize - DOUBLE * reduceUbBytes - groupUbBytes) {
        // 一个UB可以装下一个row，但按 calcDbSize 估算无法开启double buffer。
        // pertoken 场景下 calcDbSize 把 scale/offset 按每元素 4 字节计入，远大于 kernel 实际占用
        // （arch35 full-load 只申请 in/out/smooth/scale/offset 五个队列，scale/offset 为常数项），
        // 因此先按真实占用重算，能开 DB 就开；算不下时回退到原来的不开 DB 分支。
        int64_t ubAvail = 0;
        if (isPerToken) {
            int64_t alignOutLen = (yDtype == ge::DT_INT4) ? AlignUp<OUTPUT_ROW_ALIGN_SIZE_INT4>(rowLen) :
                                                            AlignUp<OUTPUT_ROW_ALIGN_SIZE>(rowLen);
            // 双 buffer 下每个 row 的占用：x、smooth 各 2 份，y 2 份
            int64_t frameBytes = DOUBLE * ((ONE + smoothBuffer) * DOUBLE * alignedRowLen + alignOutLen);
            int64_t usedConst = PT_DB_CONST_BYTES + PT_DB_RESERVED_BYTES;
            ubAvail = (maxUseUbSize > usedConst) ? (maxUseUbSize - usedConst) / frameBytes : 0;
        }
        if (ubAvail > 0) {
            useDb = true;
        } else {
            useDb = false;
            // 取UB可以处理的row数量
            ubAvail = (maxUseUbSize - reduceUbBytes - groupUbBytes) / calcSize;
        }
        multiRowNumHeadCore = std::min<int64_t>(ubAvail, std::min<int64_t>(COMPARE_INT, rowPerHeadCore));
        multiRowNumTailCore = std::min<int64_t>(ubAvail, std::min<int64_t>(COMPARE_INT, rowPerTailCore));
        if (quantMode_ != TPL_PER_TENSOR_FULL_LOAD) {
            quantMode_ = groupNum > 0 ? TPL_MOE_FULL_LOAD : TPL_COMMON_FULL_LOAD;
        } else {
            quantMode_ = groupNum > 0 ? TPL_MOE_PER_TENSOR_FULL_LOAD : TPL_PER_TENSOR_FULL_LOAD;
        }
    } else {
        useDb = true;
        int64_t ubAvail = (maxUseUbSize - DOUBLE * reduceUbBytes - groupUbBytes) / calcDbSize;
        multiRowNumHeadCore = std::min<int64_t>(ubAvail, std::min<int64_t>(COMPARE_INT, rowPerHeadCore));
        multiRowNumTailCore = std::min<int64_t>(ubAvail, std::min<int64_t>(COMPARE_INT, rowPerTailCore));
        if (quantMode_ != TPL_PER_TENSOR_FULL_LOAD) {
            quantMode_ = groupNum > 0 ? TPL_MOE_FULL_LOAD : TPL_COMMON_FULL_LOAD;
        } else {
            quantMode_ = groupNum > 0 ? TPL_MOE_PER_TENSOR_FULL_LOAD : TPL_PER_TENSOR_FULL_LOAD;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void DynamicQuantRegbaseTiling::IsCapableForFullLoad(const gert::TilingContext* context)
{
    bool iscapable = false;
    int64_t tempNBlockSize = 1;
    int64_t tempMBlockSize = 1;
    int64_t tempBatchBlockSize = 1;
    int64_t maxUseUbSize = ubSize - RESERVED_LENGTH * PER_CHANNEL_RESERVED_FACTOR;
    // 注意：以下两处 UB 估算必须全程用 int64 计算。
    // 原式里 `sizeof(float)` 是 size_t（无符号），与 int64_t 相乘会把整个表达式提升为无符号，
    // 一旦减出负数就会回绕成巨大的正数，导致 mLen 较大时（> 61184）被误判为"可全载"。
    const int64_t maxUseUb = maxUseUbSize;
    const int64_t floatBufBytesPerN = static_cast<int64_t>(SUM_INPUT_OUTPUT_NUM) * USE_BUFFER_NUM * 4;
    const int64_t xBytesPerElemsPerM = static_cast<int64_t>(USE_BUFFER_NUM) * 2;
    const int64_t xOutBytesPerN = static_cast<int64_t>(USE_BUFFER_NUM) * 3;
    for (int64_t i = 1; i <= nMaxLoopNum; i++) {
        // maximum m blocksize in ub, buffers in ub are: x, y, scale, offset, smoothscale
        // db * (mMaxBlockSize * nBlockSize * (sizeof(half) + sizeof(int8)) + 4 * nBlockSize * sizeof(float) + mLen *
        // sizeof(half)) < maxUbSize
        tempNBlockSize = i * PER_CHANNEL_N_BASE_SIZE;
        tempMBlockSize = (maxUseUb - floatBufBytesPerN * tempNBlockSize - xBytesPerElemsPerM * mLen) /
                         (xOutBytesPerN * tempNBlockSize);
        if (tempMBlockSize < mLen) {
            break;
        }
        iscapable = true;
        nBaseLoopNum = i;
        // try to load multiple batch each time
        tempBatchBlockSize = (maxUseUb - xBytesPerElemsPerM * mLen) /
                             (tempNBlockSize * (mLen * xOutBytesPerN + floatBufBytesPerN));
        batchBlockSize = tempBatchBlockSize > 0 ? tempBatchBlockSize : 1;
        batchBlockNum = Ops::Base::CeilDiv(totalBatchLen, batchBlockSize);
        batchTailBlockSize = totalBatchLen - (batchBlockNum - 1) * batchBlockSize;
        if (tempNBlockSize >= nLen) {
            break;
        }
    }
    if (iscapable) {
        quantMode_ = TPL_PER_CHANNEL_FULL_LOAD;
        OP_LOGD(context->GetNodeName(), "Entering perchannel full load template");
    }
    nBlockSize = PER_CHANNEL_N_BASE_SIZE * nBaseLoopNum;
    nBlockNum = Ops::Base::CeilDiv(nLen, nBlockSize);
    totalBlockNum = batchBlockNum * nBlockNum;
}

void DynamicQuantRegbaseTiling::IsCapableForRecompute(const gert::TilingContext* context)
{
    bool iscapable = false;
    int64_t newSize;
    int64_t tempBlockNumForN;
    int64_t tempTailBlockNum;
    int64_t maxUseUbSize = ubSize - RESERVED_LENGTH * PER_CHANNEL_RESERVED_FACTOR;
    // recompute
    if (quantMode_ != TPL_PER_CHANNEL_FULL_LOAD && nBlockNum * totalBatchLen >= vectorCoreNum) {
        iscapable = true;
        tempBlockNumForN = Ops::Base::CeilDiv(nLen, nBlockSize);
        tempTailBlockNum = nLen - (tempBlockNumForN - 1) * nBlockSize;
        float ratio = tempTailBlockNum * 1.0 / nBlockSize;
        for (int64_t i = 2; i <= nMaxLoopNum; i++) {
            newSize = PER_CHANNEL_N_BASE_SIZE * i;
            tempBlockNumForN = Ops::Base::CeilDiv(nLen, newSize);
            if (tempBlockNumForN * totalBatchLen < vectorCoreNum) {
                break;
            }
            tempTailBlockNum = nLen - (tempBlockNumForN - 1) * newSize;
            float newRatio = tempTailBlockNum * 1.0 / newSize;
            if (newRatio >= ratio) {
                nBlockSize = newSize; // 当尾块填充比更优时，更新N轴切块大小
                nBlockNum = tempBlockNumForN;
                nBaseLoopNum = i;
                ratio = newRatio;
            }
        }
        // maximum m blocksize in ub, buffers in ub are: x, smoothscale, y, col_max, col_min, scale, offset
        // db * (mMaxBlockSize * nBlockSize * (sizeof(half) + sizeof(int8)) + 4 * nBlockSize * sizeof(float) +
        // mMaxBlockSize * sizeof(half)) < maxUbSize
        mBlockSize = (maxUseUbSize - PER_CHANNEL_FLOAT_BUF_NUM * USE_BUFFER_NUM * sizeof(float) * nBlockSize) /
                     (nBlockSize * USE_BUFFER_NUM * (sizeof(int16_t) + sizeof(int8_t)) +
                      USE_BUFFER_NUM * sizeof(int16_t));
        OPS_ERR_IF(
            mBlockSize <= 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "mBlockSize", std::to_string(mBlockSize),
                                                  "The value of mBlockSize must be greater than 0"),
            return);
        mBlockNum = Ops::Base::CeilDiv(mLen, mBlockSize);
        totalBlockNum = totalBatchLen * nBlockNum;

        // recompute 的块数只按 N 轴切分（totalBlockNum = batch x nBlockNum），
        // 块数通常接近核数，容易整除不良导致关键核做两份、其余核空等。
        // split_m 的块数是 mBlockNum x nBlockNum 的乘积，块数多、分配更均匀。
        // 这里比较两者的核利用率，若 split_m 明显更优则放弃 recompute，让后续 IsCapableForSplitM 生效。
        // 估算同样必须全程 int64，避免大 nBlockSize/mLen 时的无符号回绕。
        const int64_t maxUseUb = maxUseUbSize;
        const int64_t floatBufBytesPerN = static_cast<int64_t>(PER_CHANNEL_FLOAT_BUF_NUM) * USE_BUFFER_NUM * 4;
        const int64_t xBytesPerElemsPerM = static_cast<int64_t>(USE_BUFFER_NUM) * 2;
        const int64_t xOutBytesPerN = static_cast<int64_t>(USE_BUFFER_NUM) * 3;
        int64_t splitMBlockSize = (maxUseUb - floatBufBytesPerN * nBlockSize) /
                                  (nBlockSize * xOutBytesPerN + xBytesPerElemsPerM);
        if (splitMBlockSize > 0) {
            int64_t splitMBlockNum = Ops::Base::CeilDiv(mLen, splitMBlockSize);
            int64_t splitMTotalBlockNum = totalBatchLen * splitMBlockNum * nBlockNum;
            double recomputeUtil = CalcCoreUtilization(totalBlockNum, vectorCoreNum);
            double splitMUtil = CalcCoreUtilization(splitMTotalBlockNum, vectorCoreNum);
            if (splitMUtil > recomputeUtil + PER_CHANNEL_UTIL_MARGIN) {
                OP_LOGD(context->GetNodeName(),
                        "perchannel prefer split_m: recompute blocks=%ld util=%.3f, split_m blocks=%ld util=%.3f",
                        totalBlockNum, recomputeUtil, splitMTotalBlockNum, splitMUtil);
                iscapable = false;
            }
        }
    }
    if (iscapable) {
        quantMode_ = TPL_PER_CHANNEL_RECOMPUTE;
        OP_LOGD(context->GetNodeName(), "Entering perchannel recompute template");
    }
}

void DynamicQuantRegbaseTiling::IsCapableForSplitM(gert::TilingContext* context)
{
    int64_t mMaxBlockSize;
    int64_t maxUseUbSize = ubSize - RESERVED_LENGTH * PER_CHANNEL_RESERVED_FACTOR;
    if (quantMode_ == TPL_PER_CHANNEL_SPLIT_M) {
        context->SetScheduleMode(SPLIT_M_SCHEDULE_MODE);
        // db * (mMaxBlockSize * nBlockSize * (sizeof(half) + sizeof(int8)) + 4 * nBlockSize * sizeof(float) +
        // mMaxBlockSize * sizeof(half)) < maxUbSize
        mMaxBlockSize = (maxUseUbSize - PER_CHANNEL_FLOAT_BUF_NUM * USE_BUFFER_NUM * sizeof(float) * nBlockSize) /
                        (nBlockSize * USE_BUFFER_NUM * (sizeof(int16_t) + sizeof(int8_t)) +
                         USE_BUFFER_NUM * sizeof(int16_t));
        mBlockSize = mMaxBlockSize;
        mBlockNum = Ops::Base::CeilDiv(mLen, mMaxBlockSize);
        batchBlockSize = 1;
        batchBlockNum = totalBatchLen;
        batchTailBlockSize = 1;
        totalBlockNum = batchBlockNum * mBlockNum * nBlockNum;
        OP_LOGD(context->GetNodeName(), "Entering perchannel split m template");
    }
}

ge::graphStatus DynamicQuantRegbaseTiling::CalculateTilingForPertenLargeMulticore(int64_t maxUseUbSize,
                                                                                  int64_t smoothBuffer,
                                                                                  int64_t vectorBytes)
{
    quantMode_ = TPL_PERTEN_LARGE_MULTICORE;

    // 每个 token 分配的核数（至少 2，由前置条件 rowNum <= vectorCoreNum/2 保证）
    int64_t coreNumPerToken = vectorCoreNum / rowNum;
    if (coreNumPerToken < DOUBLE) {
        coreNumPerToken = DOUBLE;
    }

    // 每个核处理的 rowLen 切片大小
    int64_t elePerHeadCore = (rowLen + coreNumPerToken - 1) / coreNumPerToken;
    int64_t elePerTailCore = rowLen / coreNumPerToken;

    if (yDtype == ge::DT_INT4) {
        if ((elePerTailCore & 1) != 0) {
            elePerTailCore = elePerTailCore & ~static_cast<int64_t>(EVEN_ALIGN_MASK);
        }
        int64_t remaining = rowLen - elePerTailCore * coreNumPerToken;
        if (remaining == 0) {
            elePerHeadCore = elePerTailCore;
        } else {
            elePerHeadCore = elePerTailCore + DOUBLE;
        }
    }

    int64_t headSlices = 0;
    if (elePerHeadCore == elePerTailCore) {
        headSlices = coreNumPerToken;
    } else {
        int64_t diff = elePerHeadCore - elePerTailCore;
        headSlices = (rowLen - coreNumPerToken * elePerTailCore) / diff;
    }

    // 总核数
    coreNum = coreNumPerToken * rowNum;

    // UB 内循环切分参数
    int64_t calcBuf = DOUBLE * (smoothBuffer * SMOOTH_QUEUE_FACTOR + MAIN_QUEUE_FACTOR);
    int64_t calcMaxUb = maxUseUbSize;
    calcMaxUb -= RESERVED_LENGTH;

    useDb = true;
    innerLoopEle = calcMaxUb / calcBuf / FLOAT_NUM_ONE_RPT * FLOAT_NUM_ONE_RPT;
    const int64_t reduceUbBytes = GetReduceUbBytes(coreNumPerToken, vectorBytes, isSymmetrical_);
    const int64_t queueBytesPerElement = DOUBLE * (DOUBLE * (ONE + smoothBuffer) + ONE);
    const int64_t reduceCapacity = (maxUseUbSize - DOUBLE * reduceUbBytes) / queueBytesPerElement / FLOAT_NUM_ONE_RPT *
                                   FLOAT_NUM_ONE_RPT;
    innerLoopEle = std::min(innerLoopEle, reduceCapacity);
    if (innerLoopEle <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 尾核处理的元素数与 inner-loop 的关系
    innerLoopTimes = elePerHeadCore / innerLoopEle;
    innerLoopTail = elePerHeadCore % innerLoopEle;

    // 多核协作时，一次只处理一个 token 的切片，所以 multiRow 固定为 1
    // multiRowNumHeadCore 复用为 headSlices，kernel 侧据此判断核的切片类型
    multiRowNumHeadCore = headSlices;
    multiRowNumTailCore = 1;

    // 用 rowPerHeadCore/rowPerTailCore 传递每个核切片的元素数
    rowPerHeadCore = elePerHeadCore;
    rowPerTailCore = elePerTailCore;
    // headCoreNum 复用为 coreNumPerToken，kernel 侧据此判断当前核属于哪个 token
    headCoreNum = coreNumPerToken;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantRegbaseTiling::CalculateTilingDataForPerChannel(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    nLen = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1);
    OPS_ERR_IF(nLen <= 0,
               OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "nLen", std::to_string(nLen),
                                                     "The value of nLen must be greater than 0"),
               return ge::GRAPH_FAILED);
    mLen = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - PER_CHANNEL_EXCLUDE_DIM);
    OPS_ERR_IF(mLen <= 0,
               OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "mLen", std::to_string(mLen),
                                                     "The value of mLen must be greater than 0"),
               return ge::GRAPH_FAILED);
    // 获取输入x的维度x-2
    size_t dimNum = xShape->GetStorageShape().GetDimNum() - PER_CHANNEL_EXCLUDE_DIM;
    int64_t tempBatchLen = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(dimNum); i++) {
        tempBatchLen *= xShape->GetStorageShape().GetDim(i);
    }
    // 设置totalBatchLen为x除了最后两维以外所有维度的乘积
    totalBatchLen = tempBatchLen;
    batchBlockSize = tempBatchLen;
    // default template for perchannel is splitm
    quantMode_ = TPL_PER_CHANNEL_SPLIT_M;
    // check full load template
    IsCapableForFullLoad(context);
    // check recompute template
    IsCapableForRecompute(context);
    // check split m template
    IsCapableForSplitM(context);
    headCoreNum = totalBlockNum % vectorCoreNum;
    headCoreNum = headCoreNum > 0 ? headCoreNum : vectorCoreNum;
    blockPerHead = Ops::Base::CeilDiv(totalBlockNum, vectorCoreNum);
    blockPerTail = blockPerHead - 1;
    coreNum = std::max<int64_t>(vectorCoreNum, ONE);
    // 默认开db
    useDb = true;
    SetTilingDataForPerChannel(context);
    PrintTilingDataForPerChannel(context);
    return ge::GRAPH_SUCCESS;
}

void DynamicQuantRegbaseTiling::SetTilingDataForPerChannel(gert::TilingContext* context) const
{
    DynamicQuantTilingDataArch35* tilingDataPtr = context->GetTilingData<DynamicQuantTilingDataArch35>();
    tilingDataPtr->totalBatchLen = totalBatchLen;
    tilingDataPtr->mLen = mLen;
    tilingDataPtr->mBlockSize = mBlockSize;
    tilingDataPtr->mTailBlockSize = mLen - mBlockSize * (mBlockNum - 1);
    tilingDataPtr->mBlockNum = mBlockNum;
    tilingDataPtr->nLen = nLen;
    tilingDataPtr->nBlockSize = nBlockSize;
    tilingDataPtr->nTailBlockSize = nLen - nBlockSize * (nBlockNum - 1);
    tilingDataPtr->nBlockNum = nBlockNum;
    tilingDataPtr->nBaseSize = static_cast<int64_t>(PER_CHANNEL_N_BASE_SIZE);
    tilingDataPtr->nBaseLoopNum = nBaseLoopNum;
    tilingDataPtr->blockPerHead = blockPerHead;
    tilingDataPtr->blockPerTail = blockPerTail;
    tilingDataPtr->totalBlockNum = totalBlockNum;
    tilingDataPtr->batchBlockSize = batchBlockSize;
    tilingDataPtr->batchTailBlockSize = batchTailBlockSize;
    tilingDataPtr->batchBlockNum = batchBlockNum;
    tilingDataPtr->dstTypeMax = dstTypeMax;
}

// 打印perchannel模板相关tiling参数
void DynamicQuantRegbaseTiling::PrintTilingDataForPerChannel(gert::TilingContext* context) const
{
    DynamicQuantTilingDataArch35* tilingDataPtr = context->GetTilingData<DynamicQuantTilingDataArch35>();
    OP_LOGD(context,
            "tilingData is totalBatchLen:%ld, mLen:%ld, mBlockSize:%ld, mTailBlockSize:%ld, mBlockNum:%ld, "
            "nLen:%ld, nBlockSize:%ld, nTailBlockSize:%ld, nBlockNum:%ld, "
            "nBaseSize:%ld, nBaseLoopNum:%ld, blockPerHead:%ld, blockPerTail:%ld, totalBlockNum:%ld, "
            "batchBlockSize:%ld, batchTailBlockSize:%ld, batchBlockNum:%ld",
            tilingDataPtr->totalBatchLen, tilingDataPtr->mLen, tilingDataPtr->mBlockSize, tilingDataPtr->mTailBlockSize,
            tilingDataPtr->mBlockNum, tilingDataPtr->nLen, tilingDataPtr->nBlockSize, tilingDataPtr->nTailBlockSize,
            tilingDataPtr->nBlockNum, tilingDataPtr->nBaseSize, tilingDataPtr->nBaseLoopNum,
            tilingDataPtr->blockPerHead, tilingDataPtr->blockPerTail, tilingDataPtr->totalBlockNum,
            tilingDataPtr->batchBlockSize, tilingDataPtr->batchTailBlockSize, tilingDataPtr->batchBlockNum);
}

// 获取核数vectorCoreNum和UB大小ubSize
ge::graphStatus DynamicQuantRegbaseTiling::GetCompileInfo(const gert::TilingContext* context)
{
    auto compileInfo = context->GetCompileInfo<DynamicQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    vectorCoreNum = compileInfo->vectorCoreNum;
    ubSize = compileInfo->ubSize;
    OP_CHECK_IF((vectorCoreNum <= 0 || ubSize <= 0),
                OP_LOGE(context, "RunFusionKernelTiling GetCompileInfo Failed, coreNum:%ld, ubSize:%ld.", vectorCoreNum,
                        ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantRegbaseTiling::RunFusionKernelTiling(gert::TilingContext* context)
{
    ResetLargeTilingParams();
    isSymmetrical_ = (context->GetComputeNodeOutputNum() != OUTPUT_NUM_DYNAMIC_QUANT_V2);

    OP_CHECK_IF((GetCompileInfo(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "RunFusionKernelTiling GetCompileInfo failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((CheckOpParams(context) != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context, "RunFusionKernelTiling CheckOpParams failed."),
                return ge::GRAPH_FAILED);

    if (isEmptyTensor) {
        return DoEmptyTensorTiling(context);
    }
    if (!isPerChannel_) {
        CalculateCoreNum(context);
        OP_CHECK_IF(CalculateTilingData(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(context, "DynamicQuant tiling does not fit in UB."),
                    return ge::GRAPH_FAILED);
    } else {
        CalculateTilingDataForPerChannel(context);
    }
    SetTilingData(context);
    PrintTilingData(context);

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workSpaces);

    int64_t normalWorkSpace = coreNum * static_cast<int64_t>(sizeof(float));
    int64_t perChannelWorkSpace = totalBatchLen * nLen * static_cast<int64_t>(sizeof(float));
    workSpaces[0] = SYS_WORKSPACE_SIZE;
    if (quantMode_ == TPL_PER_CHANNEL_SPLIT_M) {
        workSpaces[0] += isSymmetrical_ ? perChannelWorkSpace : perChannelWorkSpace * ASYMMETRICAL;
    } else {
        workSpaces[0] += isSymmetrical_ ? normalWorkSpace : normalWorkSpace * ASYMMETRICAL;
    }

    if (quantMode_ == TPL_PER_TENSOR_FULL_LOAD || quantMode_ == TPL_PER_TENSOR_LARGE_SHAPE ||
        quantMode_ == TPL_MOE_PER_TENSOR_FULL_LOAD || quantMode_ == TPL_MOE_PER_TENSOR_LARGE_SHAPE ||
        quantMode_ == TPL_PERTEN_LARGE_MULTICORE) {
        context->SetScheduleMode(BATCH_SCHEDULE_MODE); // 设置为batch mode模式，所有核同时启动
    }
    context->SetBlockDim(static_cast<uint32_t>(coreNum));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
