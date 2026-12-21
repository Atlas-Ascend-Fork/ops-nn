/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>

#include "aclnn_dynamic_quant.h"
#include "quant/dynamic_quant_v2/op_host/op_api/dynamic_quant_v2.h"
#include "aclnn_dynamic_quant_v3.h"
#include "aclnn_dynamic_quant_v4.h"
#include "dynamic_quant.h"
#include "quant/dynamic_quant_v2/op_host/op_api/aclnn_dynamic_quant_v2.h"
#include "level0/fault_injection.h"
#include "level0/fill.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"

#include <dlfcn.h>

#include <new>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "log/log.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util_nn.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif
namespace {
static constexpr int64_t INT4_NUMS_IN_INT32_SPACE = 8;
static constexpr int64_t INT4_NUMS_IN_INT8_SPACE = 2;
static constexpr int64_t NUM_TWO = 2;
static constexpr int64_t DIM_MAX = 9;
static constexpr int64_t MAX_EXPERT_NUM = 1024;
static constexpr float DST_TYPE_MAX_UPPER_BOUND = 32768.0f;
using DtypeCheck = std::initializer_list<op::DataType>;

static const std::initializer_list<DataType> EMPTY_LIST = {};

static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                             op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST_FP16 = {op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> GROUP_INDEX_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32,
                                                                                   op::DataType::DT_INT64};

static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT4, op::DataType::DT_INT8, op::DataType::DT_INT32};

static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST_INT8 = {op::DataType::DT_INT8};

static const std::initializer_list<op::DataType> INPUT_DTYPE_EMPTY_LIST = {};

static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST_INT_WITH_FP_QUANT = {
    op::DataType::DT_INT4,     op::DataType::DT_INT8,        op::DataType::DT_INT32,
    op::DataType::DT_HIFLOAT8, op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN};

struct DynamicQuantParams {
    const aclTensor* x = nullptr;
    const aclTensor* smoothScales = nullptr;
    const aclTensor* groupIndex = nullptr;
    int64_t dstType;
    bool isSymmetrical;
    const char* quantMode;
    float dstTypeMax = 0.0;
    const aclTensor* y = nullptr;
    const aclTensor* scale = nullptr;
    const aclTensor* offset = nullptr;
    const char* opName = "aclnnDynamicQuant";
};

// aclnn op_api 层空指针失败出口统一上报 EZ1011（nnopbase 注册码，Arglist={functionName,paraName}）。
// op_api 编译单元带 -DOP_LOG_LIBOPAPI_ONLY，log/log.h 内 OP_LOGE_WITHOUT_REPORT（opName 版）不可见，
// 日志走始终可见的 OP_LOGE_LIBOPAPI_REPORT。
void ReportNullPointerError(const char* opName, const char* paraName)
{
    std::string paramName = paraName;
    std::string msg = std::string(opName) + " failed because " + paramName + " cannot be a NULL pointer.";
    OP_LOGE_LIBOPAPI_REPORT(opName, "%s", msg.c_str());
    const std::vector<const char*> msgKey = {"functionName", "paraName"};
    const std::vector<const char*> msgValue = {opName, paramName.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1011", msgKey, msgValue);
}

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListByNpuArch()
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return INPUT_DTYPE_SUPPORT_LIST;
    }
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (npuArch) {
        case Ops::Base::DAV_2201: {
            return INPUT_DTYPE_SUPPORT_LIST;
        }
        case Ops::Base::DAV_1001:
        case Ops::Base::DAV_2002: {
            return INPUT_DTYPE_SUPPORT_LIST_FP16;
        }
        default: {
            OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "support for %u is not implemented", static_cast<uint32_t>(npuArch));
            return EMPTY_LIST;
        }
    }
}

static inline const std::initializer_list<op::DataType>& GetOutputSupportListByNpuArch()
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return OUTPUT_DTYPE_SUPPORT_LIST_INT_WITH_FP_QUANT;
    }
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (npuArch) {
        case Ops::Base::DAV_2201: {
            return OUTPUT_DTYPE_SUPPORT_LIST;
        }
        case Ops::Base::DAV_1001:
        case Ops::Base::DAV_2002: {
            return OUTPUT_DTYPE_SUPPORT_LIST_INT8;
        }
        default: {
            OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "API aclnnDynamicQuant support for %u is not implemented",
                    static_cast<uint32_t>(npuArch));
            return EMPTY_LIST;
        }
    }
}

static aclnnStatus CheckNotNull(const DynamicQuantParams& dynamicQuantParams)
{
    OP_CHECK(dynamicQuantParams.x != nullptr, ReportNullPointerError(dynamicQuantParams.opName, "x"),
             return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(dynamicQuantParams.y != nullptr, ReportNullPointerError(dynamicQuantParams.opName, "yOut"),
             return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(dynamicQuantParams.scale != nullptr, ReportNullPointerError(dynamicQuantParams.opName, "scaleOut"),
             return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckOpDim(const op::Shape& shape1, const op::Shape& shape2, uint32_t shape1Dim, uint32_t shape2Dim)
{
    if (shape1Dim != shape2Dim) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    for (uint32_t i = 0; i < shape1Dim; i++) {
        if (shape1.GetDim(i) != shape2.GetDim(i)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckInt32OutputShape(const op::Shape& shape1, const op::Shape& shape2, uint32_t shape1Dim,
                                         uint32_t shape2Dim, const char* opName)
{
    if (shape1Dim != shape2Dim) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName, "yOut", std::to_string(shape2Dim).c_str(),
            "the dimNum of yOut must be the same as that of x, which is " + std::to_string(shape1Dim));
        return ACLNN_ERR_PARAM_INVALID;
    }

    int64_t dimInput = shape1.GetDim(shape1Dim - 1);
    int64_t dimOutput = shape2.GetDim(shape2Dim - 1);
    // check last dim
    if (dimInput != (dimOutput * INT4_NUMS_IN_INT32_SPACE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName, "yOut", std::to_string(dimOutput).c_str(),
            "if the dtype of yOut is int32, the last dim of yOut must be 1/8 of the last dim of x, which is " +
                std::to_string(dimInput));
        return ACLNN_ERR_PARAM_INVALID;
    }

    for (int64_t i = 0; i < shape1Dim - 1; i++) {
        if (shape1.GetDim(i) != shape2.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "yOut", std::to_string(shape2.GetDim(i)).c_str(),
                                                     "the " + std::to_string(i) +
                                                         "-th dim of yOut must be the same as that of x, which is " +
                                                         std::to_string(shape1.GetDim(i)));
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckAttr(const DynamicQuantParams& dynamicQuantParams)
{
    if (dynamicQuantParams.isSymmetrical && dynamicQuantParams.offset != nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(dynamicQuantParams.opName, "offsetOut",
                                                 "if isSymmetrical is true, offsetOut must be nullptr");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!dynamicQuantParams.isSymmetrical && dynamicQuantParams.offset == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(dynamicQuantParams.opName, "offsetOut",
                                                 "if isSymmetrical is false, offsetOut cannot be nullptr");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const std::string mode = std::string(dynamicQuantParams.quantMode);
    if (mode != "pertensor" && mode != "pertoken" && mode != "perchannel") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(dynamicQuantParams.opName, "quantMode", mode.c_str(),
                                              "quantMode only supports pertensor, pertoken and perchannel");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (mode == "perchannel" && dynamicQuantParams.groupIndex != nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(dynamicQuantParams.opName, "groupIndexOptional",
                                                 "if quantMode is perchannel, groupIndexOptional must be nullptr");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(dynamicQuantParams.dstTypeMax) || dynamicQuantParams.dstTypeMax < 0.0f ||
        dynamicQuantParams.dstTypeMax > DST_TYPE_MAX_UPPER_BOUND) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(dynamicQuantParams.opName, "dstTypeMax",
                                              std::to_string(dynamicQuantParams.dstTypeMax).c_str(),
                                              "dstTypeMax must be within the range [0, 32768]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const DynamicQuantParams& dynamicQuantParams)
{
    auto xDimNum = dynamicQuantParams.x->GetViewShape().GetDimNum();
    int64_t xLastDimInput = dynamicQuantParams.x->GetViewShape().GetDim(xDimNum - 1);
    OP_CHECK(xDimNum > 1,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(dynamicQuantParams.opName, "x", std::to_string(xDimNum).c_str(),
                                                      "the dimNum of x should be greater than 1"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(xDimNum < DIM_MAX,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(dynamicQuantParams.opName, "x", std::to_string(xDimNum).c_str(),
                                                      "the dimNum of x should be less than 9"),
             return ACLNN_ERR_PARAM_INVALID);
    int64_t xLastToSecondDimInput = dynamicQuantParams.x->GetViewShape().GetDim(xDimNum - NUM_TWO);
    const std::string mode = std::string(dynamicQuantParams.quantMode);

    if (dynamicQuantParams.groupIndex != nullptr) {
        OP_CHECK(
            dynamicQuantParams.smoothScales != nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(dynamicQuantParams.opName, "smoothScalesOptional",
                                                     "smoothScales must not be nullptr when groupIndex is provided"),
            return ACLNN_ERR_PARAM_INVALID);
    }
    if (dynamicQuantParams.smoothScales) {
        if (dynamicQuantParams.groupIndex) {
            auto groupDimNum = dynamicQuantParams.groupIndex->GetViewShape().GetDimNum();
            OP_CHECK(groupDimNum == 1,
                     OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(dynamicQuantParams.opName, "groupIndexOptional",
                                                              std::to_string(groupDimNum).c_str(),
                                                              "the dimNum of groupIndex should be equal to 1"),
                     return ACLNN_ERR_PARAM_INVALID);
            auto smoothDimNum = dynamicQuantParams.smoothScales->GetViewShape().GetDimNum();
            OP_CHECK(smoothDimNum == NUM_TWO,
                     OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                         dynamicQuantParams.opName, "smoothScalesOptional", std::to_string(smoothDimNum).c_str(),
                         "when groupIndex is provided, the dimNum of smoothScales should be equal to 2"),
                     return ACLNN_ERR_PARAM_INVALID);
            int64_t expertNum = dynamicQuantParams.smoothScales->GetViewShape().GetDim(0);
            OP_CHECK(expertNum == dynamicQuantParams.groupIndex->GetViewShape().GetDim(0),
                     OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                         dynamicQuantParams.opName, "smoothScalesOptional", std::to_string(expertNum).c_str(),
                         "the first dim of smoothScales should be equal to the first dim of groupIndex, which is " +
                             std::to_string(dynamicQuantParams.groupIndex->GetViewShape().GetDim(0))),
                     return ACLNN_ERR_PARAM_INVALID);
            OP_CHECK(expertNum <= MAX_EXPERT_NUM,
                     OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(dynamicQuantParams.opName, "smoothScalesOptional",
                                                           std::to_string(expertNum).c_str(),
                                                           "the expert num should not be greater than 1024"),
                     return ACLNN_ERR_PARAM_INVALID);
            OP_CHECK(
                dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1) == xLastDimInput,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    dynamicQuantParams.opName, "smoothScalesOptional",
                    std::to_string(dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1)).c_str(),
                    "the last dim of smoothScales should be equal to the last dim of x, which is " +
                        std::to_string(xLastDimInput)),
                return ACLNN_ERR_PARAM_INVALID);
            if (!dynamicQuantParams.x->IsEmpty()) {
                OP_CHECK(expertNum >= 1,
                         OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                             dynamicQuantParams.opName, "smoothScalesOptional", std::to_string(expertNum).c_str(),
                             "when x is not empty, the expert num (the first dim of smoothScales and the dim of "
                             "groupIndex) should be greater than or equal to 1"),
                         return ACLNN_ERR_PARAM_INVALID);
            }
        } else {
            auto smoothDimNum = dynamicQuantParams.smoothScales->GetViewShape().GetDimNum();
            OP_CHECK(smoothDimNum == 1,
                     OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                         dynamicQuantParams.opName, "smoothScalesOptional", std::to_string(smoothDimNum).c_str(),
                         "the dimNum of smoothScales should be equal to 1 when groupIndex is not provided"),
                     return ACLNN_ERR_PARAM_INVALID);
            if (mode == "perchannel") {
                OP_CHECK(
                    dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1) == xLastToSecondDimInput,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        dynamicQuantParams.opName, "smoothScalesOptional",
                        std::to_string(dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1))
                            .c_str(),
                        "if quantMode is perchannel, the last dim of smoothScales should be equal to the second to "
                        "last dim of x, which is " +
                            std::to_string(xLastToSecondDimInput)),
                    return ACLNN_ERR_PARAM_INVALID);
            } else {
                OP_CHECK(dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1) == xLastDimInput,
                         OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                             dynamicQuantParams.opName, "smoothScalesOptional",
                             std::to_string(dynamicQuantParams.smoothScales->GetViewShape().GetDim(smoothDimNum - 1))
                                 .c_str(),
                             "the last dim of smoothScales should be equal to the last dim of x, which is " +
                                 std::to_string(xLastDimInput)),
                         return ACLNN_ERR_PARAM_INVALID);
            }
        }
    }

    auto yDtype = dynamicQuantParams.y->GetDataType();
    auto yDimNum = dynamicQuantParams.y->GetViewShape().GetDimNum();
    if (yDtype != op::DataType::DT_INT32) {
        OP_CHECK(CheckOpDim(dynamicQuantParams.x->GetViewShape(), dynamicQuantParams.y->GetViewShape(), xDimNum,
                            yDimNum) == ACLNN_SUCCESS,
                 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                     dynamicQuantParams.opName, "x, yOut",
                     (std::string(op::ToString(dynamicQuantParams.x->GetViewShape()).GetString()) + ", " +
                      op::ToString(dynamicQuantParams.y->GetViewShape()).GetString())
                         .c_str(),
                     "the shapes of x and yOut should be consistent"),
                 return ACLNN_ERR_PARAM_INVALID);
    }

    // check y dtype int32
    if (yDtype == op::DataType::DT_INT32) {
        CHECK_RET(CheckInt32OutputShape(dynamicQuantParams.x->GetViewShape(), dynamicQuantParams.y->GetViewShape(),
                                        xDimNum, yDimNum, dynamicQuantParams.opName) == ACLNN_SUCCESS,
                  ACLNN_ERR_PARAM_INVALID);
    }

    // check y dtype int4
    if (yDtype == op::DataType::DT_INT4) {
        if (xLastDimInput % INT4_NUMS_IN_INT8_SPACE) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                dynamicQuantParams.opName, "x", std::to_string(xLastDimInput).c_str(),
                "if the dtype of yOut is int4, the last dim of x must be divisible by 2");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // check scale shape
    auto scaleNum = dynamicQuantParams.scale->GetViewShape().GetDimNum();
    if (mode == "pertoken") {
        OP_CHECK(CheckOpDim(dynamicQuantParams.x->GetViewShape(), dynamicQuantParams.scale->GetViewShape(), xDimNum - 1,
                            scaleNum) == ACLNN_SUCCESS,
                 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                     dynamicQuantParams.opName, "x, scaleOut",
                     (std::string(op::ToString(dynamicQuantParams.x->GetViewShape()).GetString()) + ", " +
                      op::ToString(dynamicQuantParams.scale->GetViewShape()).GetString())
                         .c_str(),
                     "if quantMode is pertoken, the shapes of x and scale should be consistent "
                     "except for the last dimension of x"),
                 return ACLNN_ERR_PARAM_INVALID);
    } else if (mode == "pertensor") {
        OP_CHECK(scaleNum == 1,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(dynamicQuantParams.opName, "scaleOut",
                                                          std::to_string(scaleNum).c_str(),
                                                          "if quantMode is pertensor, the dimNum of scale should be 1"),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK(dynamicQuantParams.scale->GetViewShape().GetDim(0) == 1,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                     dynamicQuantParams.opName, "scaleOut",
                     std::to_string(dynamicQuantParams.scale->GetViewShape().GetDim(0)).c_str(),
                     "if quantMode is pertensor, the shape of scale must be (1,)"),
                 return ACLNN_ERR_PARAM_INVALID);
    } else if (mode == "perchannel") {
        OP_CHECK(CheckOpDim(dynamicQuantParams.x->GetViewShape(), dynamicQuantParams.scale->GetViewShape(),
                            xDimNum - NUM_TWO, scaleNum - 1) == ACLNN_SUCCESS,
                 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                     dynamicQuantParams.opName, "x, scaleOut",
                     (std::string(op::ToString(dynamicQuantParams.x->GetViewShape()).GetString()) + ", " +
                      op::ToString(dynamicQuantParams.scale->GetViewShape()).GetString())
                         .c_str(),
                     "if quantMode is perchannel, the shapes of x excluding the last two dimensions should be the "
                     "same as the shape of scale excluding the last dimension"),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK((dynamicQuantParams.scale->GetViewShape().GetDim(scaleNum - 1) ==
                  dynamicQuantParams.x->GetViewShape().GetDim(xDimNum - 1)),
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                     dynamicQuantParams.opName, "scaleOut",
                     std::to_string(dynamicQuantParams.scale->GetViewShape().GetDim(scaleNum - 1)).c_str(),
                     "if quantMode is perchannel, the last dim of scale should be equal to the last dim of x, which "
                     "is " +
                         std::to_string(dynamicQuantParams.x->GetViewShape().GetDim(xDimNum - 1))),
                 return ACLNN_ERR_PARAM_INVALID);
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "quantMode is invalid, must be pertoken, pertensor or perchannel.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // check offset shape
    if (dynamicQuantParams.offset) {
        OP_CHECK_SHAPE_NOT_EQUAL(dynamicQuantParams.offset, dynamicQuantParams.scale, return ACLNN_ERR_PARAM_INVALID);
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const DynamicQuantParams& dynamicQuantParams)
{
    // 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListByNpuArch();
    OP_CHECK(CheckType(dynamicQuantParams.x->GetDataType(), dtypeSupportList),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 dynamicQuantParams.opName, "x", op::ToString(dynamicQuantParams.x->GetDataType()).GetString(),
                 std::string("the dtype of x should be one of ") + op::ToString(dtypeSupportList).GetString()),
             return ACLNN_ERR_PARAM_INVALID);
    if (dynamicQuantParams.smoothScales) {
        // 检查smooth的数据类型是否在add算子的支持列表内
        OP_CHECK(CheckType(dynamicQuantParams.smoothScales->GetDataType(), dtypeSupportList),
                 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                     dynamicQuantParams.opName, "smoothScalesOptional",
                     op::ToString(dynamicQuantParams.smoothScales->GetDataType()).GetString(),
                     std::string("the dtype of smoothScalesOptional should be one of ") +
                         op::ToString(dtypeSupportList).GetString()),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK(dynamicQuantParams.x->GetDataType() == dynamicQuantParams.smoothScales->GetDataType(),
                 OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                     dynamicQuantParams.opName, "x, smoothScalesOptional",
                     (std::string(op::ToString(dynamicQuantParams.x->GetDataType()).GetString()) + ", " +
                      op::ToString(dynamicQuantParams.smoothScales->GetDataType()).GetString())
                         .c_str(),
                     "x and smoothScalesOptional must have the same dtype"),
                 return ACLNN_ERR_PARAM_INVALID);
        if (dynamicQuantParams.groupIndex) {
            OP_CHECK(CheckType(dynamicQuantParams.groupIndex->GetDataType(), GROUP_INDEX_DTYPE_SUPPORT_LIST),
                     OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                         dynamicQuantParams.opName, "groupIndexOptional",
                         op::ToString(dynamicQuantParams.groupIndex->GetDataType()).GetString(),
                         "the dtype of groupIndexOptional must be INT32 or INT64"),
                     return ACLNN_ERR_PARAM_INVALID);
        }
    }
    const std::initializer_list<op::DataType> outputSupportList = GetOutputSupportListByNpuArch();
    OP_CHECK(CheckType(dynamicQuantParams.y->GetDataType(), outputSupportList),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 dynamicQuantParams.opName, "yOut", op::ToString(dynamicQuantParams.y->GetDataType()).GetString(),
                 std::string("the dtype of yOut should be one of ") + op::ToString(outputSupportList).GetString()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(dynamicQuantParams.scale->GetDataType() == op::DataType::DT_FLOAT,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(dynamicQuantParams.opName, "scaleOut",
                                                   op::ToString(dynamicQuantParams.scale->GetDataType()).GetString(),
                                                   "the dtype of scaleOut must be FLOAT"),
             return ACLNN_ERR_PARAM_INVALID);
    if (dynamicQuantParams.offset) {
        OP_CHECK(
            dynamicQuantParams.offset->GetDataType() == op::DataType::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(dynamicQuantParams.opName, "offsetOut",
                                                  op::ToString(dynamicQuantParams.offset->GetDataType()).GetString(),
                                                  "the dtype of offsetOut must be FLOAT"),
            return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

inline static aclnnStatus CheckParams(DynamicQuantParams& dynamicQuantParams)
{
    CHECK_RET(CheckNotNull(dynamicQuantParams) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckAttr(dynamicQuantParams) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(dynamicQuantParams) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(dynamicQuantParams) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus Int42Int32PackedTensor(const aclTensor* out, const aclTensor*& outTensor, aclOpExecutor* executor)
{
    auto viewShape = out->GetViewShape();
    auto viewShapeDim = viewShape.GetDimNum();
    viewShape[viewShapeDim - 1] /= INT4_NUMS_IN_INT32_SPACE;
    auto outTemp = executor->CreateView(out, viewShape, out->GetViewOffset());
    CHECK_RET(outTemp != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outTemp->SetDataType(DataType::DT_INT32);
    outTensor = outTemp;
    return ACLNN_SUCCESS;
}

// x/y为空而scale/offset非空时(pertoken下x=[M,0]时scale=[M]、pertensor下scale恒为[1]、
// perchannel下x=[0,K]时scale=[K])，早退会跳过写scale/offset导致输出残留未初始化数据；
// 回填0与kernel对全零行产出的scale=0一致。写法对齐仓内先例 loss/binary_cross_entropy。
static aclnnStatus FillOutWithValueZero(const aclTensor* out, aclOpExecutor* executor)
{
    const aclScalar* valueScalar = executor->AllocScalar(0);
    CHECK_COND(valueScalar != nullptr, ACLNN_ERR_INNER_NULLPTR, "alloc fill zero scalar failed.");
    auto valueTensor = executor->ConvertToTensor(valueScalar, out->GetDataType());
    CHECK_COND(valueTensor != nullptr, ACLNN_ERR_INNER_NULLPTR, "convert fill zero scalar failed.");
    auto fillShape = op::ToShapeVector(out->GetOriginalShape());
    aclIntArray* shapeArray = executor->AllocIntArray(fillShape.data(), fillShape.size());
    CHECK_COND(shapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR, "alloc fill shape failed.");
    const aclTensor* dims = executor->ConvertToTensor(fillShape.data(), fillShape.size(), op::DataType::DT_INT64);
    CHECK_COND(dims != nullptr, ACLNN_ERR_INNER_NULLPTR, "convert fill dims failed.");
    auto filled = l0op::Fill(dims, valueTensor, shapeArray, executor);
    CHECK_COND(filled != nullptr, ACLNN_ERR_INNER_NULLPTR, "fill empty-tensor out failed.");
    auto viewCopyResult = l0op::ViewCopy(filled, out, executor);
    CHECK_COND(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR, "viewcopy empty-tensor out failed.");
    return ACLNN_SUCCESS;
}
}; // namespace

aclnnStatus InputsContiguous(const aclTensor* tensor, const aclTensor*& reformatedTensor, const std::string& tensorName,
                             aclOpExecutor* executor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    reformatedTensor = l0op::Contiguous(tensor, executor);
    CHECK_COND(reformatedTensor != nullptr, ACLNN_ERR_INNER_NULLPTR, "%s Contiguous failed.", tensorName.c_str());
    return ACLNN_SUCCESS;
}

aclnnStatus GetDynamicQuantResultByL0Api(DynamicQuantParams& dynamicQuantParams, uint64_t* workspaceSize,
                                         aclOpExecutor** executor)
{
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    aclnnStatus ret = CheckParams(dynamicQuantParams);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空Tensor处理：scale/offset非空时需回填确定值0，避免输出残留未初始化数据
    if (dynamicQuantParams.x->IsEmpty() || dynamicQuantParams.y->IsEmpty() || dynamicQuantParams.scale->IsEmpty()) {
        if (!dynamicQuantParams.scale->IsEmpty()) {
            ret = FillOutWithValueZero(dynamicQuantParams.scale, uniqueExecutor.get());
            CHECK_RET(ret == ACLNN_SUCCESS, ret);
        }
        if (dynamicQuantParams.offset != nullptr && !dynamicQuantParams.offset->IsEmpty()) {
            ret = FillOutWithValueZero(dynamicQuantParams.offset, uniqueExecutor.get());
            CHECK_RET(ret == ACLNN_SUCCESS, ret);
        }
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* x = nullptr;
    const aclTensor* smoothScales = nullptr;
    const aclTensor* groupIndex = nullptr;
    const aclTensor* outputTensor = nullptr;
    const aclTensor* y = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* offset = nullptr;
    ret = InputsContiguous(dynamicQuantParams.x, x, "x", uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = InputsContiguous(dynamicQuantParams.smoothScales, smoothScales, "smooth_scales", uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = InputsContiguous(dynamicQuantParams.groupIndex, groupIndex, "group_index", uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输出dtype的int32是int4伪装，实际需要按照int4计算
    auto yDtype = dynamicQuantParams.y->GetDataType();
    if (yDtype == op::DataType::DT_INT32) {
        yDtype = op::DataType::DT_INT4;
        OP_LOGD("op dynamicquant real output is int4.");
    }

    if (Ops::NN::AclnnUtil::IsRegbase()) {
        // DynamicQuantV2 consolidates and remains backward compatible with DynamicQuant in socVersion ASCEND950
        auto dynamicQuantV2Result = l0op::DynamicQuantV2(x, smoothScales, groupIndex, yDtype,
                                                         dynamicQuantParams.isSymmetrical, dynamicQuantParams.quantMode,
                                                         dynamicQuantParams.dstTypeMax, uniqueExecutor.get());
        y = std::get<0>(dynamicQuantV2Result);
        outputTensor = std::get<0>(dynamicQuantV2Result);
        scale = std::get<1>(dynamicQuantV2Result);
        offset = std::get<2>(dynamicQuantV2Result); // 2 is offset index
        CHECK_RET(y != nullptr && scale != nullptr && offset != nullptr, ACLNN_ERR_INNER_NULLPTR);
        if (dynamicQuantParams.offset) {
            auto viewCopyOffsetResult = l0op::ViewCopy(offset, dynamicQuantParams.offset, uniqueExecutor.get());
            CHECK_RET(viewCopyOffsetResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    } else {
        bool isSymmetrical = dynamicQuantParams.offset == nullptr ? true : false;
        if (isSymmetrical) {
            auto dynamicQuantResult = l0op::DynamicQuant(x, smoothScales, groupIndex, yDtype, uniqueExecutor.get());
            y = std::get<0>(dynamicQuantResult);
            outputTensor = std::get<0>(dynamicQuantResult);
            scale = std::get<1>(dynamicQuantResult);
            CHECK_RET(y != nullptr && scale != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            auto dynamicQuantV2Result = l0op::DynamicQuantV2(x, smoothScales, groupIndex, yDtype, false, "pertoken",
                                                             0.0, uniqueExecutor.get());
            y = std::get<0>(dynamicQuantV2Result);
            outputTensor = std::get<0>(dynamicQuantV2Result);
            scale = std::get<1>(dynamicQuantV2Result);
            offset = std::get<2>(dynamicQuantV2Result); // 2 is offset index
            CHECK_RET(y != nullptr && scale != nullptr && offset != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto viewCopyOffsetResult = l0op::ViewCopy(offset, dynamicQuantParams.offset, uniqueExecutor.get());
            CHECK_RET(viewCopyOffsetResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    // 针对pta调用方式，由于pta不支持int4，故当输出是int4时，pta那边会将dstType转换成DT_INT32
    if (dynamicQuantParams.y->GetDataType() == op::DataType::DT_INT32) {
        OP_LOGD("DynamicQuantParams.dstType is DT_INT32");
        // 如果输出是Int4，需要转成Int32，8个Int4输出拼成1个Int32
        ret = Int42Int32PackedTensor(outputTensor, y, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }

    // 如果出参out是非连续Tensor，需要把计算完的连续Tensor转非连续
    auto viewCopyYResult = l0op::ViewCopy(y, dynamicQuantParams.y, uniqueExecutor.get());
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyScaleResult = l0op::ViewCopy(scale, dynamicQuantParams.scale, uniqueExecutor.get());
    CHECK_RET(viewCopyScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* smoothScalesOptional,
                                              const aclTensor* yOut, const aclTensor* scaleOut, uint64_t* workspaceSize,
                                              aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDynamicQuant, DFX_IN(x, smoothScalesOptional), DFX_OUT(yOut, scaleOut));
    DynamicQuantParams dynamicQuantParams{
        x, smoothScalesOptional, nullptr, 2, true, "pertoken", 0.0, yOut, scaleOut, nullptr};
    return GetDynamicQuantResultByL0Api(dynamicQuantParams, workspaceSize, executor);
}

aclnnStatus aclnnDynamicQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicQuant);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuant launch aicore failed");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicQuantV2GetWorkspaceSize(const aclTensor* x, const aclTensor* smoothScalesOptional,
                                                const aclTensor* groupIndexOptional, int64_t dstType,
                                                const aclTensor* yOut, const aclTensor* scaleOut,
                                                const aclTensor* offsetOut, uint64_t* workspaceSize,
                                                aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDynamicQuantV2, DFX_IN(x, smoothScalesOptional, groupIndexOptional, dstType),
                   DFX_OUT(yOut, scaleOut, offsetOut));

    bool isSymmetrical = (offsetOut == nullptr);
    const char* quantMode = "pertoken";
    DynamicQuantParams dynamicQuantParams{
        x,         smoothScalesOptional, groupIndexOptional, dstType, isSymmetrical, quantMode, 0.0, yOut, scaleOut,
        offsetOut, "aclnnDynamicQuantV2"};
    return GetDynamicQuantResultByL0Api(dynamicQuantParams, workspaceSize, executor);
}

aclnnStatus aclnnDynamicQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicQuantV2);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuantV2 launch aicore failed");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicQuantV3GetWorkspaceSize(const aclTensor* x, const aclTensor* smoothScalesOptional,
                                                const aclTensor* groupIndexOptional, int64_t dstType,
                                                bool isSymmetrical, const char* quantMode, const aclTensor* yOut,
                                                const aclTensor* scaleOut, const aclTensor* offsetOut,
                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDynamicQuantV3,
                   DFX_IN(x, smoothScalesOptional, groupIndexOptional, dstType, isSymmetrical, quantMode),
                   DFX_OUT(yOut, scaleOut, offsetOut));
    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuantV3 only support regbase soc version");
        return ACLNN_ERR_INNER;
    }
    DynamicQuantParams dynamicQuantParams{
        x,         smoothScalesOptional, groupIndexOptional, dstType, isSymmetrical, quantMode, 0.0, yOut, scaleOut,
        offsetOut, "aclnnDynamicQuantV3"};
    return GetDynamicQuantResultByL0Api(dynamicQuantParams, workspaceSize, executor);
}

aclnnStatus aclnnDynamicQuantV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicQuantV3);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuantV3 launch aicore failed");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicQuantV4GetWorkspaceSize(const aclTensor* x, const aclTensor* smoothScalesOptional,
                                                const aclTensor* groupIndexOptional, int64_t dstType,
                                                bool isSymmetrical, const char* quantMode, float dstTypeMax,
                                                const aclTensor* yOut, const aclTensor* scaleOut,
                                                const aclTensor* offsetOut, uint64_t* workspaceSize,
                                                aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDynamicQuantV4,
                   DFX_IN(x, smoothScalesOptional, groupIndexOptional, dstType, isSymmetrical, quantMode, dstTypeMax),
                   DFX_OUT(yOut, scaleOut, offsetOut));
    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuantV4 only support regbase soc version");
        return ACLNN_ERR_INNER;
    }
    DynamicQuantParams dynamicQuantParams{x,
                                          smoothScalesOptional,
                                          groupIndexOptional,
                                          dstType,
                                          isSymmetrical,
                                          quantMode,
                                          dstTypeMax,
                                          yOut,
                                          scaleOut,
                                          offsetOut,
                                          "aclnnDynamicQuantV4"};
    return GetDynamicQuantResultByL0Api(dynamicQuantParams, workspaceSize, executor);
}

aclnnStatus aclnnDynamicQuantV4(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicQuantV4);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnDynamicQuantV4 launch aicore failed");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
