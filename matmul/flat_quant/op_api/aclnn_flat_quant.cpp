/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_flat_quant.cpp
 * \brief aclnn entry for the FlatQuant operator (parameter checks, executor build and output packing).
 */

#include "aclnn_flat_quant.h"
#include "aclnn_flat_quant_v2.h"
#include "aclnn_flat_quant_v3.h"
#include "flat_quant.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "flat_quant_op_util.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util_nn.h"
#include "common/inc/op_host/op_const_def_nn.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

namespace {
static constexpr int64_t INT4_NUMS_IN_INT32_SPACE = 8;
static constexpr int64_t GROUP_LIST_DENSE_DIM = 1;
static constexpr int64_t GROUP_LIST_SPARSE_DIM = 2;
static constexpr int64_t GROUP_LIST_SPARSE_TYPE = 2;
static constexpr int64_t MAX_GROUP_LIST_SIZE = 1024;
static constexpr int32_t DIM_NUM = 3;
static constexpr int32_t P_DIM_NUM = 2;
static constexpr const char* KRONECKER_MATRIX_EXPECTED_RANK = "2";
static constexpr int32_t SCALE_DIM_NUM = 1;
static constexpr int32_t INDEX_0 = 0;
static constexpr int32_t INDEX_1 = 1;
static constexpr int32_t INDEX_2 = 2;
static constexpr int32_t M_INDEX = INDEX_0;
static constexpr int32_t N1_INDEX = INDEX_1;
static constexpr int32_t N2_INDEX = INDEX_2;
static constexpr int32_t MAX_M_SIZE = 262144;
static constexpr int32_t MAX_N1_N2_SIZE = 256;
static constexpr int32_t DOUBLE_CEIL_SIZE = 64;
static constexpr int32_t HIF4_SCALE_LAST_DIM = 1;
static constexpr int32_t MXFP4_SCALE_LAST_DIM = 2;
static constexpr double ZERO = 0.0;
static constexpr double ONE = 1.0;
static constexpr double SIX = 6.0;
static constexpr double TWELVE = 12.0;
static constexpr double INT8_DST_TYPE_MAX = 127.0; // DAV_5162 int8 量化的 dst_type_max 固定值（与 arch51 tiling 一致）

static const std::initializer_list<op::DataType> EMPTY_LIST = {};

static const std::initializer_list<op::DataType> IN_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                          op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> GROUP_LIST_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT64};

static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32,
                                                                           op::DataType::DT_INT4};

// DAV_3510: int quantization only
static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_REGBASE = {
    op::DataType::DT_INT32, op::DataType::DT_INT4, op::DataType::DT_FLOAT4_E2M1};

// DAV_9201/DAV_9202 (v121) only: hif4 quantization (checked separately, not in REGBASE to keep DAV_3510 clean)
// hif4 dtype uses Ops::NN constants for legacy toolchain compatibility; older runtimes have no hif4 tensors, so the
// match simply misses
static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_HIF4 = {Ops::NN::DT_HIFLOAT4};

static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST_REGBASE = {op::DataType::DT_FLOAT,
                                                                                     op::DataType::DT_FLOAT8_E8M0};

static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST_HIF4 = {Ops::NN::DT_HIFLOAT4_SCALE};

// DAV_5162 (arch51): fp16 in, element-wise int8 out, fp32 scale; group_list 由 tiling 拒绝（仅支持 nullptr）
static const std::initializer_list<op::DataType> IN_DTYPE_SUPPORT_LIST_5162 = {op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_5162 = {op::DataType::DT_INT8};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_IN_SUPPORT_DTYPES = {
    {NpuArch::DAV_2201, &IN_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_3510, &IN_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_9201, &IN_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_9202, &IN_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_5162, &IN_DTYPE_SUPPORT_LIST_5162}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_GROUP_LIST_SUPPORT_DTYPES = {
    {NpuArch::DAV_2201, &GROUP_LIST_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_3510, &GROUP_LIST_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_9201, &GROUP_LIST_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_9202, &GROUP_LIST_DTYPE_SUPPORT_LIST}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_OUT_SUPPORT_DTYPES = {
    {NpuArch::DAV_2201, &OUT_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_3510, &OUT_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_9201, &OUT_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_9202, &OUT_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_5162, &OUT_DTYPE_SUPPORT_LIST_5162}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_SCALE_SUPPORT_DTYPES = {
    {NpuArch::DAV_2201, &SCALE_DTYPE_SUPPORT_LIST},
    {Ops::Base::DAV_3510, &SCALE_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_9201, &SCALE_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_9202, &SCALE_DTYPE_SUPPORT_LIST_REGBASE},
    {Ops::Base::DAV_5162, &SCALE_DTYPE_SUPPORT_LIST}};

static bool IsDoubleEqual(double a, double b) { return std::abs(a - b) <= std::numeric_limits<double>::epsilon(); }

static const std::initializer_list<op::DataType>& GetDtypeSupportList(
    const std::map<NpuArch, const std::initializer_list<op::DataType>*>& socSupportDtypes)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    auto found = socSupportDtypes.find(curArch);
    if (found != socSupportDtypes.end()) {
        return *(found->second);
    }
    const std::vector<const char*> ez3002Key = {"optype", "opskernel", "reason"};
    // Bind to a named local first; a temporary std::string would die at the end of the vector declaration and leave
    // .c_str() dangling
    const std::string ez3002Reason = "the current NPU arch " + std::to_string(static_cast<uint32_t>(curArch)) +
                                     " is not supported by this implementation; use a supported SoC";
    const std::vector<const char*> ez3002Value = {"FlatQuant", "AiCore", ez3002Reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ3002", ez3002Key, ez3002Value);
    return EMPTY_LIST;
}

static aclnnStatus Pack4BitOutputToInt32View(const aclTensor* out, const aclTensor*& outTensor,
                                             const op::DataType& outDtype, aclOpExecutor* executor)
{
    if (outDtype != op::DataType::DT_INT32) {
        OP_LOGD("aclnnFlatQuant output needs no packed int32 view, copy it directly.");
        return ACLNN_SUCCESS;
    }

    // INT4/mxfp4/hif4 outputs are 4-bit packed; create an INT32 view for ViewCopy.
    auto viewShape = out->GetViewShape();
    auto viewShapeDim = viewShape.GetDimNum();
    viewShape[viewShapeDim - 1] /= INT4_NUMS_IN_INT32_SPACE;
    auto outTemp = executor->CreateView(out, viewShape, out->GetViewOffset());
    CHECK_RET(outTemp != nullptr, ACLNN_ERR_INNER_NULLPTR);

    outTemp->SetDataType(DataType::DT_INT32);
    outTensor = outTemp;
    OP_LOGD("aclnnFlatQuant 4-bit output packed to int32 view for copy.");

    return ACLNN_SUCCESS;
}

static bool CheckSpecialIOShape(const aclTensor* x, const aclTensor* out, const op::DataType& outDtype)
{
    // output with data type int4/int32
    auto dimNum = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    OP_CHECK(
        dimNum == DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "x", std::to_string(x->GetViewShape().GetDimNum()).c_str(), "3"),
        return false);

    OP_CHECK(out->GetViewShape().GetDimNum() == DIM_NUM,
             OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "out",
                                          std::to_string(out->GetViewShape().GetDimNum()).c_str(), "3"),
             return false);

    // other dims should be same
    for (int64_t i = 0; i < dimNum - 1; ++i) {
        OP_CHECK(
            x->GetViewShape().GetDim(i) == out->GetViewShape().GetDim(i),
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "aclnnFlatQuant", "x", std::to_string(x->GetViewShape().GetDim(i)).c_str(),
                (std::string("dim [") + std::to_string(i) + "] of x is [" +
                 std::to_string(x->GetViewShape().GetDim(i)) + "], which must be the same as the corresponding dim [" +
                 std::to_string(out->GetViewShape().GetDim(i)) + "] of out")
                    .c_str()),
            return false);
    }

    // check last dim
    auto xLastDim = x->GetViewShape().GetDim(dimNum - 1);
    auto outLastDim = out->GetViewShape().GetDim(dimNum - 1);
    if (outDtype == op::DataType::DT_INT32) {
        OP_CHECK(
            xLastDim == outLastDim * INT4_NUMS_IN_INT32_SPACE,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "aclnnFlatQuant", "out", std::to_string(outLastDim).c_str(),
                (std::string("if outType is int32, the out last dim must be 1/8 of x last dim, but out last dim is [") +
                 std::to_string(outLastDim) + "] and x last dim is [" + std::to_string(xLastDim) + "]")
                    .c_str()),
            return false);
    } else {
        OP_CHECK(xLastDim == outLastDim,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                     "aclnnFlatQuant", "x", std::to_string(xLastDim).c_str(),
                     (std::string("if outType is int4, x last dim must be equal to out last dim, but x last dim is [") +
                      std::to_string(xLastDim) + "] and out last dim is [" + std::to_string(outLastDim) + "]")
                         .c_str()),
                 return false);
    }
    return true;
}

static bool CheckDim(const aclTensor* x, const aclTensor* kroneckerP1, const aclTensor* kroneckerP2,
                     const aclTensor* out, const aclTensor* quantScale)
{
    auto xShape = x->GetViewShape();
    auto p1Shape = kroneckerP1->GetViewShape();
    auto p2Shape = kroneckerP2->GetViewShape();
    auto outShape = out->GetViewShape();
    auto quantScaleShape = quantScale->GetViewShape();
    // 下方 kroneckerP2 的 dim0/dim1 取值（非 mxfp4/hif4 分支）依赖 p2 为 2D，故 rank 校验的条件必须与取值处的
    // 条件同口径；此前按 INT32/INT4 白名单放行，新增 out dtype（如 ascend5162 的 INT8）会绕过校验并对 1D
    // shape 做越界 GetDim(1)。mxfp4/hif4 允许 p2 为 [0,0] 占位，其 rank 校验在各自分支内单独做。
    if (out->GetDataType() != DataType::DT_FLOAT4_E2M1 && out->GetDataType() != Ops::NN::DT_HIFLOAT4) {
        OP_CHECK(p2Shape.GetDimNum() == P_DIM_NUM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "kroneckerP2",
                                              std::to_string(p2Shape.GetDimNum()).c_str(), "2"),
                 return false);
    }
    OP_CHECK(
        p1Shape.GetDimNum() == P_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "kroneckerP1", std::to_string(p1Shape.GetDimNum()).c_str(), "2"),
        return false);
    OP_CHECK(
        xShape.GetDimNum() == DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "x", std::to_string(x->GetViewShape().GetDimNum()).c_str(), "3"),
        return false);
    if (out->GetDataType() == DataType::DT_FLOAT4_E2M1 || out->GetDataType() == Ops::NN::DT_HIFLOAT4) {
        // mxfp4/hif4: out is 2D, scale is 3D
        OP_CHECK(outShape.GetDimNum() == P_DIM_NUM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "out",
                                              std::to_string(out->GetViewShape().GetDimNum()).c_str(), "2"),
                 return false);
        OP_CHECK(quantScaleShape.GetDimNum() == DIM_NUM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "quantScale",
                                              std::to_string(quantScaleShape.GetDimNum()).c_str(), "3"),
                 return false);
    } else {
        OP_CHECK(outShape.GetDimNum() == DIM_NUM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "out",
                                              std::to_string(out->GetViewShape().GetDimNum()).c_str(), "3"),
                 return false);
        OP_CHECK(quantScaleShape.GetDimNum() == SCALE_DIM_NUM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "quantScale",
                                              std::to_string(quantScaleShape.GetDimNum()).c_str(), "1"),
                 return false);
    }
    int64_t dimM = xShape.GetDim(M_INDEX);
    int64_t dimN1 = xShape.GetDim(N1_INDEX);
    int64_t dimN2 = xShape.GetDim(N2_INDEX);
    OP_CHECK(dimM > 0 && dimN1 > 0 && dimN2 > 0,
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnFlatQuant", "x", op::ToString(x->GetViewShape()).GetString(),
                                                   "x sizes (M, N1, N2) should all be greater than 0"),
             return false);
    OP_CHECK(dimM <= MAX_M_SIZE,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnFlatQuant", "x", std::to_string(dimM).c_str(),
                 (std::string("x dim0 (M) should not exceed ") + std::to_string(MAX_M_SIZE)).c_str()),
             return false);
    OP_CHECK(dimN1 <= MAX_N1_N2_SIZE,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnFlatQuant", "x", std::to_string(dimN1).c_str(),
                 (std::string("x dim1 (N1) should not exceed ") + std::to_string(MAX_N1_N2_SIZE)).c_str()),
             return false);
    OP_CHECK(dimN2 <= MAX_N1_N2_SIZE,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnFlatQuant", "x", std::to_string(dimN2).c_str(),
                 (std::string("x dim2 (N2) should not exceed ") + std::to_string(MAX_N1_N2_SIZE)).c_str()),
             return false);
    if (out->GetDataType() == op::DataType::DT_INT32) {
        OP_CHECK(dimN2 % INT4_NUMS_IN_INT32_SPACE == 0,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                     "aclnnFlatQuant", "x", std::to_string(dimN2).c_str(),
                     (std::string("if outType is int32, x last dim must be divisible by ") +
                      std::string(std::to_string(INT4_NUMS_IN_INT32_SPACE)))
                         .c_str()),
                 return false);
    } else {
        OP_CHECK(
            dimN2 % P_DIM_NUM == 0,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "aclnnFlatQuant", "x", std::to_string(dimN2).c_str(),
                (std::string("x last dim must be divisible by ") + std::string(std::to_string(P_DIM_NUM))).c_str()),
            return false);
    }
    OP_CHECK(p1Shape.GetDim(INDEX_0) == dimN1 && p1Shape.GetDim(INDEX_1) == dimN1,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnFlatQuant", "kroneckerP1",
                 (std::to_string(p1Shape.GetDim(INDEX_0)) + ", " + std::to_string(p1Shape.GetDim(INDEX_1))).c_str(),
                 (std::string("dim0 and dim1 of kroneckerP1 should be the same as dim1 of x, which is ") +
                  std::to_string(dimN1))
                     .c_str()),
             return false);
    if (out->GetDataType() != DataType::DT_FLOAT4_E2M1 && out->GetDataType() != Ops::NN::DT_HIFLOAT4) {
        OP_CHECK(p2Shape.GetDim(INDEX_0) == dimN2 && p2Shape.GetDim(INDEX_1) == dimN2,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                     "aclnnFlatQuant", "kroneckerP2",
                     (std::to_string(p2Shape.GetDim(INDEX_0)) + ", " + std::to_string(p2Shape.GetDim(INDEX_1))).c_str(),
                     (std::string("dim0 and dim1 of kroneckerP2 should be the same as dim2 of x, which is ") +
                      std::to_string(dimN2))
                         .c_str()),
                 return false);
    }
    OP_CHECK(quantScaleShape.GetDim(INDEX_0) == dimM,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "quantScale",
                                                      std::to_string(quantScaleShape.GetDim(INDEX_0)).c_str(),
                                                      "dim0 of quantScale should be the same as dim0 of x"),
             return false);

    // hif4/mxfp4: validate the dim values of out and quantScale, plus the shape of p2
    if (out->GetDataType() == DataType::DT_FLOAT4_E2M1 || out->GetDataType() == Ops::NN::DT_HIFLOAT4) {
        // p2: aligned with tiling CheckShapes, [0,0] (hasP2=false) or 2D [N,N] is allowed
        bool isP2ZeroShape = (p2Shape.GetDimNum() >= P_DIM_NUM && p2Shape.GetDim(INDEX_0) == 0 &&
                              p2Shape.GetDim(INDEX_1) == 0);
        if (!isP2ZeroShape) {
            OP_CHECK(p2Shape.GetDimNum() == P_DIM_NUM,
                     OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnFlatQuant", "kroneckerP2",
                                                  std::to_string(p2Shape.GetDimNum()).c_str(),
                                                  KRONECKER_MATRIX_EXPECTED_RANK),
                     return false);
            OP_CHECK(
                p2Shape.GetDim(INDEX_0) == dimN2 && p2Shape.GetDim(INDEX_1) == dimN2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    "aclnnFlatQuant", "kroneckerP2",
                    (std::to_string(p2Shape.GetDim(INDEX_0)) + ", " + std::to_string(p2Shape.GetDim(INDEX_1))).c_str(),
                    "dim0 and dim1 of kroneckerP2 should be the same as dim2 of x"),
                return false);
        }
        // out: [M, N1*N2] for both mxfp4 and hif4 (element count, 4-bit packing handled by framework)
        OP_CHECK(outShape.GetDim(INDEX_0) == dimM,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "out",
                                                          std::to_string(outShape.GetDim(INDEX_0)).c_str(),
                                                          "dim0 of out should be the same as dim0 of x"),
                 return false);
        int64_t expectedOutDim1 = dimN1 * dimN2;
        OP_CHECK(outShape.GetDim(INDEX_1) == expectedOutDim1,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "out",
                                                          std::to_string(outShape.GetDim(INDEX_1)).c_str(),
                                                          "dim1 of out should be x dim1 * x dim2"),
                 return false);
        // quantScale: [M, ceil(N1*N2/64), lastDim], lastDim=1(hif4)/2(mxfp4)
        int64_t expectedScaleDim1 = (dimN1 * dimN2 + DOUBLE_CEIL_SIZE - 1) / DOUBLE_CEIL_SIZE;
        OP_CHECK(quantScaleShape.GetDim(INDEX_1) == expectedScaleDim1,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "quantScale",
                                                          std::to_string(quantScaleShape.GetDim(INDEX_1)).c_str(),
                                                          "dim1 of quantScale should be ceil(x dim1 * x dim2 / 64)"),
                 return false);
        int64_t expectedScaleLastDim = (out->GetDataType() == Ops::NN::DT_HIFLOAT4) ? HIF4_SCALE_LAST_DIM :
                                                                                      MXFP4_SCALE_LAST_DIM;
        OP_CHECK(quantScaleShape.GetDim(INDEX_2) == expectedScaleLastDim,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "quantScale",
                                                          std::to_string(quantScaleShape.GetDim(INDEX_2)).c_str(),
                                                          "dim2 of quantScale should be 1 for hif4 or 2 for mxfp4"),
                 return false);
    }

    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* kroneckerP1, const aclTensor* kroneckerP2,
                       const aclTensor* out, const aclTensor* quantScale)
{
    // Validate dimension limits.
    OP_CHECK(CheckDim(x, kroneckerP1, kroneckerP2, out, quantScale),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "check input / output shape failed; propagate lower-layer first error"),
             return false);

    auto outputDtype = out->GetDataType();
    if (outputDtype != DataType::DT_FLOAT4_E2M1 && outputDtype != Ops::NN::DT_HIFLOAT4) {
        OP_CHECK(CheckSpecialIOShape(x, out, outputDtype),
                 OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                        "check output shape failed; propagate lower-layer first error"),
                 return false);
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* out, const aclTensor* quantScale)
{
    auto xFormat = x->GetStorageFormat();
    auto outFormat = out->GetStorageFormat();
    auto quantScaleFormat = quantScale->GetStorageFormat();
    bool noSupportFormat = ((xFormat == Format::FORMAT_FRACTAL_NZ) || (outFormat == Format::FORMAT_FRACTAL_NZ) ||
                            (quantScaleFormat == Format::FORMAT_FRACTAL_NZ));
    if (noSupportFormat) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            "aclnnFlatQuant", "x,out,quantScale",
            (std::string(op::ToString(xFormat).GetString()) + ", " + op::ToString(outFormat).GetString() + ", " +
             op::ToString(quantScaleFormat).GetString())
                .c_str(),
            "only ND format is supported");
        return false;
    }
    return true;
}

static bool CheckNotNull(const char* opName, const aclTensor* x, const aclTensor* kroneckerP1,
                         const aclTensor* kroneckerP2, const aclTensor* out, const aclTensor* quantScale)
{
    OP_CHECK(x != nullptr, flat_quant_util::ReportNullPointerError(opName, "x"), return false);
    OP_CHECK(kroneckerP1 != nullptr, flat_quant_util::ReportNullPointerError(opName, "kroneckerP1"), return false);
    OP_CHECK(kroneckerP2 != nullptr, flat_quant_util::ReportNullPointerError(opName, "kroneckerP2"), return false);
    OP_CHECK(out != nullptr, flat_quant_util::ReportNullPointerError(opName, "out"), return false);
    OP_CHECK(quantScale != nullptr, flat_quant_util::ReportNullPointerError(opName, "quantScale"), return false);
    return true;
}

static bool CheckOutDtypeValid(const aclTensor* out)
{
    auto outDtype = out->GetDataType();
    auto outList = GetDtypeSupportList(SOC_OUT_SUPPORT_DTYPES);
    if (std::find(outList.begin(), outList.end(), outDtype) != outList.end()) {
        return true;
    }
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    // hif4 is only supported on DAV_9201/DAV_9202 (v121); check separately to keep other arch list clean.
    if ((curArch == Ops::Base::DAV_9201 || curArch == Ops::Base::DAV_9202) &&
        std::find(OUT_DTYPE_SUPPORT_LIST_HIF4.begin(), OUT_DTYPE_SUPPORT_LIST_HIF4.end(), outDtype) !=
            OUT_DTYPE_SUPPORT_LIST_HIF4.end()) {
        return true;
    }
    // Build the full supported list string for the error message (include hif4 for v121).
    std::string fullListStr = "[";
    bool isFirst = true;
    auto appendDtypeStr = [&fullListStr, &isFirst](const std::initializer_list<op::DataType>& dtypeList) {
        for (auto dtype : dtypeList) {
            if (!isFirst) {
                fullListStr += ",";
            }
            fullListStr += op::ToString(dtype).GetString();
            isFirst = false;
        }
    };
    appendDtypeStr(outList);
    if (curArch == Ops::Base::DAV_9201 || curArch == Ops::Base::DAV_9202) {
        appendDtypeStr(OUT_DTYPE_SUPPORT_LIST_HIF4);
    }
    fullListStr += "]";
    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
        "aclnnFlatQuant", "out", op::ToString(outDtype).GetString(),
        (std::string("the dtype of out must be in the dtype support list ") + fullListStr).c_str());
    return false;
}

static bool CheckScaleDtypeValid(const aclTensor* quantScale, const aclTensor* out)
{
    auto outDtype = out->GetDataType();
    auto scaleDtype = quantScale->GetDataType();
    const std::initializer_list<op::DataType>* scaleList = &GetDtypeSupportList(SOC_SCALE_SUPPORT_DTYPES);
    if (outDtype == Ops::NN::DT_HIFLOAT4) {
        scaleList = &SCALE_DTYPE_SUPPORT_LIST_HIF4;
    }
    OP_CHECK(std::find(scaleList->begin(), scaleList->end(), scaleDtype) != scaleList->end(),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 "aclnnFlatQuant", "quantScale", op::ToString(scaleDtype).GetString(),
                 (std::string("the dtype of quantScale must be in the dtype support list ") +
                  op::ToString(*scaleList).GetString())
                     .c_str()),
             return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* kroneckerP1, const aclTensor* kroneckerP2,
                            const aclTensor* out, const aclTensor* quantScale)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, GetDtypeSupportList(SOC_IN_SUPPORT_DTYPES), return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(kroneckerP1, GetDtypeSupportList(SOC_IN_SUPPORT_DTYPES), return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(kroneckerP2, GetDtypeSupportList(SOC_IN_SUPPORT_DTYPES), return false);

    if (!CheckOutDtypeValid(out)) {
        return false;
    }
    if (!CheckScaleDtypeValid(quantScale, out)) {
        return false;
    }
    OP_CHECK_DTYPE_NOT_SAME(x, kroneckerP1, return false);
    OP_CHECK_DTYPE_NOT_SAME(x, kroneckerP2, return false);
    return true;
}

static bool CheckRatioValid(double clipRatio)
{
    OP_CHECK(clipRatio > ZERO && clipRatio <= ONE,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnFlatQuant", "clipRatio", std::to_string(clipRatio).c_str(),
                                                   "clipRatio must be within the range of (0,1]"),
             return false);
    return true;
}

static bool CheckMaxValid(double dstTypeMax)
{
    // DAV_5162 int8 量化：dst_type_max 仅 0（默认 127）或 127；其余 SoC（4-bit 家族）：0 或 [6, 12]。
    // NaN 在两种正向判定下均为假 ⇒ 拒绝（与 clipRatio 校验口径一致）
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool valid = (curArch == Ops::Base::DAV_5162) ?
                     (IsDoubleEqual(dstTypeMax, ZERO) || IsDoubleEqual(dstTypeMax, INT8_DST_TYPE_MAX)) :
                     (IsDoubleEqual(dstTypeMax, ZERO) || (dstTypeMax >= SIX && dstTypeMax <= TWELVE));
    OP_CHECK(valid,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnFlatQuant", "dstTypeMax", std::to_string(dstTypeMax).c_str(),
                                                   "dstTypeMax must be 0 or in range [6, 12] (ascend5162: 0 or 127)"),
             return false);
    return true;
}

static aclnnStatus CheckParams(const char* opName, const aclTensor* x, const aclTensor* kroneckerP1,
                               const aclTensor* kroneckerP2, const aclTensor* out, const aclTensor* quantScale)
{
    CHECK_RET(CheckNotNull(opName, x, kroneckerP1, kroneckerP2, out, quantScale), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, kroneckerP1, kroneckerP2, out, quantScale), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, kroneckerP1, kroneckerP2, out, quantScale), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, out, quantScale), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static bool CheckGroupList(const aclTensor* groupListOptional, int64_t groupListType)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch == Ops::Base::DAV_3510 || curArch == Ops::Base::DAV_9201 || curArch == Ops::Base::DAV_9202 ||
        curArch == Ops::Base::DAV_5162) {
        OP_CHECK(groupListOptional == nullptr,
                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnFlatQuant", "groupListOptional",
                                                          "for ascend950, groupListOptional only supports nullptr"),
                 return false);
    }
    if (curArch == NpuArch::DAV_2201 && groupListOptional != nullptr) {
        OP_CHECK(groupListType >= 0 && groupListType <= GROUP_LIST_SPARSE_TYPE,
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnFlatQuant", "groupListType",
                                                       std::to_string(groupListType).c_str(),
                                                       "groupListType must be one of [0, 1, 2]"),
                 return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(groupListOptional, GetDtypeSupportList(SOC_GROUP_LIST_SUPPORT_DTYPES), return false);
        auto groupListShape = groupListOptional->GetViewShape();
        if (groupListType == GROUP_LIST_SPARSE_TYPE) {
            OP_CHECK(groupListShape.GetDimNum() == GROUP_LIST_SPARSE_DIM &&
                         groupListShape.GetDim(INDEX_1) == GROUP_LIST_SPARSE_DIM,
                     OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnFlatQuant", "groupListOptional",
                                                           op::ToString(groupListShape).GetString(),
                                                           "shape should be [G, 2] when groupListType is 2"),
                     return false);
        } else {
            OP_CHECK(groupListShape.GetDimNum() == GROUP_LIST_DENSE_DIM,
                     OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnFlatQuant", "groupListOptional",
                                                           op::ToString(groupListShape).GetString(),
                                                           "shape should be [G] when groupListType is 0 or 1"),
                     return false);
        }
        OP_CHECK(groupListShape.GetDim(0) <= MAX_GROUP_LIST_SIZE,
                 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnFlatQuant", "groupListOptional",
                                                          std::to_string(groupListShape.GetDim(0)).c_str(),
                                                          "dim0 should be less than or equal to 1024"),
                 return false);
    }
    return true;
}
}; // namespace

aclnnStatus aclnnFlatQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* kroneckerP1,
                                           const aclTensor* kroneckerP2, double clipRatio, aclTensor* out,
                                           aclTensor* quantScale, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFlatQuant, DFX_IN(x, kroneckerP1, kroneckerP2, clipRatio), DFX_OUT(out, quantScale));
    // Boilerplate: create the OpExecutor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Boilerplate: parameter checks.
    auto ret = CheckParams("aclnnFlatQuant", x, kroneckerP1, kroneckerP2, out, quantScale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(CheckRatioValid(clipRatio), ACLNN_ERR_PARAM_INVALID);

    // Make x contiguous if it is not.
    auto selfContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p1Contiguous = l0op::Contiguous(kroneckerP1, uniqueExecutor.get());
    CHECK_RET(p1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p2Contiguous = l0op::Contiguous(kroneckerP2, uniqueExecutor.get());
    CHECK_RET(p2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto outputDtype = out->GetDataType();
    std::tuple<aclTensor*, aclTensor*> result = l0op::FlatQuant(selfContiguous, p1Contiguous, p2Contiguous, nullptr,
                                                                static_cast<float>(clipRatio), outputDtype, 0.0f, 0,
                                                                out, quantScale, uniqueExecutor.get());

    const aclTensor* resultTensor = std::get<0>(result);
    const aclTensor* quantScaleTensor = std::get<1>(result);
    CHECK_RET(resultTensor != nullptr && quantScaleTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 4-bit outputs (INT4/mxfp4/hif4) need an INT32 view, 8 4-bit elements packed into 1 INT32.
    auto outDtype = out->GetDataType();
    const aclTensor* outTensor = resultTensor;
    ret = Pack4BitOutputToInt32View(resultTensor, outTensor, outDtype, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto outResult = l0op::ViewCopy(outTensor, out, uniqueExecutor.get());
    OP_CHECK(outResult != nullptr,
             OP_LOGE_WITHOUT_REPORT("aclnnFlatQuant",
                                    "l0op::ViewCopy failed for out; check the executor state and output storage"),
             return ACLNN_ERR_PARAM_INVALID);
    auto scaleResult = l0op::ViewCopy(quantScaleTensor, quantScale, uniqueExecutor.get());
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Boilerplate: get the workspace size needed for the computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // Transfer the executor held by uniqueExecutor to executor.
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlatQuantV2GetWorkspaceSize(const aclTensor* x, const aclTensor* kroneckerP1,
                                             const aclTensor* kroneckerP2, double clipRatio, double dstTypeMax,
                                             aclTensor* out, aclTensor* quantScale, uint64_t* workspaceSize,
                                             aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFlatQuantV2, DFX_IN(x, kroneckerP1, kroneckerP2, clipRatio, dstTypeMax),
                   DFX_OUT(out, quantScale));
    // Boilerplate: create the OpExecutor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Boilerplate: parameter checks.
    auto ret = CheckParams("aclnnFlatQuantV2", x, kroneckerP1, kroneckerP2, out, quantScale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(CheckRatioValid(clipRatio), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckMaxValid(dstTypeMax), ACLNN_ERR_PARAM_INVALID);

    // Make x contiguous if it is not.
    auto selfContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p1Contiguous = l0op::Contiguous(kroneckerP1, uniqueExecutor.get());
    CHECK_RET(p1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p2Contiguous = l0op::Contiguous(kroneckerP2, uniqueExecutor.get());
    CHECK_RET(p2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto outputDtype = out->GetDataType();
    std::tuple<aclTensor*, aclTensor*> result = l0op::FlatQuant(
        selfContiguous, p1Contiguous, p2Contiguous, nullptr, static_cast<float>(clipRatio), outputDtype,
        static_cast<float>(dstTypeMax), 0, out, quantScale, uniqueExecutor.get());

    const aclTensor* resultTensor = std::get<0>(result);
    const aclTensor* quantScaleTensor = std::get<1>(result);
    CHECK_RET(resultTensor != nullptr && quantScaleTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 4-bit outputs (INT4/mxfp4/hif4) need an INT32 view, 8 4-bit elements packed into 1 INT32.
    auto outDtype = out->GetDataType();
    const aclTensor* outTensor = resultTensor;
    ret = Pack4BitOutputToInt32View(resultTensor, outTensor, outDtype, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto outResult = l0op::ViewCopy(outTensor, out, uniqueExecutor.get());
    OP_CHECK(outResult != nullptr,
             OP_LOGE_WITHOUT_REPORT("aclnnFlatQuant",
                                    "l0op::ViewCopy failed for out; check the executor state and output storage"),
             return ACLNN_ERR_PARAM_INVALID);
    auto scaleResult = l0op::ViewCopy(quantScaleTensor, quantScale, uniqueExecutor.get());
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Boilerplate: get the workspace size needed for the computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // Transfer the executor held by uniqueExecutor to executor.
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlatQuantV3GetWorkspaceSize(const aclTensor* x, const aclTensor* kroneckerP1,
                                             const aclTensor* kroneckerP2, const aclTensor* groupListOptional,
                                             double clipRatio, double dstTypeMax, int64_t groupListType, aclTensor* out,
                                             aclTensor* quantScale, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFlatQuantV3,
                   DFX_IN(x, kroneckerP1, kroneckerP2, groupListOptional, clipRatio, dstTypeMax, groupListType),
                   DFX_OUT(out, quantScale));
    // Boilerplate: create the OpExecutor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Boilerplate: parameter checks.
    auto ret = CheckParams("aclnnFlatQuantV3", x, kroneckerP1, kroneckerP2, out, quantScale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(CheckRatioValid(clipRatio), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckMaxValid(dstTypeMax), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckGroupList(groupListOptional, groupListType), ACLNN_ERR_PARAM_INVALID);

    // Make x contiguous if it is not.
    auto selfContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p1Contiguous = l0op::Contiguous(kroneckerP1, uniqueExecutor.get());
    CHECK_RET(p1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto p2Contiguous = l0op::Contiguous(kroneckerP2, uniqueExecutor.get());
    CHECK_RET(p2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (groupListOptional != nullptr) {
        groupListOptional = l0op::Contiguous(groupListOptional, uniqueExecutor.get());
        CHECK_RET(groupListOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto outputDtype = out->GetDataType();
    std::tuple<aclTensor*, aclTensor*> result = l0op::FlatQuant(
        selfContiguous, p1Contiguous, p2Contiguous, groupListOptional, static_cast<float>(clipRatio), outputDtype,
        static_cast<float>(dstTypeMax), groupListType, out, quantScale, uniqueExecutor.get());

    const aclTensor* resultTensor = std::get<0>(result);
    const aclTensor* quantScaleTensor = std::get<1>(result);
    CHECK_RET(resultTensor != nullptr && quantScaleTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 4-bit outputs (INT4/mxfp4/hif4) need an INT32 view, 8 4-bit elements packed into 1 INT32.
    const aclTensor* outTensor = resultTensor;
    ret = Pack4BitOutputToInt32View(resultTensor, outTensor, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto outResult = l0op::ViewCopy(outTensor, out, uniqueExecutor.get());
    OP_CHECK(outResult != nullptr,
             OP_LOGE_WITHOUT_REPORT("aclnnFlatQuant",
                                    "l0op::ViewCopy failed for out; check the executor state and output storage"),
             return ACLNN_ERR_PARAM_INVALID);
    auto scaleResult = l0op::ViewCopy(quantScaleTensor, quantScale, uniqueExecutor.get());
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Boilerplate: get the workspace size needed for the computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // Transfer the executor held by uniqueExecutor to executor.
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlatQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlatQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnFlatQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlatQuantV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnFlatQuantV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlatQuantV3);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
