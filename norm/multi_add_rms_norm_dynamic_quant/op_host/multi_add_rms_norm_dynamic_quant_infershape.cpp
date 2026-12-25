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
 * \file multi_add_rms_norm_dynamic_quant_infershape.cpp
 * \brief
 */
#include <sstream>
#include <string>
#include <vector>
#include "register/op_def_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "platform/platform_info.h"

using namespace ge;

namespace ops {

static constexpr int X1_IDX = 0;
static constexpr int X2_IDX = 1;
static constexpr int GAMMA_IDX = 2;
static constexpr int SMOOTH1_IDX = 3;
static constexpr int SMOOTH2_IDX = 4;

static constexpr int Y1_IDX = 0;
static constexpr int Y2_IDX = 1;
static constexpr int X_IDX = 2;
static constexpr int Y_IDX = 3;
static constexpr int OUT_SCALE1_IDX = 4;
static constexpr int OUT_SCALE2_IDX = 5;

static bool InferReduceShape(const gert::Shape* xShape, const gert::Shape* gammaShape, gert::Shape* reduceShape)
{
    size_t xDimNum = xShape->GetDimNum();
    size_t gammaDimNum = gammaShape->GetDimNum();
    // 保护必须在相减之前:size_t 下溢会把 SetDimNum 的入参变成天文数字 → GeShape 分配巨型维度数组 → bad_alloc
    OP_CHECK_IF(xDimNum < gammaDimNum, OP_LOGD("InferReduceShape", "Get invalid x and gamma DimNum"), return false);
    // 全部维都被归约(1 维 x + 1 维 gamma)时契约要求 scale 形状为 [1] 而非 0 维标量
    // (README 输出表与 legacy tiling 的 scale1==(1,) 校验)。
    if (xDimNum == gammaDimNum) {
        reduceShape->SetDimNum(1);
        reduceShape->SetDim(0, 1);
        return true;
    }
    reduceShape->SetDimNum(xDimNum - gammaDimNum);

    int64_t xDimValue = 0;

    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        xDimValue = xShape->GetDim(i);
        reduceShape->SetDim(i, xDimValue);
    }
    OP_LOGI("InferShape4MultiAddRmsNormDynamicQuant", "reduceShape built, dimNum=%zu", xDimNum - gammaDimNum);
    return true;
}

static bool CheckOptionalShapeExisting(const gert::Shape* smoothShape)
{
    OP_CHECK_IF(nullptr == smoothShape, OP_LOGD("CheckOptionalShapeExisting", "Get nullptr smoothShape"), return false);
    int64_t smoothShapeSize = smoothShape->GetShapeSize();
    OP_CHECK_IF((smoothShapeSize <= 0), OP_LOGD("CheckOptionalShapeExisting", "Get empty smoothShape"), return false);
    return true;
}

static ge::graphStatus InferShape4MultiAddRmsNormDynamicQuant(gert::InferShapeContext* context)
{
    OP_LOGI(context, "Begin to do InferShape4MultiAddRmsNormDynamicQuant");

    const auto inputInfo = context->GetIrInputInstanceInfo(0);
    if (inputInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t x1Num = inputInfo->GetInstanceNum();

    // get input shapes
    // 按 IR 索引取,不要用 GetInputShape(IR_IDX + x1Num - 1) 手算展平偏移:
    // GE 的 create_dynamic_input_x1() 会把动态输入【追加到静态输入之后】(实测端口序 x2,gamma,x1),
    // 手算偏移会把 x2/gamma 取反 → InferReduceShape 拿到 x=[64]/gamma=[4,64]。
    const gert::Shape* x2Shape = context->GetRequiredInputShape(X2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    const gert::Shape* gammaShape = context->GetRequiredInputShape(GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);
    // get output shapes
    gert::Shape* y1Shape = context->GetOutputShape(Y1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    gert::Shape* y2Shape = context->GetOutputShape(Y2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    gert::Shape* xShape = context->GetOutputShape(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* outScale1Shape = context->GetOutputShape(OUT_SCALE1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outScale1Shape);
    gert::Shape* outScale2Shape = context->GetOutputShape(OUT_SCALE2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outScale2Shape);

    *y1Shape = *x2Shape;
    *xShape = *x2Shape;
    *yShape = *x2Shape;

    const gert::Shape* smooth1Shape = context->GetOptionalInputShape(SMOOTH1_IDX);
    bool smooth1Exist = CheckOptionalShapeExisting(smooth1Shape);
    const gert::Shape* smooth2Shape = context->GetOptionalInputShape(SMOOTH2_IDX);
    bool smooth2Exist = CheckOptionalShapeExisting(smooth2Shape);

    // RegBase(Ascend950/350/960DT/960PR) 走独立分支并直接返回; 平台 ini 无 Arch_type 字段(soc_info.arch_type=-1),
    // 故按 short_soc_version 判定; 拿不到 platform 或其它 soc 走下方原有逻辑。
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    bool isRegbase = (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
                          platformInfo, optionalInfo) == ge::GRAPH_SUCCESS) &&
                     (platformInfo.str_info.short_soc_version == "Ascend950" ||
                      platformInfo.str_info.short_soc_version == "Ascend350" ||
                      platformInfo.str_info.short_soc_version == "Ascend960DT" ||
                      platformInfo.str_info.short_soc_version == "Ascend960PR");
    if (isRegbase) {
        // A5 专属: 未知 rank(-2)/未知维(-1) 的 smooth 视为已连接(GEIR 动态 rank 不再误判 onlyScale2);
        // 其余 soc 沿用上方原有口径, 行为不变。
        smooth1Exist = smooth1Exist || ((smooth1Shape != nullptr) && (Ops::Base::IsUnknownRank(*smooth1Shape) ||
                                                                      Ops::Base::IsUnknownShape(*smooth1Shape)));
        smooth2Exist = smooth2Exist || ((smooth2Shape != nullptr) && (Ops::Base::IsUnknownRank(*smooth2Shape) ||
                                                                      Ops::Base::IsUnknownShape(*smooth2Shape)));
        // gamma 与 smooth 一致性校验交给 regbase tiling(CheckInputShapeValue);此处不做以避免 GE 图 prepare
        // 阶段 optional smooth 占位/索引 shape 误判(对齐姊妹算子 add_rms_norm_dynamic_quant 的 infershape)。
        bool onlyScale2 = (!smooth1Exist) && smooth2Exist;
        OP_CHECK_IF(
            onlyScale2,
            OP_LOGE(context->GetNodeName(), "Dynamic MultiAddRmsNormDynamicQuant Not support only have scale2."),
            return ge::GRAPH_FAILED);
        // GE 图编译期未知 rank:提前设输出 shape 并 return,否则 InferReduceShape 用未知 rank 误算、tiling 见未知 rank
        // 挂。
        if (Ops::Base::IsUnknownRank(*x2Shape) || Ops::Base::IsUnknownRank(*gammaShape)) {
            Ops::Base::SetUnknownRank(*outScale1Shape);
            if (smooth2Exist) {
                *outScale2Shape = *outScale1Shape;
                *y2Shape = *x2Shape;
            } else {
                *y2Shape = gert::Shape({1});
                *outScale2Shape = gert::Shape({1});
            }
            OP_LOGI(context, "End to do InferShape4MultiAddRmsNormDynamicQuant with unknown rank.");
            return ge::GRAPH_SUCCESS;
        }
        // 与 regbase tiling 的 CheckInputShapeDim/SetInputParams 对齐: x1/x2 rank 不超过 8、gamma 必须
        // 1 维、归约轴(末维)长度必须大于 0。非法输入在 Host 推理门即拒绝, 不推迟到 tiling。
        // 未知维(-1)无法判定取值, 跳过, 由运行期 tiling 以具体形状再校验。
        constexpr size_t MAX_INPUT_RANK = 8;
        for (int64_t i = 0; i < x1Num; i++) {
            const gert::Shape* x1Shape = context->GetDynamicInputShape(X1_IDX, i);
            OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
            if (Ops::Base::IsUnknownRank(*x1Shape)) {
                continue;
            }
            OP_CHECK_IF(x1Shape->GetDimNum() < 1 || x1Shape->GetDimNum() > MAX_INPUT_RANK,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x1",
                                                                 std::to_string(x1Shape->GetDimNum()),
                                                                 "The shape dims of x1 should not be greater than 8"),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(
            x2Shape->GetDimNum() < 1 || x2Shape->GetDimNum() > MAX_INPUT_RANK,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x2", std::to_string(x2Shape->GetDimNum()),
                                                     "The shape dims of x2 should not be greater than 8"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            gammaShape->GetDimNum() != 1,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "gamma",
                                                     std::to_string(gammaShape->GetDimNum()), "must be 1-dimensional"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(x2Shape->GetDim(x2Shape->GetDimNum() - 1) == 0 || gammaShape->GetDim(0) == 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x1", "0",
                                                          "the last dim (reduce axis) must be greater than 0"),
                    return ge::GRAPH_FAILED);
        // rank(x2) < rank(gamma) 时 InferReduceShape 返回 false 且不写 outScale1Shape,
        // 丢弃返回值会让错误推迟到 tiling 才报, 故在此收成显式失败。
        OP_CHECK_IF(!InferReduceShape(x2Shape, gammaShape, outScale1Shape),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x2", "lower than gamma",
                                                             "rank of x2 must not be less than rank of gamma"),
                    return ge::GRAPH_FAILED);
        if (smooth2Exist) {
            *y2Shape = *x2Shape;
            *outScale2Shape = *outScale1Shape;
        } else {
            *y2Shape = gert::Shape({1});
            *outScale2Shape = gert::Shape({1});
        }
        OP_LOGI(context, "End to do InferShape4MultiAddRmsNormDynamicQuant (Ascend950/Ascend350)");
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(smooth1Exist && (*gammaShape != *smooth1Shape),
                OP_LOGE(context->GetNodeName(), "GammaShape is not the same as smooth1Shape."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(smooth2Exist && (*gammaShape != *smooth2Shape),
                OP_LOGE(context->GetNodeName(), "GammaShape is not the same as smooth2Shape."),
                return ge::GRAPH_FAILED);

    bool isOnlyExistSmooth2 = (!smooth1Exist) && smooth2Exist;
    OP_CHECK_IF(isOnlyExistSmooth2,
                OP_LOGE(context->GetNodeName(), "Dynamic MultiAddRmsNormDynamicQuant Not support only have scale2."),
                return ge::GRAPH_FAILED);
    // 与 Ascend950 分支一致: rank(x2) < rank(gamma) 时 InferReduceShape 返回 false 且不写
    // outScale1Shape, 丢弃返回值会让 scale1 形状未写入而错误推迟到 tiling, 故收成显式失败。
    OP_CHECK_IF(!InferReduceShape(x2Shape, gammaShape, outScale1Shape),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x2", "lower than gamma",
                                                         "rank of x2 must not be less than rank of gamma"),
                return ge::GRAPH_FAILED);
    if (smooth2Exist) {
        *y2Shape = *x2Shape;
        *outScale2Shape = *outScale1Shape;
    } else {
        *y2Shape = gert::Shape({1});
        *outScale2Shape = gert::Shape({1});
    }
    OP_LOGI(context, "End to do InferShape4MultiAddRmsNormDynamicQuant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4MultiAddRmsNormDynamicQuant(gert::InferDataTypeContext* context)
{
    // 输入 dtype 一致性契约(README: x2/gamma/smooth 与 x1 同型, tiling CheckInputDtype 同):
    // 在 Host 推理门先行拒绝, 不推迟到 tiling。可选输入未连接时报 DT_UNDEFINED, 跳过。
    const auto x1InstanceInfo = context->GetIrInputInstanceInfo(X1_IDX);
    OP_CHECK_IF(x1InstanceInfo == nullptr || x1InstanceInfo->GetInstanceNum() == 0,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x1"), return ge::GRAPH_FAILED);
    const ge::DataType x1Dtype = context->GetDynamicInputDataType(X1_IDX, 0);
    const ge::DataType x2Dtype = context->GetRequiredInputDataType(X2_IDX);
    const ge::DataType gammaDtype = context->GetRequiredInputDataType(GAMMA_IDX);
    OP_CHECK_IF((x1Dtype != x2Dtype) || (x1Dtype != gammaDtype),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x1, x2 and gamma", "mismatched",
                                                       "The dtypes of x1, x2 and gamma should be the same"),
                return ge::GRAPH_FAILED);
    for (int64_t i = 1; i < x1InstanceInfo->GetInstanceNum(); i++) {
        OP_CHECK_IF(context->GetDynamicInputDataType(X1_IDX, i) != x1Dtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x1", "mismatched",
                                                           "all x1 tensors must share one dtype"),
                    return ge::GRAPH_FAILED);
    }
    const ge::DataType smooth1Dtype = context->GetOptionalInputDataType(SMOOTH1_IDX);
    OP_CHECK_IF(smooth1Dtype != ge::DT_UNDEFINED && smooth1Dtype != x1Dtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "x1 and smooth_scale1", "mismatched",
                    "The dtypes of x1 and smooth_scale1 should be the same when smooth_scale1 is existed"),
                return ge::GRAPH_FAILED);
    const ge::DataType smooth2Dtype = context->GetOptionalInputDataType(SMOOTH2_IDX);
    OP_CHECK_IF(smooth2Dtype != ge::DT_UNDEFINED && smooth2Dtype != x1Dtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "x1 and smooth_scale2", "mismatched",
                    "The dtypes of x1 and smooth_scale2 should be the same when smooth_scale2 is existed"),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(Y1_IDX, DT_INT8);
    context->SetOutputDataType(Y2_IDX, DT_INT8);
    context->SetOutputDataType(X_IDX, x1Dtype);
    context->SetOutputDataType(Y_IDX, x1Dtype);
    context->SetOutputDataType(OUT_SCALE1_IDX, DT_FLOAT);
    context->SetOutputDataType(OUT_SCALE2_IDX, DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultiAddRmsNormDynamicQuant)
    .InferShape(InferShape4MultiAddRmsNormDynamicQuant)
    .InferDataType(InferDataType4MultiAddRmsNormDynamicQuant);
} // namespace ops
