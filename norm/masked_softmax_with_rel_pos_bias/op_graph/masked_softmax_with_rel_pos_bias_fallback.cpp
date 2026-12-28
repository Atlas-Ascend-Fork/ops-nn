/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_fallback.h"
#include "../op_host/masked_softmax_with_rel_pos_bias_attr_defaults.h"

#include <string>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif
namespace fallback {

using namespace ge;
using namespace gert;
constexpr size_t X_INDEX = 0;
constexpr size_t ATTEN_MASK_INDEX = 1;
constexpr size_t RELATIVE_POS_BIAS_INDEX = 2;
constexpr size_t Y_INDEX = 0;
constexpr size_t SCALE_VALUE_ATTR_INDEX = 0;
constexpr size_t INNER_PRECISION_MODE_ATTR_INDEX = 1;

// 框架契约类失败(执行上下文/属性对象为空)统一上报 EZ1008(对齐 trans_quant_param_v2 既有做法), 不再生成 EZ9999 内部码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "MaskedSoftmaxWithRelPosBias",
                                               reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

static graphStatus MaskedSoftmaxWithRelPosBiasHostExecuteFunc(OpExecuteContext* hostApiCtx)
{
    OP_CHECK_IF(
        hostApiCtx == nullptr,
        ReportTilingStageError("MaskedSoftmaxWithRelPosBias",
                               "fallback: OpExecuteContext is null; the host fallback framework contract is broken"),
        return GRAPH_FAILED);

    auto x = hostApiCtx->GetInputTensor(X_INDEX);
    OP_CHECK_IF(x == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnfallback masked_softmax_with_rel_pos_bias", "x",
                                                         "the input tensor of x is missing in the fallback execute "
                                                         "context; check that the caller provides all required inputs"),
                return GRAPH_FAILED);

    auto relativePosBias = hostApiCtx->GetRequiredInputTensor(RELATIVE_POS_BIAS_INDEX);
    OP_CHECK_IF(relativePosBias == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    "aclnnfallback masked_softmax_with_rel_pos_bias", "relative_pos_bias",
                    "the input tensor of relative_pos_bias is missing in the fallback execute context; check that the "
                    "caller provides all required inputs"),
                return GRAPH_FAILED);

    auto y = hostApiCtx->GetOutputTensor(Y_INDEX);
    OP_CHECK_IF(
        y == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnfallback masked_softmax_with_rel_pos_bias", "y",
                                                 "the output tensor of y is missing in the fallback execute "
                                                 "context; check that the caller provides all required outputs"),
        return GRAPH_FAILED);

    auto attenMask = hostApiCtx->GetOptionalInputTensor(ATTEN_MASK_INDEX);

    auto attrs = hostApiCtx->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                ReportTilingStageError("MaskedSoftmaxWithRelPosBias",
                                       "fallback: GetAttrs() returned null; check the fallback execute context "
                                       "construction"),
                return GRAPH_FAILED);

    const float* scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    float resolvedScaleValue = masked_softmax_with_rel_pos_bias::kDefaultScaleValue;
    if (scaleValue == nullptr) {
        OP_LOGD("aclnnfallback masked_softmax_with_rel_pos_bias",
                "fallback: attr scale_value is unset; use op-def default %f.",
                masked_softmax_with_rel_pos_bias::kDefaultScaleValue);
    } else {
        resolvedScaleValue = *scaleValue;
    }

    const int64_t* innerPrecisionMode = attrs->GetAttrPointer<int64_t>(INNER_PRECISION_MODE_ATTR_INDEX);
    int64_t resolvedInnerPrecisionMode = masked_softmax_with_rel_pos_bias::kDefaultInnerPrecisionMode;
    if (innerPrecisionMode == nullptr) {
        OP_LOGD("aclnnfallback masked_softmax_with_rel_pos_bias",
                "fallback: attr inner_precision_mode is unset; use op-def default %ld.",
                static_cast<long>(masked_softmax_with_rel_pos_bias::kDefaultInnerPrecisionMode));
    } else {
        resolvedInnerPrecisionMode = *innerPrecisionMode;
    }

    // 属性在 OpDef 中是 Float(float32)/Int(int64)，按属性实际类型读取；
    // 而 aclnn 入口形参是 double/int64，调用前需把 float32 提升为 double，
    // 否则跨 DSO 传参会把 float 位型当作 double（1.0f 约为 5.26e-315）。
    const double scaleValueArg = static_cast<double>(resolvedScaleValue);
    const int64_t innerPrecisionModeArg = resolvedInnerPrecisionMode;

    auto apiRet = CANN_OPS_OPB_SYN_EXEC_ACLNN(hostApiCtx, aclnnMaskedSoftmaxWithRelPosBias, x, attenMask,
                                              relativePosBias, scaleValueArg, innerPrecisionModeArg, y);
    OP_CHECK_IF(apiRet != GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT("aclnnfallback masked_softmax_with_rel_pos_bias", "apiRet failed:%d", apiRet),
                return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

IMPL_OP(MaskedSoftmaxWithRelPosBias).OpExecuteFunc(MaskedSoftmaxWithRelPosBiasHostExecuteFunc);
} // namespace fallback

#ifdef __cplusplus
}
#endif
