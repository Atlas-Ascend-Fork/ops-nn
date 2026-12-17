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
 * \file lamb_apply_check_util.h
 * \brief lamb_apply_optimizer_assign / lamb_apply_weight_assign 复用的输入校验(dtype 一致性、ref 输出形状)。
 */
#ifndef OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H
#define OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H

#include <cstddef>
#include <cstdint>
#include <graph/types.h>
#include <graph/utils/type_utils.h>
#include <string>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "infershape_broadcast_util.h"
#include "log/log.h"

namespace optiling {

// Match op::IsPrivateFormat on the primary format (stripping subformat bits)
// without pulling opdev/format_utils.h into host tiling headers.
inline bool IsLambPrivateStorageFormat(ge::Format format)
{
    const auto primary = static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(format)));
    switch (primary) {
        case ge::FORMAT_NC1HWC0:
        case ge::FORMAT_FRACTAL_Z:
        case ge::FORMAT_NC1HWC0_C04:
        case ge::FORMAT_FRACTAL_NZ:
        case ge::FORMAT_NDC1HWC0:
        case ge::FORMAT_FRACTAL_Z_3D:
        case ge::FORMAT_FRACTAL_NZ_C0_16:
        case ge::FORMAT_FRACTAL_NZ_C0_32:
        case ge::FORMAT_FRACTAL_NZ_C0_2:
        case ge::FORMAT_FRACTAL_NZ_C0_4:
        case ge::FORMAT_FRACTAL_NZ_C0_8:
            return true;
        default:
            return false;
    }
}

// Reject private storage layouts (e.g. FRACTAL_NZ, NC1HWC0, FRACTAL_Z and their
// subformats) that break contiguous elementwise indexing, while keeping public
// linear storage formats (ND, NCHW, NHWC, etc.) accepted.
inline ge::graphStatus CheckLambApplyStorageFormats(gert::TilingContext* context, int32_t inputNum,
                                                    const char* const inputNames[], int32_t outputNum,
                                                    const char* const outputNames[])
{
    for (int32_t i = 0; i < inputNum + outputNum; ++i) {
        const bool isInput = i < inputNum;
        auto desc = isInput ? context->GetInputDesc(i) : context->GetOutputDesc(i - inputNum);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const auto format = desc->GetStorageFormat();
        OP_CHECK_IF(IsLambPrivateStorageFormat(format),
                    OP_LOGE_FOR_INVALID_FORMAT(
                        context->GetNodeName(), isInput ? inputNames[i] : outputNames[i - inputNum],
                        ge::TypeUtils::FormatToSerialString(format).c_str(), "a non-private storage format"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckLambApplyDtypeConsistency(gert::TilingContext* context, int32_t inputNum,
                                                      const char* const inputNames[], int32_t outputNum,
                                                      const char* const outputNames[])
{
    auto input0Desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    for (int32_t inputIdx = 1; inputIdx < inputNum; inputIdx++) {
        auto inputDesc = context->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
        if (inputDesc->GetDataType() != input0DType) {
            std::string paramNames = std::string(inputNames[inputIdx]) + " and " + inputNames[0];
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(inputDesc->GetDataType()) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    for (int32_t outputIdx = 0; outputIdx < outputNum; outputIdx++) {
        auto outputDesc = context->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
        if (outputDesc->GetDataType() != input0DType) {
            std::string paramNames = std::string(outputNames[outputIdx]) + " and " + inputNames[0];
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(outputDesc->GetDataType()) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ref(原地写回)输出所绑定的输入, 其形状必须恰好等于全部输入广播的结果:
// 内核按广播后的完整网格计算并写回该输入的 buffer, 形状不等就会越过它的显存边界。
inline ge::graphStatus CheckLambApplyBroadcastTarget(gert::TilingContext* context, int32_t inputNum, int32_t targetIdx,
                                                     const char* targetName, bool isOutput)
{
    std::vector<const gert::Shape*> inShapes;
    inShapes.reserve(static_cast<size_t>(inputNum));
    for (int32_t i = 0; i < inputNum; i++) {
        auto inShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        inShapes.push_back(&Ops::Base::EnsureNotScalar(inShape->GetStorageShape()));
    }
    // 本地折叠广播, 不依赖 Ops::Base::BroadcastShape —— 该符号由 libops_base.so 导出, 但自定义
    // vendor 包的 tiling 库不链它, 装包后 so 带未解析符号(ldd -r 可见)。带未解析符号的 so 早期
    // dlopen 会失败、被退到内置之后加载, 导致本算子的 tiling 模板抢不到注册槽位(实测 tilingKey
    // 拿到的是内置 ATVOSS 的值)。改为本地实现后 so 无未解析符号。
    gert::Shape bcShape = *inShapes[0];
    for (size_t i = 1; i < inShapes.size(); i++) {
        const gert::Shape& rhs = *inShapes[i];
        size_t lr = bcShape.GetDimNum();
        size_t rr = rhs.GetDimNum();
        size_t rank = (lr > rr) ? lr : rr;
        gert::Shape tmpShape;
        tmpShape.SetDimNum(rank);
        for (size_t d = 0; d < rank; d++) {
            // 右对齐: 缺的高位维按 1 处理
            int64_t a = (d + lr >= rank) ? bcShape.GetDim(d + lr - rank) : 1;
            int64_t b = (d + rr >= rank) ? rhs.GetDim(d + rr - rank) : 1;
            if (a != b && a != 1 && b != 1) {
                OP_LOGE(context->GetNodeName(), "input shapes cannot broadcast together");
                return ge::GRAPH_FAILED;
            }
            // 取"非 1 的那个", 不能取 max —— 空 Tensor 场景下 0 与 1 广播应得 0。
            tmpShape.SetDim(d, (a == 1) ? b : a);
        }
        bcShape = tmpShape;
    }
    auto target = isOutput ? context->GetOutputShape(targetIdx) : context->GetInputShape(targetIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, target);
    const gert::Shape& refShape = Ops::Base::EnsureNotScalar(target->GetStorageShape());
    if (!(bcShape == refShape)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), targetName, Ops::Base::ToString(refShape).c_str(),
                                              "the target shape must equal the broadcast shape of all inputs");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckLambApplyBroadcastIntoRef(gert::TilingContext* context, int32_t inputNum, int32_t refIdx,
                                                      const char* refName)
{
    return CheckLambApplyBroadcastTarget(context, inputNum, refIdx, refName, false);
}

inline ge::graphStatus CheckLambApplyOutputShapes(gert::TilingContext* context, int32_t inputNum, int32_t outputNum,
                                                  const char* const outputNames[])
{
    for (int32_t i = 0; i < outputNum; ++i) {
        if (CheckLambApplyBroadcastTarget(context, inputNum, i, outputNames[i], true) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif // OPS_OPTIM_LAMB_APPLY_COMMON_CHECK_UTIL_H
