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
 * \file adam_apply_one_with_decay_tiling_arch35.cpp
 * \brief adam_apply_one_with_decay_tiling_arch35 source file
 */

#include "adam_apply_one_with_decay_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "../../op_kernel/arch35/adam_apply_one_with_decay_dag.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "error_util.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
using namespace ge;

namespace optiling {
constexpr static uint64_t ADAM_APPLY_ONE_WITH_DECAY_COMMON_TILING_PRIORITY = 0;
constexpr static int32_t INPUT_NUM = 11;
constexpr static int32_t OUTPUT_NUM = 3;
constexpr static int32_t INPUT4_INDEX = 4;
constexpr static int32_t BETA1_INDEX = 5;
constexpr static int32_t BETA2_INDEX = 6;
constexpr static int32_t BETA3_INDEX = 7;
constexpr static int32_t BETA4_INDEX = 8;
constexpr static int32_t BETA5_INDEX = 9;
constexpr static int32_t ADD2_INDEX = 10;
constexpr const char* K_OP_NAME = "AdamApplyOneWithDecay";
constexpr const char* kInputNames[] = {"input0", "input1", "input2", "input3", "input4", "mul0_x",
                                       "mul1_x", "mul2_x", "mul3_x", "mul4_x", "add2_y"};
constexpr const char* kOutputNames[] = {"output0", "output1", "output2"};

static ge::graphStatus TilingPrepareForAdamApplyOneWithDecay(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<AdamApplyOneWithDecayCompileInfo>();
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfoPtr, "compile info is null in TilingParse");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfoPtr, "platform info is null in TilingParse");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneWithDecayTiling::GetShapeAttrsInfo()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_IF(input0Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), kInputNames[0]),
                return ge::GRAPH_FAILED);
    ge::DataType input0DType = input0Desc->GetDataType();
    for (int32_t inputIdx = 1; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = context_->GetInputDesc(inputIdx);
        OP_CHECK_IF(inputDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), kInputNames[inputIdx]),
                    return ge::GRAPH_FAILED);

        auto curDtype = inputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kInputNames[inputIdx]) + " and input0";
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = context_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_INVALID_INPUT(context_, outputDesc, kOutputNames[outputIdx]);

        auto curDtype = outputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kOutputNames[outputIdx]) +
                                     "(output parameter) and input0(input parameter)";
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool AdamApplyOneWithDecayTiling::IsCapable() { return true; }

ge::graphStatus AdamApplyOneWithDecayTiling::DoOpTiling()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_IF(input0Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), kInputNames[0]),
                return ge::GRAPH_FAILED);
    ge::DataType input0DType = input0Desc->GetDataType();
    if (input0DType == ge::DT_FLOAT16) {
        BroadcastBaseTiling<AdamApplyOneWithDecayOp::AdamApplyOneWithDecayCompute<half, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                           "DoTiling failed for fp16 branch; propagate the lower-layer first error."),
                    return ge::GRAPH_FAILED);
        _tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (input0DType == ge::DT_BF16) {
        BroadcastBaseTiling<AdamApplyOneWithDecayOp::AdamApplyOneWithDecayCompute<bfloat16_t, float>::OpDag>
            brcBaseTiling(context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                           "DoTiling failed for bf16 branch; propagate the lower-layer first error."),
                    return ge::GRAPH_FAILED);
        _tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (input0DType == ge::DT_FLOAT) {
        BroadcastBaseTiling<AdamApplyOneWithDecayOp::AdamApplyOneWithDecayCompute<float, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                           "DoTiling failed for fp32 branch; propagate the lower-layer first error."),
                    return ge::GRAPH_FAILED);
        _tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "input0", Ops::Base::ToString(input0DType).c_str(),
                                  "fp16, bf16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneWithDecayTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t AdamApplyOneWithDecayTiling::GetTilingKey() const { return _tilingKey; }

ge::graphStatus AdamApplyOneWithDecayTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdamApplyOneWithDecayTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdamApplyOneWithDecayTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingForAdamApplyOneWithDecay(gert::TilingContext* context)
{
    OP_LOGD("AdamApplyOneWithDecayTiling", "Enter TilingForAdamApplyOneWithDecay");
    if (context == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in TilingForAdamApplyOneWithDecay");
    }

    auto compileInfo = reinterpret_cast<const AdamApplyOneWithDecayCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfo, "compile info is null in TilingForAdamApplyOneWithDecay");

    OP_LOGD(context, "Enter ascendc AdamApplyOneWithDecayTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(AdamApplyOneWithDecay)
    .Tiling(TilingForAdamApplyOneWithDecay)
    .TilingParse<AdamApplyOneWithDecayCompileInfo>(TilingPrepareForAdamApplyOneWithDecay);

REGISTER_OPS_TILING_TEMPLATE(AdamApplyOneWithDecay, AdamApplyOneWithDecayTiling,
                             ADAM_APPLY_ONE_WITH_DECAY_COMMON_TILING_PRIORITY);
} // namespace optiling
