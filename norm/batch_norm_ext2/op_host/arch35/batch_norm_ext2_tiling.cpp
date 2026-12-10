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
 * \file batch_norm_ext2_tiling.cpp
 * \brief
 */

#include "batch_norm_ext2_tiling.h"

#include <string>
#include <vector>

namespace optiling {

// TilingPrepare 阶段平台/编译信息契约类失败统一上报 EZ1008(对齐 rms_norm_quant_v3 既有做法), 不再生成 EZ9999 内部码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "BatchNormExt2", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

static ge::graphStatus Tiling4BatchNormExt2(gert::TilingContext* context)
{
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4BatchNormExt2(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4BatchNormExt2 enter.");

    auto compileInfo = GetCompileInfoPtr<BatchNormExt2CompileInfo>(context);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->coreNum <= 0),
        ReportTilingStageError(context->GetNodeName(),
                               "TilingPrepare: queried coreNum is " + std::to_string(compileInfo->coreNum) +
                                   ", expected a positive value; check the SoC platform info and the OPP package"),
        return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = ubSizePlatForm;
    OP_CHECK_IF((compileInfo->ubSize <= 0),
                ReportTilingStageError(
                    context->GetNodeName(),
                    "TilingPrepare: queried UB size is " + std::to_string(compileInfo->ubSize) +
                        " bytes, expected a positive value; check the SoC platform info and the OPP package"),
                return ge::GRAPH_FAILED);
    compileInfo->blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(
        (compileInfo->blockSize <= 0),
        ReportTilingStageError(context->GetNodeName(),
                               "TilingPrepare: queried blockSize is " + std::to_string(compileInfo->blockSize) +
                                   ", expected a positive value; check the SoC platform info and the OPP package"),
        return ge::GRAPH_FAILED);
    compileInfo->vectorLength = Ops::Base::GetVRegSize(context);
    OP_CHECK_IF(
        (compileInfo->vectorLength <= 0),
        ReportTilingStageError(context->GetNodeName(),
                               "TilingPrepare: queried vectorLength is " + std::to_string(compileInfo->vectorLength) +
                                   ", expected a positive value; check the SoC platform info and the OPP package"),
        return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(),
            "TilingPrepare4BatchNormExt2 exit, coreNum: %lu, ubSize: %lu, blockSize: %lu, vectorLen: %u.",
            compileInfo->coreNum, compileInfo->ubSize, compileInfo->blockSize, compileInfo->vectorLength);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BatchNormExt2)
    .Tiling(Tiling4BatchNormExt2)
    .TilingParse<BatchNormExt2CompileInfo>(TilingPrepare4BatchNormExt2);

} // namespace optiling
