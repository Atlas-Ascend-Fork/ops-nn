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
 * \file unsorted_segment_min_tiling.cpp
 * \brief unsorted_segment_min_tiling
 */

#include <string>
#include <vector>

#include "unsorted_segment_min_tiling.h"

using Ops::NN::Optiling::TilingRegistry;
using namespace AscendC;

namespace optiling {

static void ReportTilingFailure(const char* opName, const char* reason)
{
    const std::string opNameStr(opName == nullptr ? "nil" : opName);
    const std::string reasonStr(reason);
    const std::string msg = "Failed to execute operator " + opNameStr + ". Reason: " + reasonStr + ".";
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opNameStr.c_str(), reasonStr.c_str()};
    OP_LOGE_WITHOUT_REPORT(opNameStr.c_str(), "%s", msg.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

static ge::graphStatus Tiling4UnsortedSegmentMin(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling for UnsortedSegmentmin is running");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4UnsortedSegmentMin(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentmin enter.");

    auto compileInfo = context->GetCompiledInfo<UnsortedSegmentCompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr,
                ReportTilingFailure(context->GetNodeName(),
                                    "TilingPrepare4UnsortedSegmentMin failed because compile info is null"),
                return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr,
                ReportTilingFailure(context->GetNodeName(),
                                    "TilingPrepare4UnsortedSegmentMin failed because platform info is null"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->maxThread = Ops::Base::GetSimtMaxThreadNum(context);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm); // 接口预留8K
    compileInfo->ubSizePlatForm = ubSizePlatForm;

    OP_CHECK_IF((compileInfo->coreNum <= 0),
                ReportTilingFailure(context->GetNodeName(),
                                    ("TilingPrepare4UnsortedSegmentMin failed to get AIV core number, actual=" +
                                     std::to_string(compileInfo->coreNum))
                                        .c_str()),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "corenum_platform is %lu", compileInfo->coreNum);

    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0),
        ReportTilingFailure(context->GetNodeName(), ("TilingPrepare4UnsortedSegmentMin failed to get UB size, actual=" +
                                                     std::to_string(compileInfo->ubSizePlatForm))
                                                        .c_str()),
        return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform is %lu", compileInfo->ubSizePlatForm);

    OP_CHECK_IF((compileInfo->maxThread <= 0),
                ReportTilingFailure(context->GetNodeName(),
                                    ("TilingPrepare4UnsortedSegmentMin failed to get max thread num, actual=" +
                                     std::to_string(compileInfo->maxThread))
                                        .c_str()),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "max_thread_platform is %lu", compileInfo->maxThread);
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentmin end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UnsortedSegmentMin)
    .Tiling(Tiling4UnsortedSegmentMin)
    .TilingParse<UnsortedSegmentCompileInfo>(TilingPrepare4UnsortedSegmentMin);

REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinOutFlTiling, 1);
REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinSimdSplitColTiling, 20);
REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinSimdNonSortTiling, 30);
REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinSimdDynSortTiling, 50);
REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinSortSimtTiling, 60);
REGISTER_TILING_TEMPLATE("UnsortedSegmentMin", UnsortedSegmentMinSimtTiling, 100);

} // namespace optiling
