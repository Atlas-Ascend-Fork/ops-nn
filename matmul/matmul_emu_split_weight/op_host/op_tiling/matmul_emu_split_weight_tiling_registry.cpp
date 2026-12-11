/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch22/matmul_emu_split_weight_tiling.h"
#include "arch35/matmul_emu_split_weight_tiling.h"
#include "arch35/matmul_emu_split_weight_compile_info.h"

#include "register/op_impl_registry.h"
#include "error_util.h"
#include "matmul/common/op_host/matmul_error_report.h"
#include "op_host/tiling_templates_registry.h"
#include "op_common/op_host/util/op_const_def.h"

using optiling::matmul_emu_split_weight::MatmulEmuSplitWeightBaseTiling;
using optiling::matmul_emu_split_weight::MatmulEmuSplitWeightTiling;

namespace {
static const int32_t MATMUL_EMU_SPLIT_WEIGHT_TILING_PRIORITY = 0;
} // namespace

namespace optiling {

REGISTER_TILING_TEMPLATE("MatmulEmuSplitWeight", MatmulEmuSplitWeightTiling, MATMUL_EMU_SPLIT_WEIGHT_TILING_PRIORITY);

static ge::graphStatus MatmulEmuSplitWeightTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(
        context == nullptr,
        {
            OP_LOGE_WITHOUT_REPORT("MatmulEmuSplitWeight", "Tiling context is null");
            Ops::NN::ReportMatmulTilingError(
                "MatmulEmuSplitWeight",
                "Operator information is unavailable during tiling. Verify that the framework and operator "
                "package match the installed CANN version.");
        },
        return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(
        platformInfo == nullptr,
        {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Platform information is null");
            Ops::NN::ReportMatmulTilingError(
                context->GetNodeName(),
                "Target device information is unavailable during tiling. Check the compilation target "
                "and install the operator package for that device.");
        },
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // Arch3510与Arch9201/Arch9202共用arch35 tiling路径
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch == NpuArch::DAV_3510 || npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202) {
        return MatmulEmuSplitWeightTiling(context).DoTiling();
    }

    return MatmulEmuSplitWeightBaseTiling(context).DoTiling();
}

static ge::graphStatus TilingPrepareForMatmulEmuSplitWeight(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(
        context == nullptr,
        {
            OP_LOGE_WITHOUT_REPORT("MatmulEmuSplitWeight", "Tiling preparation context is null");
            Ops::NN::ReportMatmulTilingError(
                "MatmulEmuSplitWeight",
                "Operator information is unavailable during tiling preparation. Verify that the framework "
                "and operator package match the installed CANN version.");
        },
        return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(
        platformInfo == nullptr,
        {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Platform information is null during tiling preparation");
            Ops::NN::ReportMatmulTilingError(
                context->GetNodeName(), "Target device information is unavailable during tiling preparation. Check the "
                                        "compilation target and install the operator package for that device.");
        },
        return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<MatmulEmuSplitWeightCompileInfo>();
    OP_TILING_CHECK(
        compileInfoPtr == nullptr,
        {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Compile-info storage is null during tiling preparation");
            Ops::NN::ReportMatmulTilingError(
                context->GetNodeName(), "Operator compilation information is unavailable during tiling preparation. "
                                        "Verify that the operator package matches the installed CANN toolkit.");
        },
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MatmulEmuSplitWeight)
    .Tiling(MatmulEmuSplitWeightTilingFunc)
    .TilingParse<MatmulEmuSplitWeightCompileInfo>(TilingPrepareForMatmulEmuSplitWeight);
} // namespace optiling
