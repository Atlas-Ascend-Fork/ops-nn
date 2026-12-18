/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_tiling.cpp
 * \brief FusedMatMul A2/A3 (DAV_2201) tiling entry. Only fusedOpType relu is supported.
 */
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "matmul/common/op_host/log_format_util.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_platform_common.h"
#include "op_cache_tiling.h"
#include "op_common/op_host/util/op_const_def.h"
#include "op_host/tiling_templates_registry.h"
#include "op_tiling/arch35/fused_mat_mul_simplifiedkey.h"
#include "register/op_impl_registry.h"

namespace {
using namespace optiling;
using Ops::NN::TilingPrepareForOpCache;
using Ops::NN::Optiling::TilingRegistry;

// Same slot as fused_mat_mul_def.cpp Attr order: transX1, transX2, enableHf32, fusedOpType.
constexpr size_t ATTR_OP_TYPE_IDX = 3UL;
} // namespace

namespace optiling {
ge::graphStatus TilingPrepareForFusedMatMulA2(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("FusedMatMul", "context is null"),
                    return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "platformInfoPtr is null"),
                    return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<MatmulV3CompileInfo>();
    OP_TILING_CHECK(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "compileInfoPtr is null"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    platformInfo->GetPlatformRes("version", "SoC_version", compileInfoPtr->socVersionStr);
    std::string val;
    std::string dataMoveL12Bt;
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", val);
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_data_move_l12bt", dataMoveL12Bt);
    compileInfoPtr->supportL0c2out = !val.empty();
    compileInfoPtr->supportL12BtBf16 = (dataMoveL12Bt.find("bf16") != std::string::npos);
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    compileInfoPtr->btSize = compileInfoPtr->supportL0c2out ? 1024UL : 0UL;
    compileInfoPtr->btSize = compileInfoPtr->supportL12BtBf16 ? 4096UL : compileInfoPtr->btSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
    TilingPrepareForOpCache(context);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulA2Tiling(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("FusedMatMul", "context is null"),
                    return ge::GRAPH_FAILED);
    NpuArch npuArch = NpuArch::DAV_RESV;
    OP_TILING_CHECK(GetSocVersion(context, npuArch) == ge::GRAPH_FAILED,
                    CUBE_INNER_ERR_REPORT("FusedMatMul", "fail to get npu arch"), return ge::GRAPH_FAILED);
    if (npuArch != NpuArch::DAV_2201) {
        OP_LOGE("FusedMatMul", "does not support npu arch: %d, only DAV_2201 is supported.",
                static_cast<int32_t>(npuArch));
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX));
    std::string fusedOpType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    OP_TILING_CHECK(fusedOpType != "relu",
                    CUBE_INNER_ERR_REPORT(context->GetNodeName(),
                                          "Atlas A2/A3 FusedMatMul only supports fusedOpType relu, current: %s",
                                          fusedOpType.c_str()),
                    return ge::GRAPH_FAILED);
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(FusedMatMul)
    .Tiling(FusedMatMulA2Tiling)
    .TilingParse<MatmulV3CompileInfo>(TilingPrepareForFusedMatMulA2)
    .GenSimplifiedKey(fused_matmul::GenSimplifiedKey);
} // namespace optiling
