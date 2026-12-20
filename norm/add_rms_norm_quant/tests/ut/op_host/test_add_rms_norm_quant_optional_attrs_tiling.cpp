/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../../../op_host/add_rms_norm_quant_tiling.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

namespace {
using Attr = std::pair<std::string, Ops::NN::AnyValue>;

struct AddRmsNormQuantResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t tilingKey = 0;
    float epsilon = 0.0F;
    uint32_t divMode = 0;
};

void RunAddRmsNormQuantTiling(const std::string& opType, bool includeOptionalAttrs, float epsilonValue, bool divMode,
                              AddRmsNormQuantResult& result)
{
    result = AddRmsNormQuantResult{};
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;
    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_NE(tilingParseFunc, nullptr);
    const bool v2 = opType == "AddRmsNormQuantV2";

    const char* compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString, socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::AddRmsNormQuantCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoString), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_NE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xShape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gammaShape = {{2560}, {2560}};
    gert::StorageShape outShape = {{24, 1, 2560}, {24, 1, 2560}};
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(param, nullptr);
    ASSERT_NE(workspace, nullptr);
    std::vector<gert::StorageShape*> outputs{&outShape, &outShape, &outShape};
    if (v2) {
        outputs.push_back(&outShape);
    }
    std::vector<Attr> attrs;
    if (includeOptionalAttrs) {
        attrs.emplace_back("axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1));
        attrs.emplace_back("epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilonValue));
        attrs.emplace_back("div_mode", Ops::NN::AnyValue::CreateFrom<bool>(divMode));
        attrs.emplace_back("dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8));
        if (v2) {
            attrs.emplace_back("output_res", Ops::NN::AnyValue::CreateFrom<bool>(false));
        }
    }
    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(8, outputs.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&xShape, &xShape, &gammaShape, &gammaShape, &gammaShape, &gammaShape, &gammaShape, &gammaShape})
        .OutputShapes(outputs)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    if (v2) {
        faker.NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.NodeAttrs(attrs).TilingData(param.get()).Workspace(workspace).Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = tilingFunc(context);
    if (result.status != ge::GRAPH_SUCCESS) {
        return;
    }
    result.tilingKey = context->GetTilingKey();
    auto* rawTilingData = context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), 12U * sizeof(uint32_t));
    const auto* words = reinterpret_cast<const uint32_t*>(rawTilingData->GetData());
    std::memcpy(&result.epsilon, &words[5], sizeof(float));
    result.divMode = words[9];
}
} // namespace

TEST(AddRmsNormQuantOptionalAttrs, MissingAttrsUsesLegacyDefaults)
{
    AddRmsNormQuantResult result;
    RunAddRmsNormQuantTiling("AddRmsNormQuant", false, 0.0F, false, result);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 3U);
    EXPECT_FLOAT_EQ(result.epsilon, 1e-6F);
    EXPECT_EQ(result.divMode, 1U);
}

TEST(AddRmsNormQuantOptionalAttrs, MissingAttrsUsesV2Defaults)
{
    AddRmsNormQuantResult result;
    RunAddRmsNormQuantTiling("AddRmsNormQuantV2", false, 0.0F, false, result);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 31000U);
    EXPECT_FLOAT_EQ(result.epsilon, 1e-6F);
    EXPECT_EQ(result.divMode, 1U);
}

TEST(AddRmsNormQuantOptionalAttrs, ExplicitAttrsArePreserved)
{
    AddRmsNormQuantResult result;
    RunAddRmsNormQuantTiling("AddRmsNormQuantV2", true, 0.01F, false, result);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 31000U);
    EXPECT_FLOAT_EQ(result.epsilon, 0.01F);
    EXPECT_EQ(result.divMode, 0U);
}
