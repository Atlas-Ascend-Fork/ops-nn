/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../op_host/layer_norm_grad_v3_tiling.h"

namespace {
constexpr const char* kOpType = "LayerNormGradV3";

// 打印 ErrorManager 捕获的原始错误记录（错误码、文案、参数），
// 并返回拼接后的文本供断言。
template <class Errors>
std::string DumpErrors(const Errors& errors)
{
    std::string text;
    for (const auto& err : errors) {
        std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        for (const auto& kv : err.args_map) {
            line += " " + kv.first + "=" + kv.second;
        }
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    return text;
}

struct LayerNormGradV3ParseCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    bool isRegBase = false;
};

// tiling parse 的框架对象（compile info 输出槽 / 平台信息输入槽）不可用，
// 属 CANN 内部错误，按内部码 EZ9999 上报。nullPlatform=true 时置空平台信息，否则置空 compile info 输出槽。
void ExpectInnerErrorForNullParseObject(bool nullPlatform, const char* expected)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> version;
    const std::string compileInfoString = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 48}
                         })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, version);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    LayerNormGradV3ParseCompileInfo compileInfo;
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                      .Outputs({&compileInfo})
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    if (nullPlatform) {
        ASSERT_NE(kernel->MutableInput(1), nullptr);
        kernel->MutableInput(1)->Set(nullptr, nullptr);
    } else {
        ASSERT_NE(kernel->GetOutput(0), nullptr);
        kernel->GetOutput(0)->Set(nullptr, nullptr);
    }
    auto* context = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    // tiling_parse 入参为 KernelContext*；TilingParseContext 到 KernelContext 的继承不可直接转换
    EXPECT_EQ(impl->tiling_parse(kernel), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    const auto text = DumpErrors(errors);
    ASSERT_FALSE(errors.empty());
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    EXPECT_NE(text.find(expected), std::string::npos) << text;
}
} // namespace

// covers layer_norm_grad_v3_tiling.cpp:39-45（tiling parse：compile info 输出槽为空）
TEST(LayerNormGradV3InnerError, tiling_parse_compile_info_null_reports_ez9999)
{
    ExpectInnerErrorForNullParseObject(false, "compile info is null");
}

// covers layer_norm_grad_v3_tiling.cpp:51-56（tiling parse：平台信息为空）
TEST(LayerNormGradV3InnerError, tiling_parse_platform_info_null_reports_ez9999)
{
    ExpectInnerErrorForNullParseObject(true, "platform info is null");
}

// GetShapeAttrsInfo 在基类中是 protected，这里放开以便直接验证其失败分支。
class ExposedLayerNormGradV3TilingBase : public optiling::LayerNormGradV3TilingBase {
public:
    using optiling::LayerNormGradV3TilingBase::LayerNormGradV3TilingBase;
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
};

// covers layer_norm_grad_v3_tiling_base.cpp:24（regbase 模板公共基类：输出 shape 缺失）
TEST(LayerNormGradV3InnerError, tilingBaseOutputShapeMissingReportsEz9999)
{
    struct Lngv3BaseCompileInfo {
        uint64_t coreNum = 48;
        uint64_t ubSizePlatForm = 196608;
        int64_t blockSize = 32;
        int64_t vlFp32 = 64;
        bool isRegBase = true;
    };
    gert::StorageShape dy = {{48, 4096}, {48, 4096}};
    gert::StorageShape x = {{48, 4096}, {48, 4096}};
    gert::StorageShape rstd = {{48, 1}, {48, 1}};
    gert::StorageShape pd = {{48, 1}, {48, 1}};
    gert::StorageShape gamma = {{4096}, {4096}};
    gert::StorageShape dx = {{48, 4096}, {48, 4096}};
    gert::StorageShape dgamma = {{4096}, {4096}};
    gert::StorageShape dbeta = {{4096}, {4096}};
    Lngv3BaseCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&dy, &x, &rstd, &pd, &gamma})
                      .OutputShapes({&dx, &dgamma, &dbeta})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(reinterpret_cast<gert::TilingData*>(tilingData.get()))
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    // TilingContext 的输出 shape 位于内核输入链上输入之后的槽位（5 个输入 → 输出 0 在槽位 5）
    ASSERT_NE(kernel->MutableInput(5), nullptr);
    kernel->MutableInput(5)->Set(nullptr, nullptr);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    ExposedLayerNormGradV3TilingBase tiling(context);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    const auto text = DumpErrors(errors);
    ASSERT_FALSE(errors.empty());
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    EXPECT_NE(text.find("the output shape is missing"), std::string::npos) << text;
}
