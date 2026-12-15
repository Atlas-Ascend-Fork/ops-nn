/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "../../../op_host/rms_norm_grad_quant_tiling.h"

namespace {
constexpr const char* kOpType = "RmsNormGradQuant";

// 打印 ErrorManager 捕获的原始错误记录，并断言按内部码 EZ9999 上报且文案包含 expected。
void ExpectInnerError(const char* expected)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        const std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    EXPECT_NE(text.find(expected), std::string::npos) << text;
}

void PrepareErrorManager()
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
}

// GetShapeAttrsInfo / GetWorkspaceSize 在基类中是 protected，这里放开以便直接验证其失败分支。
class ExposedRmsNormGradQuantEmptyTiling : public optiling::RmsNormGradQuantEmptyTiling {
public:
    using optiling::RmsNormGradQuantEmptyTiling::RmsNormGradQuantEmptyTiling;
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
};

class ExposedRmsNormGradQuantRegbaseTiling : public optiling::RmsNormGradQuantRegbaseTiling {
public:
    using optiling::RmsNormGradQuantRegbaseTiling::RmsNormGradQuantRegbaseTiling;
    ge::graphStatus CallGetShapeAttrsInfo() { return this->GetShapeAttrsInfo(); }
};

constexpr int64_t RMS_ROWS = 8;
constexpr int64_t RMS_COLS = 64;

// 与既有正例相同的输入，仅按参数设置属性；属性缺省时框架会补默认值，所以必须完全不设置才能触发“属性缺失”分支。
gert::KernelRunContextHolder MakeRmsContext(const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs)
{
    // 上下文只保存指针：shape 与平台信息必须是静态对象
    static gert::StorageShape dyShape = {{RMS_ROWS, RMS_COLS}, {RMS_ROWS, RMS_COLS}};
    // 上下文只保存指针：shape 与平台信息必须是静态对象
    static gert::StorageShape rstdShape = {{RMS_ROWS}, {RMS_ROWS}};
    // 上下文只保存指针：shape 与平台信息必须是静态对象
    static gert::StorageShape gammaShape = {{RMS_COLS}, {RMS_COLS}};
    // 上下文只保存指针：shape 与平台信息必须是静态对象
    static gert::StorageShape scalesXShape = {{1}, {1}};
    std::vector<gert::StorageShape*> inputShapes = {&dyShape, &dyShape, &rstdShape, &gammaShape, &scalesXShape};
    std::vector<gert::StorageShape*> outputShapes = {&dyShape, &gammaShape};
    // 直接调用 GetShapeAttrsInfo 不经过 tiling 入口，compile info 只需非空占位
    struct RmsCompileInfoPlaceholder {
        uint32_t totalCoreNum = 48;
        uint64_t totalUbSize = 196608;
    };
    static RmsCompileInfoPlaceholder compileInfo;
    static fe::PlatFormInfos platform;
    platform.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    return gert::TilingContextFaker()
        .SetOpType("RmsNormGradQuant")
        .NodeIoNum(6, 2)
        .IrInstanceNum({1, 1, 1, 1, 1, 0})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs(attrs)
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
}

// 属性缺失属于用户可自助修复的问题：必须按正式码 EZ1008 上报并给出完整原因，且不出现内部码。
void ExpectFormalAttrError(const char* reasonPrefix)
{
    bool found = false;
    std::string ids;
    for (const auto& e : ErrorManager::GetInstance().GetRawErrorMessages()) {
        ids += e.error_id + " ";
        const std::string reason = e.args_map.count("reason") != 0 ? e.args_map.at("reason") : std::string();
        std::cout << "[inner-error ut] error_id=" << e.error_id << " reason=" << reason << std::endl;
        EXPECT_NE(e.error_id, "EZ9999");
        if (e.error_id == "EZ1008") {
            found = found || reason.find(reasonPrefix) != std::string::npos;
        }
    }
    EXPECT_TRUE(found) << ids;
}
class ExposedRmsNormGradQuantBigMTiling : public optiling::RmsNormGradQuantBigMTiling {
public:
    using optiling::RmsNormGradQuantBigMTiling::RmsNormGradQuantBigMTiling;
    ge::graphStatus CallGetWorkspaceSize() { return GetWorkspaceSize(); }
};

struct RngqCompileInfo {
    uint32_t totalCoreNum = 48;
    uint64_t totalUbSize = 196608;
};
} // namespace

// covers rms_norm_grad_quant_tiling.cpp:26（tiling parse 入口：TilingParseContext 为空）
TEST(RmsNormGradQuantInnerError, tiling_parse_null_context_reports_ez9999)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    PrepareErrorManager();
    EXPECT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_FAILED);
    ExpectInnerError("TilingParseContext is null");
}

// covers rms_norm_grad_quant_empty_tiling.cpp:25（空 tensor 模板：TilingContext 为空）
TEST(RmsNormGradQuantInnerError, empty_tiling_null_context_reports_ez9999)
{
    ExposedRmsNormGradQuantEmptyTiling tiling(nullptr);
    PrepareErrorManager();
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectInnerError("TilingContext is null");
}

// covers rms_norm_grad_quant_regbase_big_m_tiling.cpp:25（big_m 模板：平台信息为空）
TEST(RmsNormGradQuantInnerError, bigMTilingNullPlatformInfoReportsEz9999)
{
    gert::StorageShape dy = {{16, 8192}, {16, 8192}};
    gert::StorageShape x = {{16, 8192}, {16, 8192}};
    gert::StorageShape rstd = {{16, 1}, {16, 1}};
    gert::StorageShape gamma = {{8192}, {8192}};
    gert::StorageShape dx = {{16, 8192}, {16, 8192}};
    gert::StorageShape dgamma = {{8192}, {8192}};
    RngqCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&dy, &x, &rstd, &gamma})
                      .OutputShapes({&dx, &dgamma})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(reinterpret_cast<gert::TilingData*>(tilingData.get()))
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    // 平台信息位于内核输入链尾部（输入 4 + 输出 2 之后），置空该槽位
    const size_t platformSlot = 4U + 2U + 1U;
    ASSERT_NE(kernel->MutableInput(platformSlot), nullptr);
    kernel->MutableInput(platformSlot)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ExposedRmsNormGradQuantBigMTiling tiling(context);
    PrepareErrorManager();
    EXPECT_EQ(tiling.CallGetWorkspaceSize(), ge::GRAPH_FAILED);
    ExpectInnerError("platform info is null");
}

// covers rms_norm_grad_quant_regbase_tiling.cpp（quant_mode 属性缺失：保留正式码 EZ1008）
TEST(RmsNormGradQuantInnerError, attr_quant_mode_missing_keeps_formal_code)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    auto holder = MakeRmsContext({});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetAttrs()->GetAttrPointer<char>(0), nullptr);
    ExposedRmsNormGradQuantRegbaseTiling tiling(context);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectFormalAttrError("the required attr quant_mode is missing in the tiling context");
}

// covers rms_norm_grad_quant_regbase_tiling.cpp（div_mode 属性缺失：保留正式码 EZ1008）
TEST(RmsNormGradQuantInnerError, attr_div_mode_missing_keeps_formal_code)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    auto holder = MakeRmsContext({{"quantMode", Ops::NN::AnyValue::CreateFrom<std::string>("static")}});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetAttrs()->GetBool(1), nullptr);
    ExposedRmsNormGradQuantRegbaseTiling tiling(context);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectFormalAttrError("the required attr div_mode is missing in the tiling context");
}

// covers rms_norm_grad_quant_empty_tiling.cpp（quant_mode / div_mode 属性缺失：保留正式码 EZ1008）
TEST(RmsNormGradQuantInnerError, empty_tiling_quant_mode_missing_keeps_formal_code)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    auto holder = MakeRmsContext({});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedRmsNormGradQuantEmptyTiling tiling(context);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectFormalAttrError("the required attr quant_mode is missing in the tiling context");
}

TEST(RmsNormGradQuantInnerError, empty_tiling_div_mode_missing_keeps_formal_code)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    auto holder = MakeRmsContext({{"quantMode", Ops::NN::AnyValue::CreateFrom<std::string>("static")}});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedRmsNormGradQuantEmptyTiling tiling(context);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectFormalAttrError("the required attr div_mode is missing in the tiling context");
}
