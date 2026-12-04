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
 * \file test_apply_momentum_error_code_tiling.cpp
 * \brief ApplyMomentum host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 覆盖路由（探针 helper 模式：调用方先判空首报，helper 内部仅防御性 PLOG；与 apply_adam_w / apply_adam_w_v2
 * 共用模板）： EZ0004  必选输入缺失（原 OP_CHECK_NULL_WITH_CONTEXT 内部码） EZ0009  lr 非标量；原实现 helper 报 EZ0009
 * 后调用方再报 EZ0011，构成一次故障双首错，此处锁定仅 1 条 EZ1008  RunTiling 入口 tilingContext_ 为空（原裸 OP_LOGE
 * 内部码）
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../op_host/arch35/apply_momentum_tiling.h"

using namespace ge;

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
}

constexpr const char* kOpName = "ApplyMomentum";
// ApplyMomentumCompileInfo 仅在 tiling 实现文件内前置声明，UT 侧按同布局自定义空占位结构
struct ApplyMomentumUtCompileInfo {};

struct RunCaseOptions {
    bool lrNotScalar = false;
    size_t inputNum = 5; // 收窄输入数模拟节点缺参（index >= InputsNum 时 GetInputShape 返回空指针）
};

ge::graphStatus RunTilingCase(const RunCaseOptions& options)
{
    std::string opType(kOpName);
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        return static_cast<ge::graphStatus>(ge::GRAPH_FAILED + 100);
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2out": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    ApplyMomentumUtCompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

    gert::StorageShape tensorShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape oneShape = {{1}, {1}};
    gert::StorageShape nonScalarShape = {{2, 2}, {2, 2}};
    gert::StorageShape lrShape = options.lrNotScalar ? nonScalarShape : oneShape;
    std::vector<gert::StorageShape*> allShapes = {&tensorShape, &tensorShape, &lrShape, &tensorShape, &oneShape};
    std::vector<gert::StorageShape*> inputShapes(allShapes.begin(), allShapes.begin() + options.inputNum);
    std::vector<uint32_t> inputInstanceNum(options.inputNum, 1);
    const ge::DataType dtype = ge::DT_FLOAT;
    const ge::Format format = ge::FORMAT_ND;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(options.inputNum, 1)
                      .IrInstanceNum(inputInstanceNum, {1})
                      .NodeInputTd(0, dtype, format, format)
                      .NodeOutputTd(0, dtype, format, format)
                      .InputShapes(inputShapes)
                      .OutputShapes({&tensorShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_lock", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return static_cast<ge::graphStatus>(ge::GRAPH_FAILED + 100);
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return tilingFunc(tilingContext);
}

class ApplyMomentumTilingErrorCodeTest : public testing::Test {};

// lr 非标量：CheckScalarShape 首报 EZ0009；调用方只透传，不再叠加 EZ0011（原一次故障双首错）。
TEST_F(ApplyMomentumTilingErrorCodeTest, lr_not_scalar_reports_single_ez0009)
{
    RunCaseOptions options;
    options.lrNotScalar = true;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009");
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "lr");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 2]");
    EXPECT_EQ(ErrorValue(error, "reason"), "input lr must be scalar(0D) or have shape size 1");
}

// 必选输入 momentum 缺失（节点仅挂接 4 个输入）：调用方判空首报 EZ0004，探针 helper 不重复上报。
TEST_F(ApplyMomentumTilingErrorCodeTest, missing_momentum_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 4;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "momentum");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// RunTiling 入口 tilingContext_ 为空：EZ1008 正式首报（原裸 OP_LOGE 内部码）。
TEST_F(ApplyMomentumTilingErrorCodeTest, run_tiling_null_context_reports_ez1008_once)
{
    optiling::ApplyMomentumRegbaseTiling tiling(nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(tiling.RunTiling(), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_NE(ErrorValue(error, "reason").find("TilingContext is nullptr"), std::string::npos);
}

// 正例控制组：合法输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(ApplyMomentumTilingErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(RunCaseOptions{}), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
