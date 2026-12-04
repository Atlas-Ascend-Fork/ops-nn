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
 * \file test_apply_adam_w_error_code_tiling.cpp
 * \brief ApplyAdamW host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 覆盖路由（探针 helper 模式：调用方先判空首报 EZ0004，helper 内部仅防御性 PLOG；与 apply_adam_w_v2 / apply_momentum
 * 共用模板）： EZ0004  必选输入缺失（原 OP_CHECK_NULL_WITH_CONTEXT 内部码；原实现 helper 报内部码后调用方再报
 * EZ0010，双首错） EZ0009  lr 非标量（调用方按 EZ0009 首报，helper 只返回状态） EZ1008  RunTiling 入口 tilingContext_
 * 为空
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
#include "../../../../op_host/arch35/apply_adam_w_tiling.h"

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

constexpr const char* kOpName = "ApplyAdamW";

struct RunCaseOptions {
    bool lrNotScalar = false;
    size_t inputNum = 11; // 不含可选 max_grad_norm；收窄可模拟节点缺参
    size_t outputNum = 3; // 收窄可模拟输出缺失
    bool withTilingData = true;
    bool withWorkspace = true;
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
    optiling::ApplyAdamWCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;

    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape tensorShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape scalarShape = {{1}, {1}};
    gert::StorageShape nonScalarShape = {{2, 2}, {2, 2}};
    gert::StorageShape lrShape = options.lrNotScalar ? nonScalarShape : scalarShape;
    // var, m, v, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, grad
    std::vector<gert::StorageShape*> allShapes = {&tensorShape, &tensorShape, &tensorShape, &scalarShape,
                                                  &scalarShape, &lrShape,     &scalarShape, &scalarShape,
                                                  &scalarShape, &scalarShape, &tensorShape};
    std::vector<gert::StorageShape*> inputShapes(allShapes.begin(), allShapes.begin() + options.inputNum);
    std::vector<uint32_t> inputInstanceNum(options.inputNum, 1);
    const ge::DataType dtype = ge::DT_FLOAT;
    const ge::Format format = ge::FORMAT_ND;

    std::vector<gert::StorageShape*> outputShapes(options.outputNum, &tensorShape);
    std::vector<uint32_t> outputInstanceNum(options.outputNum, 1);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"amsgrad", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        {"maximize", Ops::NN::AnyValue::CreateFrom<bool>(false)}};
    gert::TilingContextFaker faker; // 不可拷贝，默认构造后链式设置
    faker.SetOpType(opType)
        .NodeIoNum(options.inputNum, options.outputNum)
        .IrInstanceNum(inputInstanceNum, outputInstanceNum)
        .NodeInputTd(0, dtype, format, format)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeAttrs(attrs)
        .TilingData(options.withTilingData ? param.get() : nullptr)
        .Workspace(options.withWorkspace ? wsSize : nullptr);
    for (size_t idx = 0; idx < options.outputNum; ++idx) {
        faker.NodeOutputTd(idx, dtype, format, format);
    }
    auto holder = faker.Build();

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

class ApplyAdamWTilingErrorCodeTest : public testing::Test {};

// 必选输入 grad 缺失（节点仅挂接 10 个输入）：调用方判空首报 EZ0004，探针 helper 不再报内部码。
TEST_F(ApplyAdamWTilingErrorCodeTest, missing_grad_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 10;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "grad");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// lr 非标量：调用方按 EZ0009 首报，CheckIsScalar 仅返回状态（原 helper 内 OP_CHECK_NULL_WITH_CONTEXT
// 不参与，仍单首错）。
TEST_F(ApplyAdamWTilingErrorCodeTest, lr_not_scalar_reports_ez0009_once)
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
    EXPECT_EQ(ErrorValue(error, "reason"), "Input should be a scalar or have shape size 1");
}

// RunTiling 入口 tilingContext_ 为空：EZ1008 正式首报。
TEST_F(ApplyAdamWTilingErrorCodeTest, run_tiling_null_context_reports_ez1008_once)
{
    optiling::ApplyAdamWTiling tiling(nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(tiling.RunTiling(), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_NE(ErrorValue(error, "reason").find("TilingContext is nullptr"), std::string::npos);
}

// 正例控制组：合法输入（不含可选 max_grad_norm）→ GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(ApplyAdamWTilingErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(RunCaseOptions{}), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

// tilingData 缺失：RunTiling 按 EZ1008 首报
TEST_F(ApplyAdamWTilingErrorCodeTest, null_tiling_data_reports_ez1008_once)
{
    RunCaseOptions options;
    options.withTilingData = false;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("tiling data is null"), std::string::npos);
}

TEST_F(ApplyAdamWTilingErrorCodeTest, null_workspace_reports_ez1008_once)
{
    RunCaseOptions options;
    options.withWorkspace = false;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("workspace sizes is null"), std::string::npos);
}

// 必选标量输入 lr 缺失（节点仅挂接 5 个输入）：SCALAR_INDEX_LIST 循环判空首报 EZ0004
TEST_F(ApplyAdamWTilingErrorCodeTest, missing_scalar_lr_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 5;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(ErrorValue(error, "param_name"), "lr");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// ---- TilingParse 入口 ----
ge::graphStatus RunTilingParseCase(bool withCompileInfo)
{
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling_parse;
    std::string compileInfoString = R"({})";
    fe::PlatFormInfos platformInfo;
    optiling::ApplyAdamWCompileInfo compileInfo{};
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({withCompileInfo ? static_cast<void*>(&compileInfo) : nullptr})
                            .Build();
    return tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());
}

TEST_F(ApplyAdamWTilingErrorCodeTest, tiling_parse_null_compile_info_reports_ez1008_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(false), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("compile info is null"), std::string::npos);
}

// TilingParse 合法输入：GRAPH_SUCCESS 且无错误记录（覆盖 TilingPrepare 正常路径）
TEST_F(ApplyAdamWTilingErrorCodeTest, tiling_parse_valid_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(true), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
