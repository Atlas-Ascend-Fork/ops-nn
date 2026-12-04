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
 * \file test_adam_apply_one_with_decay_assign_error_code_tiling.cpp
 * \brief AdamApplyOneWithDecayAssign host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 覆盖路由（与 adam_apply_one / adam_apply_one_with_decay 共用同一宏模板，按根因/路由取代表用例）：
 *   EZ0004  必选输入 / 输出 desc 缺失（原 OP_CHECK_NULL_WITH_CONTEXT 内部码）
 *   EZ0009  β 系标量参数非标量（CheckIsScalar 改为返回 graphStatus 后由根因层唯一首报）
 *   EZ1008  TilingContext / compileInfo / platformInfo 缺失（原裸 OP_LOGE / OP_CHECK_NULL_WITH_CONTEXT 内部码）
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
#include "../../../../op_host/arch35/adam_apply_one_with_decay_assign_tiling_arch35.h"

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

constexpr const char* kOpName = "AdamApplyOneWithDecayAssign";
constexpr size_t kInputNum = 11;
constexpr size_t kOutputNum = 3;

struct RunCaseOptions {
    size_t inputNum = kInputNum; // 收窄输入数模拟节点缺参（index >= inputs_num_ 时 GetInputDesc 返回空指针）
    size_t outputNum = kOutputNum; // 收窄输出数模拟输出缺失（index >= outputs_num_ 时 GetOutputDesc 返回空指针）
    int32_t nonScalarIdx = -1; // 对应标量参数位（4~10）置为非标量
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

    optiling::AdamApplyOneWithDecayAssignCompileInfo compileInfo{};
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 196608;

    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape tensorShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape scalarShape = {{1}, {1}};
    // input0, input1, input2, input3, η, β1, β2, β3, β4, λ, ϵ
    std::vector<gert::StorageShape*> allShapes = {&tensorShape, &tensorShape, &tensorShape, &tensorShape,
                                                  &scalarShape, &scalarShape, &scalarShape, &scalarShape,
                                                  &scalarShape, &scalarShape, &scalarShape};
    if (options.nonScalarIdx >= 4 && options.nonScalarIdx < static_cast<int32_t>(kInputNum)) {
        allShapes[options.nonScalarIdx] = &tensorShape;
    }
    std::vector<gert::StorageShape*> inputShapes(allShapes.begin(), allShapes.begin() + options.inputNum);
    std::vector<gert::StorageShape*> outputShapes(options.outputNum, &tensorShape);
    std::vector<uint32_t> inputInstanceNum(options.inputNum, 1);
    std::vector<uint32_t> outputInstanceNum(options.outputNum, 1);
    const ge::DataType dtype = ge::DT_FLOAT;
    const ge::Format format = ge::FORMAT_ND;

    gert::TilingContextFaker faker; // 不可拷贝，默认构造后链式设置
    faker.SetOpType(opType)
        .NodeIoNum(options.inputNum, options.outputNum)
        .IrInstanceNum(inputInstanceNum, outputInstanceNum)
        .NodeInputTd(0, dtype, format, format)
        .NodeInputTd(1, dtype, format, format)
        .NodeInputTd(2, dtype, format, format)
        .NodeInputTd(3, dtype, format, format)
        .NodeInputTd(4, dtype, format, format)
        .NodeInputTd(5, dtype, format, format)
        .NodeInputTd(6, dtype, format, format)
        .NodeInputTd(7, dtype, format, format)
        .NodeInputTd(8, dtype, format, format)
        .NodeInputTd(9, dtype, format, format)
        .NodeInputTd(10, dtype, format, format)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .TilingData(param.get())
        .Workspace(wsSize);
    // 仅对实际挂接的输出位设置 desc：faker 对 Outputs 不做实例数对齐，多设会导致 context 越界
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

ge::graphStatus RunTilingParseCase(bool withCompileInfo)
{
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling_parse;
    std::string compileInfoString = R"({})";
    fe::PlatFormInfos platformInfo;
    optiling::AdamApplyOneWithDecayAssignCompileInfo compileInfo{};
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({withCompileInfo ? static_cast<void*>(&compileInfo) : nullptr})
                            .Build();
    return tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());
}

class AdamApplyOneWithDecayAssignTilingErrorCodeTest : public testing::Test {};

// TilingForAdamApplyOneWithDecayAssign 入口 context 为空：EZ1008 正式首报（原裸 OP_LOGE 内部码）。
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, null_tiling_context_reports_ez1008_once)
{
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling;
    ScopedErrorContext errorContext;
    EXPECT_EQ(tilingFunc(nullptr), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_NE(ErrorValue(error, "reason").find("TilingContext is nullptr"), std::string::npos);
}

// β1 非标量：CheckIsScalar 首报 EZ0009，CheckShape 仅透传返回值（原为裸 OP_LOGE "Shape check failed." 叠加内部码）。
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, beta1_not_scalar_reports_ez0009_once)
{
    RunCaseOptions options;
    options.nonScalarIdx = 5; // β1
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009");
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "β1");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[16, 8, 375]");
    EXPECT_EQ(ErrorValue(error, "reason"), "β1 must be a scalar.");
}

// 必选输入 add2_y 缺失（节点仅挂接 10 个输入）：GetShapeAttrsInfo 输入循环首报 EZ0004
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, missing_last_input_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 10;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "add2_y");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// 输出 output2 缺失（节点仅挂接 2 个输出）：GetShapeAttrsInfo 输出循环首报 EZ0004
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, missing_output_reports_ez0004_once)
{
    RunCaseOptions options;
    options.outputNum = 2;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "output2");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, tiling_parse_null_compile_info_reports_ez1008_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(false), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("compile info is null"), std::string::npos);
}

// 正例控制组：合法输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(RunCaseOptions{}), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

// TilingParse 合法输入：GRAPH_SUCCESS 且无错误记录（覆盖 TilingPrepare 正常路径）
TEST_F(AdamApplyOneWithDecayAssignTilingErrorCodeTest, tiling_parse_valid_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(true), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
