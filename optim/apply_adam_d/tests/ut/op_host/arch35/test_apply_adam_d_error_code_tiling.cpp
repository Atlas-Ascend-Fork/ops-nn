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
 * \file test_apply_adam_d_error_code_tiling.cpp
 * \brief ApplyAdamD host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 覆盖路由（与 apply_adagrad_d 共用同一宏模板，按根因/路由取代表用例）：
 *   EZ0004  必选输入缺失（原 OP_CHECK_NULL_WITH_CONTEXT 内部码）
 *   EZ1008  TilingContext / tilingData 缺失（原 OP_CHECK_NULL_WITH_CONTEXT / 仅 PLOG 无首报）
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
#include "../../../../op_host/arch35/apply_adam_d_tiling.h"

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

constexpr const char* kOpName = "ApplyAdamD";

struct RunCaseOptions {
    size_t inputNum = 10; // 收窄输入数模拟节点缺参（index >= InputsNum 时 GetInputDesc 返回空指针）
    bool withTilingData = true; // false 时 GetTilingData 返回空指针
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
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::ApplyAdamDCompileInfo compileInfo = {64, 245760};
    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape tensorShape = {{64, 10, 10, 32}, {64, 10, 10, 32}};
    gert::StorageShape scalarShape = {{1}, {1}};
    // var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad
    std::vector<gert::StorageShape*> allShapes = {&tensorShape, &tensorShape, &tensorShape, &scalarShape, &scalarShape,
                                                  &scalarShape, &scalarShape, &scalarShape, &scalarShape, &tensorShape};
    std::vector<gert::StorageShape*> inputShapes(allShapes.begin(), allShapes.begin() + options.inputNum);
    std::vector<uint32_t> inputInstanceNum(options.inputNum, 1);
    const ge::DataType dtype = ge::DT_FLOAT16;
    const ge::Format format = ge::FORMAT_ND;

    // desc 与 shape 在 faker 中相互独立：对全部 10 个原型输入位设置同 dtype 的 desc，
    // 使 CheckDtype 不因缺省 DT_UNDEFINED 误报 EZ0021；缺参场景仅由 InputShapes/NodeIoNum 收窄驱动。
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(options.inputNum, 3)
                      .IrInstanceNum(inputInstanceNum, {1, 1, 1})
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
                      .NodeOutputTd(0, dtype, format, format)
                      .NodeOutputTd(1, dtype, format, format)
                      .NodeOutputTd(2, dtype, format, format)
                      .InputShapes(inputShapes)
                      .OutputShapes({&tensorShape, &tensorShape, &tensorShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(options.withTilingData ? param.get() : nullptr)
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

class ApplyAdamDTilingErrorCodeTest : public testing::Test {};

// tilingData 缺失：GetTilingData 由框架提供且不上报，本层是唯一能判定该根因的位置，须按 EZ1008 正式首报
// （与 apply_adam_w / apply_adam_w_v2 / apply_momentum 一致；原实现仅 PLOG，导致该失败出口无任何正式码）。
TEST_F(ApplyAdamDTilingErrorCodeTest, null_tiling_data_reports_ez1008_once)
{
    RunCaseOptions options;
    options.withTilingData = false;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_NE(ErrorValue(error, "reason").find("tiling data is null"), std::string::npos);
}

// 必选输入 grad 缺失（节点仅挂接 9 个输入）：CheckShape 对越界 index 取到空 shape，首报 EZ0004 并携带原型参数名。
TEST_F(ApplyAdamDTilingErrorCodeTest, missing_grad_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 9;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "grad");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// TilingForApplyAdamD 入口 context 为空：EZ1008 正式首报（原为裸 OP_LOGE 内部码）。
TEST_F(ApplyAdamDTilingErrorCodeTest, null_tiling_context_reports_ez1008_once)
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

// 正例控制组：合法输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(ApplyAdamDTilingErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(RunCaseOptions{}), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
