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
 * \file test_apply_adagrad_d_error_code_tiling.cpp
 * \brief ApplyAdagradD host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 断言口径：返回 GRAPH_FAILED；错误码精确等于目标码（精确相等本身即排除内部码）；
 * 关键 Arglist 字段按实现断言；单故障 error.count==1（首错唯一，验证外层不重复上报）。
 *
 * 覆盖路由（与同族其余调用点共用同一宏模板，按根因/路由取代表用例，不按调用点复制）：
 *   EZ0004  必选输入 shape 缺失（CheckIsScalar 返回 graphStatus 后不再被隐式转 true 放行）
 *   EZ0009  lr 非标量（原裸 OP_LOGE 内部码）
 *   EZ0021  输入 dtype 不一致（外层 "Dtype check failed." 去重）
 *   EZ1008  TilingContext / tilingData 缺失（原 OP_CHECK_NULL_WITH_CONTEXT / 裸 OP_LOGE 内部码）
 * 未覆盖（faker 限制，走查 + 编译 + 静态审计覆盖）：
 *   - compileInfo 缺失：TilingContextFaker 在 CompileInfo 为空时 Build() 得到空 context；
 *   - ElewiseBaseTiling::DoTiling 失败透传：需 opbase 内部 UB 阈值知识才能稳定构造，
 *     本层使用 OP_LOGE_WITHOUT_REPORT（无 REPORT_* 调用），由扫描器 0 候选 + 审计 LOG_ONLY_RETURN 佐证。
 */

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../op_host/arch35/apply_adagrad_d_tiling_arch35.h"

using namespace ge;

namespace {
// ErrorManager 上下文隔离方式与 gelu_v2 / hard_sigmoid_grad 的 host UT 一致：
// 用独立 work_stream_id 记录，避免共享 Host UT 进程内的用例串扰。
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

constexpr const char* kOpName = "ApplyAdagradD";

struct RunCaseOptions {
    bool lrNotScalar = false;
    int32_t dtypeMismatchIdx = -1; // 注入单输入 dtype 偏差
    int32_t missingShapeIdx = -1;  // 对应位 InputShapes 置空
    bool withCompileInfo = true;
    bool withTilingData = true;
    bool withWorkspace = true;
    bool updateSlots = false;
    size_t inputNum = 4; // 收窄输入数模拟节点缺参：index >= inputs_num_ 时 GetInputDesc/GetInputShape 返回空指针
    size_t outputNum = 2; // 收窄输出数模拟输出缺失：index >= outputs_num_ 时 GetOutputDesc 返回空指针
};

void InitPlatForm(fe::PlatFormInfos& platformInfo, map<string, string>& socInfos, map<string, string>& aicoreSpec,
                  map<string, string>& intrinsics)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2out": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    platformInfo.Init();
}

ge::graphStatus RunTilingCase(const RunCaseOptions& options)
{
    std::string opType(kOpName);
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        return static_cast<ge::graphStatus>(ge::GRAPH_FAILED + 100);
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    fe::PlatFormInfos platformInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatForm(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ApplyAdagradDCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 196608;

    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

    gert::StorageShape tensorShape = {{768, 5}, {768, 5}};
    gert::StorageShape scalarShape = {{1}, {1}};
    gert::StorageShape nonScalarShape = {{2, 2}, {2, 2}};
    gert::StorageShape lrShape = options.lrNotScalar ? nonScalarShape : scalarShape;
    const ge::DataType varDtype = ge::DT_FLOAT;
    const ge::DataType mismatchDtype = ge::DT_FLOAT16;

    std::vector<gert::StorageShape*> inputShapes = {&tensorShape, &tensorShape, &lrShape, &tensorShape};
    if (options.missingShapeIdx >= 0 && options.missingShapeIdx < 4) {
        inputShapes[options.missingShapeIdx] = nullptr;
    }
    inputShapes.resize(options.inputNum);
    std::vector<gert::StorageShape*> outputShapes(options.outputNum, &tensorShape);
    std::vector<uint32_t> inputInstanceNum(options.inputNum, 1);
    std::vector<uint32_t> outputInstanceNum(options.outputNum, 1);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"update_slots", Ops::NN::AnyValue::CreateFrom<bool>(options.updateSlots)},
        {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}};
    // desc 与 shape 在 faker 中相互独立：对全部 4 个原型输入位设置同 dtype 的 desc，避免缺省 DT_UNDEFINED 误报 EZ0021
    gert::TilingContextFaker faker; // 不可拷贝，默认构造后链式设置
    faker.SetOpType(kOpName)
        .NodeIoNum(options.inputNum, options.outputNum)
        .IrInstanceNum(inputInstanceNum, outputInstanceNum)
        .NodeInputTd(0, options.dtypeMismatchIdx == 0 ? mismatchDtype : varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, options.dtypeMismatchIdx == 1 ? mismatchDtype : varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, options.dtypeMismatchIdx == 2 ? mismatchDtype : varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, options.dtypeMismatchIdx == 3 ? mismatchDtype : varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(options.withCompileInfo ? &compileInfo : nullptr)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeAttrs(attrs)
        .TilingData(options.withTilingData ? param.get() : nullptr)
        .Workspace(options.withWorkspace ? wsSize : nullptr);
    // 仅对实际挂接的输出位设置 desc：faker 对 Outputs 不做实例数对齐，多设会导致 context 越界
    for (size_t idx = 0; idx < options.outputNum; ++idx) {
        faker.NodeOutputTd(idx, varDtype, ge::FORMAT_ND, ge::FORMAT_ND);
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

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
}

class ApplyAdagradDTilingErrorCodeTest : public testing::Test {};

// 必选输入 grad 的 shape 缺失：CheckShape 首报 EZ0004 且携带参数名。
// 说明：faker 对中间位 InputShapes 置空会按实例数重排后续槽位，故取末位 grad 构造空槽；
// CheckIsScalar(LR) 内的同款判空走同一宏模板（OP_CHECK_NULL_WITH_INVALID_INPUT + kInputNames[inputIdx]），
// 且该函数已改为返回 graphStatus，不再出现 OP_CHECK_NULL_WITH_CONTEXT 的 GRAPH_FAILED 隐式转 true 放行缺陷。
TEST_F(ApplyAdagradDTilingErrorCodeTest, missing_grad_shape_reports_ez0004_once)
{
    RunCaseOptions options;
    options.missingShapeIdx = 3; // grad
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "grad");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// lr 非标量：用户可构造的单参数 shape 约束错误 → EZ0009，且仅 1 条首错（原为裸 OP_LOGE 内部码）。
TEST_F(ApplyAdagradDTilingErrorCodeTest, lr_not_scalar_reports_ez0009_once)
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
    EXPECT_EQ(ErrorValue(error, "reason"), "Input must be a scalar or a tensor with one element");
}

// accum dtype 与 var 不一致：CheckDtype 首报 EZ0021；RunTiling 外层不再追加 "Dtype check failed." 内部码。
TEST_F(ApplyAdagradDTilingErrorCodeTest, dtype_mismatch_reports_ez0021_once)
{
    RunCaseOptions options;
    options.dtypeMismatchIdx = 1; // accum
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0021");
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "accum and var");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dtypes"), "DT_FLOAT16 and DT_FLOAT");
    EXPECT_EQ(ErrorValue(error, "reason"), "Their dtypes should be the same");
}

// TilingForApplyAdagradD 入口 context 为空：EZ1008 正式首报（原为裸 OP_LOGE 内部码）。
TEST_F(ApplyAdagradDTilingErrorCodeTest, null_tiling_context_reports_ez1008_once)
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

// compileInfo 缺失：TilingContextFaker 在 CompileInfo 为空时 Build() 得到空 context（框架 faker 限制），
// 该路径无法在 host UT 中构造，改为代码走查 + 编译验证覆盖（OP_CHECK_NULL_EXEC_FAILURE → EZ1008）。

// tilingData 缺失：EZ1008（原为裸 OP_LOGE 内部码 "Get EleBaseTilingData from context failed"）。
TEST_F(ApplyAdagradDTilingErrorCodeTest, null_tiling_data_reports_ez1008_once)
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

// 正例控制组：合法输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(ApplyAdagradDTilingErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(RunCaseOptions{}), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

// 合法输入 + update_slots=true：覆盖 DoUpdateSlotsTiling 成功路径
TEST_F(ApplyAdagradDTilingErrorCodeTest, update_slots_true_valid_reports_no_error)
{
    RunCaseOptions options;
    options.updateSlots = true;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

// 输出 accum 缺失（节点仅挂接 1 个输出）：CheckDtype 输出循环首报 EZ0004
TEST_F(ApplyAdagradDTilingErrorCodeTest, missing_output_desc_reports_ez0004_once)
{
    RunCaseOptions options;
    options.outputNum = 1;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(ErrorValue(error, "param_name"), "accum");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// 必选输入 grad 的 desc 缺失（节点仅挂接 3 个输入）：CheckDtype 输入循环判空首报 EZ0004
TEST_F(ApplyAdagradDTilingErrorCodeTest, missing_input_desc_reports_ez0004_once)
{
    RunCaseOptions options;
    options.inputNum = 3;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(ErrorValue(error, "param_name"), "grad");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// workspace 缓冲缺失：SetTilingData 按 EZ1008 首报
TEST_F(ApplyAdagradDTilingErrorCodeTest, null_workspace_reports_ez1008_once)
{
    RunCaseOptions options;
    options.withWorkspace = false;
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingCase(options), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("workspace sizes is null"), std::string::npos);
}

// ---- TilingParse 入口（KernelRunContextFaker 构造，与存量 adam_apply_one UT 写法一致）----
ge::graphStatus RunTilingParseCase(bool withCompileInfo)
{
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling_parse;
    std::string compileInfoString = R"({})";
    fe::PlatFormInfos platformInfo;
    optiling::ApplyAdagradDCompileInfo compileInfo{};
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({withCompileInfo ? static_cast<void*>(&compileInfo) : nullptr})
                            .Build();
    return tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());
}

TEST_F(ApplyAdagradDTilingErrorCodeTest, tiling_parse_null_compile_info_reports_ez1008_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(false), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008");
    EXPECT_NE(ErrorValue(error, "reason").find("compile info is null"), std::string::npos);
}

// TilingParse 合法输入：GRAPH_SUCCESS 且无错误记录（覆盖 TilingPrepare 正常路径）
TEST_F(ApplyAdagradDTilingErrorCodeTest, tiling_parse_valid_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunTilingParseCase(true), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
