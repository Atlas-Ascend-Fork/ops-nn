/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Drives the log statements of the mix template in group_norm_grad_tiling_arch35.cpp. Two of its failure logs
// cannot be executed: "Error:[UbTiling] mode2UbCapEle_ is 0, ..." (:271) is only reached with mode2OneLoopSize_ == 0,
// which already divides by zero on the lines before it, and "Failed to calculate regbase stage 2 tiling" (:434)
// guards Stage2Tiling(), which only ever returns ge::GRAPH_SUCCESS.

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../op_host/group_norm_grad_tiling_arch35.h"

namespace {
constexpr const char* kOpType = "GroupNormGrad";

using ReportedErrors = std::vector<ErrorManager::ErrorItem>;

// Value reported for `key` with `error`; empty when the key was not reported.
std::string ArgOf(const ErrorManager::ErrorItem& error, const char* key)
{
    const auto it = error.args_map.find(key);
    return it == error.args_map.end() ? std::string() : it->second;
}

// The ErrorManager messages as text, one per line.
std::string TextOf(const ReportedErrors& errors)
{
    std::string text;
    for (const auto& error : errors) {
        text += "[" + error.error_id + "] " + error.error_message + "\n";
    }
    return text;
}

// The ErrorManager messages together with their key/value arguments, for diagnostics.
std::string Describe(const ReportedErrors& errors)
{
    std::string text;
    for (const auto& error : errors) {
        text += "[" + error.error_id + "] " + error.error_message;
        for (const auto& arg : error.args_map) {
            text += " " + arg.first + "=" + arg.second;
        }
        text += "\n";
    }
    return text;
}

// Runs `action` and returns every message the operator reported to ErrorManager while it ran, oldest first.
template <typename Action>
ReportedErrors CollectReportedErrors(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    auto errors = manager.GetRawErrorMessages();
    (void)manager.GetRawErrorMessages();
    return errors;
}

// Runs `action` and returns the text of every ErrorManager message reported while it ran.
template <typename Action>
std::string CollectReportedMessages(Action action)
{
    return TextOf(CollectReportedErrors(action));
}

// First reported message whose "reason" argument contains `reasonPart`, or nullptr when there is none.
const ErrorManager::ErrorItem* FindReportedByReason(const ReportedErrors& errors, const char* reasonPart)
{
    for (const auto& error : errors) {
        if (ArgOf(error, "reason").find(reasonPart) != std::string::npos) {
            return &error;
        }
    }
    return nullptr;
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Platform description of an Ascend950 (RegBase) chip; `ubSize` is its UB size in bytes.
std::string BuildCompileInfoString(const std::string& ubSize)
{
    return R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
}

// Fills `platformInfo` with the SoC/AICore resources parsed from `compileInfoString`.
void SetPlatformResource(const std::string& compileInfoString, fe::PlatFormInfos& platformInfo)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> version;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, version);
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo.SetPlatformRes("version", version);
}

// Shapes of the five inputs (dy, mean, rstd, x, gamma) and three outputs (dx, dgamma, dbeta) of GroupNormGrad.
struct GroupNormGradTensors {
    gert::StorageShape* dy;
    gert::StorageShape* mean;
    gert::StorageShape* rstd;
    gert::StorageShape* x;
    gert::StorageShape* gamma;
    gert::StorageShape* dx;
    gert::StorageShape* dgamma;
    gert::StorageShape* dbeta;
};

// Result of one call of the registered GroupNormGrad tiling entry.
struct GroupNormGradTilingRun {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    size_t tilingDataSize = 0;
    ReportedErrors errors; // messages reported to ErrorManager while tiling ran
};

// Platform and compile info of one Ascend950 GroupNormGrad tiling run. Owns the objects that the faked tiling
// context points to, so tests keep it alive until the tiling call returns.
class GroupNormGradTilingEnv {
public:
    // `ubSize` is the UB size in bytes of the platform.
    explicit GroupNormGradTilingEnv(const std::string& ubSize) : compileInfoString(BuildCompileInfoString(ubSize))
    {
        (void)platformInfo.Init();
        SetPlatformResource(compileInfoString, platformInfo);
    }

    // Runs the registered tiling_parse, i.e. fills the compile info from the platform as a real run does.
    ge::graphStatus ParseCompileInfo()
    {
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
        if (opImpl == nullptr) {
            return ge::GRAPH_FAILED;
        }
        auto kernelHolder = gert::KernelRunContextFaker()
                                .KernelIONum(2, 1)
                                .Inputs({const_cast<char*>(compileInfoString.c_str()),
                                         reinterpret_cast<void*>(&platformInfo)})
                                .Outputs({static_cast<void*>(&compileInfo)})
                                .Build();
        auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
        if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
            !parseContext->GetPlatformInfo()->Init()) {
            return ge::GRAPH_FAILED;
        }
        SetPlatformResource(compileInfoString, *parseContext->GetPlatformInfo());
        return opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>());
    }

    // Faked tiling context for `tensors`; the tiling-data and workspace buffers are shared by all contexts.
    gert::KernelRunContextHolder BuildTilingContext(const GroupNormGradTensors& tensors, ge::DataType tensorDtype,
                                                    ge::DataType paramDtype, int64_t numGroups)
    {
        static auto tilingData = gert::TilingData::CreateCap(5120);
        static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        return gert::TilingContextFaker()
            .SetOpType(kOpType)
            .NodeIoNum(5, 3)
            .IrInstanceNum({1, 1, 1, 1, 1})
            .InputShapes({tensors.dy, tensors.mean, tensors.rstd, tensors.x, tensors.gamma})
            .OutputShapes({tensors.dx, tensors.dgamma, tensors.dbeta})
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
            .NodeInputTd(0, tensorDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, tensorDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(4, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, tensorDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(2, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(numGroups)},
                        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                        {"dx_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                        {"dgamma_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                        {"dbeta_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
            .TilingData(tilingData.get())
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
            .Build();
    }

    // Runs the registered tiling entry on a context built for `tensors`.
    GroupNormGradTilingRun RunRegisteredTiling(const GroupNormGradTensors& tensors, ge::DataType tensorDtype,
                                               ge::DataType paramDtype, int64_t numGroups)
    {
        auto holder = BuildTilingContext(tensors, tensorDtype, paramDtype, numGroups);
        auto* tilingContext = holder.GetContext<gert::TilingContext>();
        GroupNormGradTilingRun run;
        if (tilingContext == nullptr) {
            ADD_FAILURE() << "failed to build the tiling context";
            return run;
        }
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
        if (opImpl == nullptr || opImpl->tiling == nullptr) {
            ADD_FAILURE() << "GroupNormGrad tiling is not registered";
            return run;
        }
        run.errors = CollectReportedErrors([&] { run.status = opImpl->tiling(tilingContext); });
        run.tilingKey = tilingContext->GetTilingKey();
        run.tilingDataSize = tilingContext->GetRawTilingData()->GetDataSize();
        return run;
    }

private:
    std::string compileInfoString;
    fe::PlatFormInfos platformInfo;
    optiling::GroupNormGradCompileInfo compileInfo;
};

// Exposes the protected tiling steps of the mix template so that single statements can be driven directly.
struct GroupNormGradMixTilingProbe : optiling::GroupNormGradRegBaseMixTiling {
    using GroupNormGradRegBaseMixTiling::GroupNormGradRegBaseMixTiling;

    ge::graphStatus RunGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }

    ge::graphStatus RunGetPlatformInfo() { return GetPlatformInfo(); }

    ge::graphStatus RunDoOpTiling() { return DoOpTiling(); }
};
} // namespace

// covers group_norm_grad_tiling_arch35.cpp:50
// C=0 且 gamma 为空时 mix 模板逐维校验失败后记录 "Input check failed, see the error reported above."
// 注册入口按优先级先调度 cpg×hw 模板（走基类 GetShapeAttrsInfo），这里直接驱动 mix 模板覆盖其文案
TEST(GroupNormGradLogTextTiling, input_check_failure_reports_see_the_error_reported_above)
{
    GroupNormGradTilingEnv env("245760");
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({1, 0, 1, 1});
    auto mean = MakeShape({1, 1});
    auto gamma = MakeShape({0});
    GroupNormGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &dy, &gamma, &gamma};
    auto holder = env.BuildTilingContext(tensors, ge::DT_FLOAT, ge::DT_FLOAT, 1);
    ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
    GroupNormGradMixTilingProbe tiling(holder.GetContext<gert::TilingContext>());
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.RunGetShapeAttrsInfo(); });
    ASSERT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(TextOf(errors).find("Input check failed, see the error reported above."), std::string::npos)
        << Describe(errors);
    const auto* cause = FindReportedByReason(errors, "All axes of dy must be greater or equal to 1");
    ASSERT_NE(cause, nullptr) << Describe(errors);
    EXPECT_EQ(ArgOf(*cause, "param_name"), "dy");
}

// covers group_norm_grad_tiling_arch35.cpp:86
// gamma 元素数与 C 不一致时 ParamsCheck 已上报具体原因，外层记录 "Params check failed, see the error reported above."
TEST(GroupNormGradLogTextTiling, params_check_failure_reports_see_the_error_reported_above)
{
    GroupNormGradTilingEnv env("245760");
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({2, 64, 32, 32});
    auto mean = MakeShape({2, 32});
    auto gamma = MakeShape({63});
    GroupNormGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &dy, &gamma, &gamma};
    auto holder = env.BuildTilingContext(tensors, ge::DT_FLOAT, ge::DT_FLOAT, 32);
    ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
    GroupNormGradMixTilingProbe tiling(holder.GetContext<gert::TilingContext>());
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.RunGetShapeAttrsInfo(); });
    ASSERT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(TextOf(errors).find("Params check failed, see the error reported above."), std::string::npos)
        << Describe(errors);
    const auto* cause = FindReportedByReason(
        errors, "The shape size of gamma must be the same as C(dim[1] of dy), where C is 64");
    ASSERT_NE(cause, nullptr) << Describe(errors);
    EXPECT_EQ(ArgOf(*cause, "param_name"), "gammaSize");
}

// covers group_norm_grad_tiling_arch35.cpp:429
// 输入校验已拦截白名单外的 dtype，这里把公共参数改成非法 dtype 使 GetTypeSize 返回 0，BlockTiling 失败后外层记录
// "Failed to calculate block tiling"
TEST(GroupNormGradLogTextTiling, block_tiling_failure_reports_failed_to_calculate_block_tiling)
{
    GroupNormGradTilingEnv env("245760");
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({1, 64, 32, 32});
    auto mean = MakeShape({1, 32});
    auto gamma = MakeShape({64});
    GroupNormGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &dy, &gamma, &gamma};
    auto holder = env.BuildTilingContext(tensors, ge::DT_FLOAT, ge::DT_FLOAT, 32);
    ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
    GroupNormGradMixTilingProbe tiling(holder.GetContext<gert::TilingContext>());
    ASSERT_EQ(tiling.RunGetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.RunGetPlatformInfo(), ge::GRAPH_SUCCESS);
    tiling.commonParams.tTypeStr = ge::DT_INT32;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = tiling.RunDoOpTiling(); });
    ASSERT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("Failed to calculate block tiling"), std::string::npos) << messages;
    EXPECT_NE(messages.find("Calculated tTypeBytes_ is zero"), std::string::npos) << messages;
}

// covers group_norm_grad_tiling_arch35.cpp:430
// fp16 且 C/num_groups=8000 时 mix 模板预留 UB（160064 字节）超过 150000 字节平台 UB，UbTiling 失败后外层记录 "Failed
// to calculate UB tiling" N*G=17 > coreNum/4（UT 环境 coreNum=64），不满足 cpg×hw 重计算模板的小NG准入； Cpg×HxW×2B =
// 64000，cpg×hw 全载模板放不下 dy/x/dx 三份 tile（192000 > 150000），故由 mix 模板承接并在 UbTiling 失败
TEST(GroupNormGradLogTextTiling, ub_tiling_failure_reports_failed_to_calculate_ub_tiling)
{
    GroupNormGradTilingEnv env("150000");
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({17, 8000, 4, 1});
    auto mean = MakeShape({17, 1});
    auto gamma = MakeShape({8000});
    GroupNormGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &dy, &gamma, &gamma};
    const auto run = env.RunRegisteredTiling(tensors, ge::DT_FLOAT16, ge::DT_FLOAT16, 1);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED) << "tilingKey=" << run.tilingKey << Describe(run.errors);
    const auto messages = TextOf(run.errors);
    EXPECT_NE(messages.find("Error:[UbTiling] ubSize less than reserveSpace"), std::string::npos)
        << Describe(run.errors);
    EXPECT_NE(messages.find("Failed to calculate UB tiling"), std::string::npos) << Describe(run.errors);
}

// covers group_norm_grad_batch_group_full_load_tiling_arch35.cpp PostTiling -> PrintTilingData
// 正常 RegBase tiling 成功时 PostTiling -> PrintTilingData 执行 DEBUG 日志（UT 丢弃日志，不断言文本）
// 注册入口按优先级调度（empty=100 → cpg×hw 全载=110 → cpg×hw 重计算=120 → mix=200），
// 该形状由 cpg×hw 全载模板接管，tilingKey=601（fp32/fp32）
TEST(GroupNormGradLogTextTiling, successful_tiling_runs_workspace_size_debug_log)
{
    GroupNormGradTilingEnv env("245760");
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({12, 64, 32, 32});
    auto mean = MakeShape({12, 32});
    auto gamma = MakeShape({64});
    GroupNormGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &dy, &gamma, &gamma};
    const auto run = env.RunRegisteredTiling(tensors, ge::DT_FLOAT, ge::DT_FLOAT, 32);
    EXPECT_EQ(run.status, ge::GRAPH_SUCCESS) << Describe(run.errors);
    EXPECT_EQ(run.tilingKey, 601U);
    EXPECT_GT(run.tilingDataSize, 0U);
}
