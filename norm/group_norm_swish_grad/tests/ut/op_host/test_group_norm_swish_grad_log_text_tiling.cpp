/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include "../../../op_host/group_norm_swish_grad_tiling.h"

namespace {
constexpr const char* kOpType = "GroupNormSwishGrad";

using ReportedErrors = std::vector<ErrorManager::ErrorItem>;

// Value reported for `key` with `error`; empty when the key was not reported.
std::string ArgOf(const ErrorManager::ErrorItem& error, const char* key)
{
    const auto it = error.args_map.find(key);
    return it == error.args_map.end() ? std::string() : it->second;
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

// Platform description of the chip `socVersion` with `coreNum` AIV cores and a UB of `ubSize` bytes.
std::string BuildCompileInfoString(const std::string& socVersion, const std::string& ubSize, const std::string& coreNum)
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
                          "CORE_NUM": )" +
           coreNum + R"(, "socVersion": ")" + socVersion + R"("}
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

// Shapes of the six inputs (dy, mean, rstd, x, gamma, beta) and three outputs (dx, dgamma, dbeta).
struct GroupNormSwishGradTensors {
    gert::StorageShape* dy;
    gert::StorageShape* mean;
    gert::StorageShape* rstd;
    gert::StorageShape* x;
    gert::StorageShape* gamma;
    gert::StorageShape* beta;
    gert::StorageShape* dx;
    gert::StorageShape* dgamma;
    gert::StorageShape* dbeta;
};

// Result of one call of the registered GroupNormSwishGrad tiling entry.
struct GroupNormSwishGradTilingRun {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    size_t tilingDataSize = 0;
    ReportedErrors errors; // messages reported to ErrorManager while tiling ran
};

// Platform and compile info of one GroupNormSwishGrad tiling run. Owns the objects that the faked tiling context
// points to, so tests keep it alive until the tiling call returns.
class GroupNormSwishGradTilingEnv {
public:
    // Ascend910B with 48 AIV cores and a 192 KB UB unless stated otherwise.
    explicit GroupNormSwishGradTilingEnv(const std::string& socVersion = "Ascend910B",
                                         const std::string& ubSize = "196608", const std::string& coreNum = "48")
        : compileInfoString(BuildCompileInfoString(socVersion, ubSize, coreNum))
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

    // Runs the registered tiling entry (tiling_func) on `tensors`.
    GroupNormSwishGradTilingRun Run(const GroupNormSwishGradTensors& tensors, ge::DataType dtype, int64_t numGroups)
    {
        static auto tilingData = gert::TilingData::CreateCap(4096);
        static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        auto holder = gert::TilingContextFaker()
                          .SetOpType(kOpType)
                          .NodeIoNum(6, 3)
                          .IrInstanceNum({1, 1, 1, 1, 1, 1})
                          .InputShapes({tensors.dy, tensors.mean, tensors.rstd, tensors.x, tensors.gamma, tensors.beta})
                          .OutputShapes({tensors.dx, tensors.dgamma, tensors.dbeta})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(5, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(numGroups)},
                                      {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                      {"swish_scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                      {"dgamma_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dbeta_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                          .TilingData(tilingData.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                          .Build();
        GroupNormSwishGradTilingRun run;
        auto* tilingContext = holder.GetContext<gert::TilingContext>();
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
        if (tilingContext == nullptr || opImpl == nullptr || opImpl->tiling == nullptr) {
            ADD_FAILURE() << "GroupNormSwishGrad tiling context or tiling entry is unavailable";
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
    optiling::GroupNormSwishGradCompileInfo compileInfo;
};
} // namespace

// covers group_norm_swish_grad_tiling.cpp:195
// dy 与 x 的 shape 不一致时 CheckInputShape 拒绝，并说明 dy 的 shape 应与 x 的 shape 相同
TEST(GroupNormSwishGradLogTextTiling, dy_shape_mismatch_reports_shapes_should_be_the_same)
{
    GroupNormSwishGradTilingEnv env;
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({2, 32, 2, 2});
    auto x = MakeShape({2, 32, 2, 3});
    auto mean = MakeShape({2, 32});
    auto gamma = MakeShape({32});
    GroupNormSwishGradTensors tensors{&dy, &mean, &mean, &x, &gamma, &gamma, &dy, &gamma, &gamma};
    const auto run = env.Run(tensors, ge::DT_FLOAT, 32);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED);
    const char* reason = "Input shape check failed: the shape of dy should be the same as the shape of x";
    const auto* cause = FindReportedByReason(run.errors, reason);
    ASSERT_NE(cause, nullptr) << Describe(run.errors);
    EXPECT_EQ(ArgOf(*cause, "param_names"), "dy,x");
}

// covers group_norm_swish_grad_tiling.cpp:225
// mean.shape[0] 与 N 不一致时给出两个数值，并说明 mean.shape[0] 应与 N (x.shape[0]) 相同
TEST(GroupNormSwishGradLogTextTiling, mean_first_dim_mismatch_reports_sizes_should_be_the_same)
{
    GroupNormSwishGradTilingEnv env;
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({2, 32, 2, 2});
    auto mean = MakeShape({4, 32});
    auto gamma = MakeShape({32});
    GroupNormSwishGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &gamma, &dy, &gamma, &gamma};
    const auto run = env.Run(tensors, ge::DT_FLOAT, 32);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED);
    const auto* cause = FindReportedByReason(run.errors,
                                             "Shape check failed: mean.shape[0] should be the same as N (x.shape[0])");
    ASSERT_NE(cause, nullptr) << Describe(run.errors);
    EXPECT_EQ(ArgOf(*cause, "param_names"), "mean,dy");
    EXPECT_EQ(ArgOf(*cause, "incorrect_sizes"), "4,2");
}

// covers group_norm_swish_grad_tiling.cpp:231
// mean 与 rstd 的 shape 不一致时 CheckInputShape 拒绝，并说明两者的 shape 应相同
TEST(GroupNormSwishGradLogTextTiling, mean_rstd_shape_mismatch_reports_shapes_should_be_the_same)
{
    GroupNormSwishGradTilingEnv env;
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({2, 32, 2, 2});
    auto mean = MakeShape({2, 32});
    auto rstd = MakeShape({2, 16});
    auto gamma = MakeShape({32});
    GroupNormSwishGradTensors tensors{&dy, &mean, &rstd, &dy, &gamma, &gamma, &dy, &gamma, &gamma};
    const auto run = env.Run(tensors, ge::DT_FLOAT, 32);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED);
    const auto* cause = FindReportedByReason(run.errors,
                                             "Shape check failed: the shapes of mean and rstd should be the same.");
    ASSERT_NE(cause, nullptr) << Describe(run.errors);
    EXPECT_EQ(ArgOf(*cause, "param_names"), "mean,rstd");
}

// covers group_norm_swish_grad_tiling.cpp:638
// covers group_norm_swish_grad_tiling.cpp:790
// 正常 tiling 成功：Init 的 "Tiling initializing." 与 TilingDataPrint 的 "workSpaceSize: %ld bytes." 所在路径被执行
// （UT 丢弃日志，不断言文本）
TEST(GroupNormSwishGradLogTextTiling, successful_tiling_runs_debug_log_paths)
{
    GroupNormSwishGradTilingEnv env;
    ASSERT_EQ(env.ParseCompileInfo(), ge::GRAPH_SUCCESS);
    auto dy = MakeShape({12, 64, 128, 128});
    auto mean = MakeShape({12, 32});
    auto gamma = MakeShape({64});
    GroupNormSwishGradTensors tensors{&dy, &mean, &mean, &dy, &gamma, &gamma, &dy, &gamma, &gamma};
    const auto run = env.Run(tensors, ge::DT_FLOAT, 32);
    EXPECT_EQ(run.status, ge::GRAPH_SUCCESS) << Describe(run.errors);
    EXPECT_EQ(run.tilingKey, 0U);
    EXPECT_GT(run.tilingDataSize, 0U);
}
