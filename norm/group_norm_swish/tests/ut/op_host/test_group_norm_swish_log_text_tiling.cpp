/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include "../../../op_host/group_norm_swish_tiling.h"

namespace {
constexpr const char* kOpType = "GroupNormSwish";

// Platform description of an Ascend910B chip (48 cores, 192 KB UB).
constexpr const char* kCompileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";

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

// Fills `platformInfo` with the resources of the platform described by `compileInfoString`.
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

// Shapes of the three inputs (x, gamma, beta) and three outputs (y, mean, rstd) of GroupNormSwish.
struct GroupNormSwishTensors {
    gert::StorageShape* x;
    gert::StorageShape* gamma;
    gert::StorageShape* beta;
    gert::StorageShape* y;
    gert::StorageShape* mean;
    gert::StorageShape* rstd;
};

// Result of one call of the registered GroupNormSwish tiling entry.
struct GroupNormSwishTilingRun {
    ge::graphStatus status = ge::GRAPH_FAILED;
    ReportedErrors errors; // messages reported to ErrorManager while tiling ran
};

// Platform resources of one GroupNormSwish tiling run; the faked tiling context points to them.
class GroupNormSwishTilingEnv {
public:
    GroupNormSwishTilingEnv()
    {
        (void)platformInfo.Init();
        SetPlatformResource(kCompileInfoString, platformInfo);
    }

    // Runs the registered tiling entry (tiling_func) on `tensors`.
    GroupNormSwishTilingRun Run(const GroupNormSwishTensors& tensors, ge::DataType dtype, int64_t numGroups)
    {
        static auto tilingData = gert::TilingData::CreateCap(4096);
        static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        auto holder = gert::TilingContextFaker()
                          .SetOpType(kOpType)
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({tensors.x, tensors.gamma, tensors.beta})
                          .OutputShapes({tensors.y, tensors.mean, tensors.rstd})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(numGroups)},
                                      {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                      {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                                      {"activate_swish", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                      {"swish_scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)}})
                          .TilingData(tilingData.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                          .Build();
        GroupNormSwishTilingRun run;
        auto* tilingContext = holder.GetContext<gert::TilingContext>();
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
        if (tilingContext == nullptr || opImpl == nullptr || opImpl->tiling == nullptr) {
            ADD_FAILURE() << "GroupNormSwish tiling context or tiling entry is unavailable";
            return run;
        }
        run.errors = CollectReportedErrors([&] { run.status = opImpl->tiling(tilingContext); });
        return run;
    }

private:
    fe::PlatFormInfos platformInfo;
    optiling::GroupNormSwishCompileInfo compileInfo;
};
} // namespace

// covers group_norm_swish_tiling.cpp:142
// gamma 的元素数与 x 的 channel 不一致时，输入校验拒绝并给出期望的 channel 与当前的 size
TEST(GroupNormSwishLogTextTiling, gamma_size_mismatch_reports_expected_channel)
{
    GroupNormSwishTilingEnv env;
    auto x = MakeShape({1, 64, 8, 8});
    auto gamma = MakeShape({63});
    auto beta = MakeShape({64});
    auto mean = MakeShape({32});
    GroupNormSwishTensors tensors{&x, &gamma, &beta, &x, &mean, &mean};
    const auto run = env.Run(tensors, ge::DT_FLOAT16, 32);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED);
    const auto* cause = FindReportedByReason(run.errors, "The shape of gamma must be the same as the channel (64)");
    ASSERT_NE(cause, nullptr) << Describe(run.errors);
    EXPECT_EQ(ArgOf(*cause, "param_name"), "gamma");
    EXPECT_EQ(ArgOf(*cause, "reason"),
              "The shape of gamma must be the same as the channel (64), but the current size is 63.");
}

// covers group_norm_swish_tiling.cpp:161
// beta 的元素数与 x 的 channel 不一致时，输入校验拒绝并给出期望的 channel 与当前的 size
TEST(GroupNormSwishLogTextTiling, beta_size_mismatch_reports_expected_channel)
{
    GroupNormSwishTilingEnv env;
    auto x = MakeShape({1, 64, 8, 8});
    auto gamma = MakeShape({64});
    auto beta = MakeShape({16});
    auto mean = MakeShape({32});
    GroupNormSwishTensors tensors{&x, &gamma, &beta, &x, &mean, &mean};
    const auto run = env.Run(tensors, ge::DT_FLOAT16, 32);
    ASSERT_EQ(run.status, ge::GRAPH_FAILED);
    const auto* cause = FindReportedByReason(run.errors, "The shape of beta must be the same as the channel (64)");
    ASSERT_NE(cause, nullptr) << Describe(run.errors);
    EXPECT_EQ(ArgOf(*cause, "param_name"), "beta");
    EXPECT_EQ(ArgOf(*cause, "reason"),
              "The shape of beta must be the same as the channel (64), but the current size is 16.");
}
