/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "../../../op_host/dequant_swiglu_quant_tiling.h"

namespace {
using LastAxis = optiling::DequantSwigluQuantV35DskTiling;
using NonLastAxis = optiling::DequantSwigluQuantV35NlastTiling;

template <typename Run>
void ExpectTilingFailure(Run run, const std::string& reason)
{
    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    ASSERT_EQ(run(), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_EQ(errors[0].args_map.at("opName"), "DequantSwigluQuant");
    const auto& actual = errors[0].args_map.at("reason");
    EXPECT_NE(actual.find(reason), std::string::npos) << actual;
}

class DequantArch35Errors : public testing::Test {
protected:
    fe::PlatFormInfos platform;
    optiling::DequantSwigluQuantCompileInfo compileInfo;
    decltype(gert::TilingData::CreateCap(4096)) data = gert::TilingData::CreateCap(4096);
    decltype(gert::ContinuousVector::Create<size_t>(1)) workspace = gert::ContinuousVector::Create<size_t>(1);

    void SetUbSize(size_t bytes)
    {
        std::map<std::string, std::string> spec = {{"ub_size", std::to_string(bytes)}};
        platform.SetPlatformRes("AICoreSpec", spec);
    }

    void SetUp() override
    {
        ASSERT_TRUE(platform.Init());
        std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
        std::map<std::string, std::string> cores = {{"core_type_list", "AICore"}, {"ai_core_cnt", "64"}};
        platform.SetPlatformRes("version", version);
        platform.SetPlatformRes("SoCInfo", cores);
        platform.SetCoreNumByCoreType("AICore");
        SetUbSize(245760);
    }

    gert::KernelRunContextHolder Build(bool last, bool declareScale = true)
    {
        gert::StorageShape x({4, 718}, {4, 718}), weight({1, 718}, {1, 718}), act({4}, {4}), group({1}, {1});
        const int64_t width = last ? 359 : 718;
        const int64_t rows = last ? 4 : 2;
        gert::StorageShape quant({1, width}, {1, width}), y({rows, width}, {rows, width}), scale({rows}, {rows});
        // Static last-axis uses all seven inputs; dynamic non-last-axis omits offset and group.
        gert::TilingContextFaker faker;
        faker.SetOpType("DequantSwigluQuant")
            .NodeIoNum(last ? 7 : 5, declareScale ? 2 : 1)
            .IrInstanceNum({1, 1, 1, 1, 1, last ? 1U : 0U, last ? 1U : 0U});
        if (last) {
            faker.InputShapes({&x, &weight, &act, &weight, &quant, &quant, &group})
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
        } else {
            faker.InputShapes({&x, &weight, &act, &weight, &quant});
        }
        if (declareScale) {
            faker.OutputShapes({&y, &scale}).NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        } else {
            faker.OutputShapes({&y});
        }
        return faker.NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                        {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>(last ? "static" : "dynamic")},
                        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                        {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                        {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(last ? -1 : 0)}})
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<char*>(&platform))
            .TilingData(data.get())
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
            .Build();
    }
};

TEST_F(DequantArch35Errors, DeclaredTensorMissingShape)
{
    const std::vector<std::string> tensors = {"input x",           "input weight_scale", "input activation_scale",
                                              "input bias",        "input quant_scale",  "input quant_offset",
                                              "input group_index", "output y",           "output scale"};
    for (size_t i = 0; i < tensors.size(); ++i) {
        SCOPED_TRACE(tensors[i]);
        auto holder = Build(true);
        auto ctx = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(ctx, nullptr);
        ASSERT_EQ(LastAxis(ctx).DoTiling(), ge::GRAPH_SUCCESS);
        auto slot = holder.GetContext<gert::KernelContext>()->MutableInput(i);
        ASSERT_NE(slot, nullptr);
        ASSERT_FALSE(slot->HasDeleter());
        slot->Set(nullptr, nullptr);
        ExpectTilingFailure([&] { return LastAxis(ctx).DoTiling(); }, "Missing tiling storage shape for " + tensors[i]);
    }
}

TEST_F(DequantArch35Errors, MissingContext)
{
    ExpectTilingFailure([] { return LastAxis(nullptr).DoTiling(); }, "Missing tiling context");
}

TEST_F(DequantArch35Errors, UndeclaredScaleOutput)
{
    auto holder = Build(true, false);
    auto ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(ctx->GetOutputDesc(1), nullptr);
    ExpectTilingFailure([&] { return LastAxis(ctx).DoTiling(); }, "Missing tiling descriptor for output scale");
}

TEST_F(DequantArch35Errors, MissingPlatformOrWorkspace)
{
    for (bool last : {true, false}) {
        for (bool withPlatform : {true, false}) {
            SCOPED_TRACE(testing::Message() << "last=" << last << ", platform=" << withPlatform);
            auto holder = Build(last);
            auto ctx = holder.GetContext<gert::TilingContext>();
            ASSERT_NE(ctx, nullptr);
            auto kernel = holder.GetContext<gert::KernelContext>();
            if (withPlatform) {
                auto slot = kernel->GetOutput(gert::TilingContext::kOutputWorkspace);
                ASSERT_NE(slot, nullptr);
                ASSERT_FALSE(slot->HasDeleter());
                slot->Set(nullptr, nullptr);
            } else {
                auto info = ctx->GetComputeNodeInfo();
                const auto compile = info->GetInputsNum() + info->GetOutputsNum();
                for (auto index : {compile, compile + 1U}) {
                    auto slot = kernel->MutableInput(index);
                    ASSERT_NE(slot, nullptr);
                    ASSERT_FALSE(slot->HasDeleter());
                    slot->Set(nullptr, nullptr);
                }
            }
            ExpectTilingFailure(
                [&] { return last ? LastAxis(ctx).DoTiling() : NonLastAxis(ctx).DoTiling(); },
                withPlatform ? "Missing workspace size slot" : "Neither platform info nor compile info");
        }
    }
}

TEST_F(DequantArch35Errors, ValidShapeDoesNotFitInUb)
{
    for (bool last : {true, false}) {
        SCOPED_TRACE(last);
        SetUbSize(245760);
        auto holder = Build(last);
        auto ctx = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(ctx, nullptr);
        auto run = [&] { return last ? LastAxis(ctx).DoTiling() : NonLastAxis(ctx).DoTiling(); };
        ASSERT_EQ(run(), ge::GRAPH_SUCCESS);
        SetUbSize(8192);
        ExpectTilingFailure(run, last ? "Cannot tile a full row of x: lastDim=718" :
                                        "Cannot tile a non-last-axis row of x: lastDim=718");
    }
}
} // namespace
