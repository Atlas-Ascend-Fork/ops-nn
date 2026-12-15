/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_instance_norm_log_text_tiling.cpp
 * \brief InstanceNorm 算子 tiling 日志文案 UT：驱动日志语句所在的 host 代码路径，并校验 tiling 的返回状态。
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../op_host/instance_norm_tiling.h"

using namespace ge;

namespace {
constexpr const char* OP_TYPE = "InstanceNorm";

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Hardware description of an Ascend950 target (64 cores) whose UB size is `ubSize` bytes.
std::string MakeCompileInfoString(const char* ubSize)
{
    return std::string(R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", )"
                       R"("Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, )"
                       R"("Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, )"
                       R"("UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, )"
           R"("CORE_NUM": 64, "socVersion": "Ascend950"}})";
}

// Parsed platform resources of one target; `platform` backs both the parse context and the tiling context.
struct PlatformFixture {
    explicit PlatformFixture(const char* ubSize) : compileInfoString(MakeCompileInfoString(ubSize))
    {
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
        (void)platform.Init();
    }

    // Copies the parsed resources into the `fe::PlatFormInfos` instance referenced by a context.
    void Attach(fe::PlatFormInfos& info)
    {
        info.SetPlatformRes("SoCInfo", socInfos);
        info.SetPlatformRes("AICoreSpec", aicoreSpec);
        info.SetCoreNumByCoreType("AICore");
        info.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }

    std::string compileInfoString;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    fe::PlatFormInfos platform;
};

// Runs the registered tiling_parse of InstanceNorm; `compileInfo` receives the parsed values.
ge::graphStatus RunTilingParse(PlatformFixture& fixture, optiling::InstanceNormCompileInfo& compileInfo)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(fixture.compileInfoString.c_str()),
                               reinterpret_cast<void*>(&fixture.platform)})
                      .Outputs({static_cast<void*>(&compileInfo)})
                      .Build();
    auto* context = holder.GetContext<gert::TilingParseContext>();
    (void)context->GetPlatformInfo()->Init();
    fixture.Attach(*context->GetPlatformInfo());
    return impl->tiling_parse(holder.GetContext<gert::KernelContext>());
}

// Builds a tiling context of a 3-input/3-output InstanceNorm node whose x uses `dataFormat`.
// `tilingData` is the buffer returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeTilingContext(PlatformFixture& fixture, optiling::InstanceNormCompileInfo* compileInfo,
                                               gert::StorageShape& xShape, gert::StorageShape& gammaShape,
                                               gert::StorageShape& betaShape, gert::StorageShape& yShape,
                                               gert::StorageShape& meanShape, gert::StorageShape& varianceShape,
                                               ge::DataType dtype, ge::Format dataFormat, const char* dataFormatStr,
                                               void* tilingData)
{
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &betaShape})
                      .OutputShapes({&yShape, &meanShape, &varianceShape})
                      .CompileInfo(compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&fixture.platform))
                      .NodeInputTd(0, dtype, dataFormat, dataFormat)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, dataFormat, dataFormat)
                      .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormatStr)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-06)}})
                      .TilingData(tilingData)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    fixture.Attach(*holder.GetContext<gert::TilingContext>()->GetPlatformInfo());
    return holder;
}
} // namespace

// covers instance_norm_tiling_ara_welford_arch35.cpp:61
// ARA Welford 模板：平台 UB 仅 2048 字节时，扣掉固定缓冲后 ubSizeCanUse 为 -512，
// BinaryAddTiling 记录该值并返回 GRAPH_PARAM_INVALID
// （tileA0Len 只由向量寄存器长度决定，与输入 shape 无关，只能通过缩小平台 UB 触发）
TEST(InstanceNormLogTextTiling, ara_welford_is_not_capable_when_ub_cannot_hold_fixed_buffers)
{
    PlatformFixture fixture("2048");
    optiling::InstanceNormCompileInfo compileInfo{};
    ASSERT_EQ(RunTilingParse(fixture, compileInfo), ge::GRAPH_SUCCESS);

    auto xShape = MakeShape({194, 2, 91, 84, 40});
    auto gammaShape = MakeShape({40});
    auto betaShape = MakeShape({40});
    auto yShape = MakeShape({194, 2, 91, 84, 40});
    auto meanShape = MakeShape({194, 1, 1, 1, 40});
    auto varianceShape = MakeShape({194, 1, 1, 1, 40});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(fixture, &compileInfo, xShape, gammaShape, betaShape, yShape, meanShape,
                                    varianceShape, ge::DT_FLOAT, ge::FORMAT_NDHWC, "NDHWC", tilingData.get());
    optiling::InstanceNormARAWelfordTiling tiling(holder.GetContext<gert::TilingContext>());

    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_PARAM_INVALID);
}

TEST(InstanceNormLogTextTiling, unsupported_soc_reports_supported_products)
{
    PlatformFixture fixture("196608");
    optiling::InstanceNormCompileInfo compileInfo{};
    auto x = MakeShape({1, 1, 8, 64});
    auto gamma = MakeShape({64});
    auto beta = MakeShape({64});
    auto y = MakeShape({1, 1, 8, 64});
    auto mean = MakeShape({1, 1, 1, 64});
    auto variance = MakeShape({1, 1, 1, 64});
    auto data = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(fixture, &compileInfo, x, gamma, beta, y, mean, variance, ge::DT_FLOAT,
                                    ge::FORMAT_NHWC, "NHWC", data.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    std::map<std::string, std::string> version = {{"NpuArch", "2201"}};
    context->GetPlatformInfo()->SetPlatformRes("version", version);

    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);

    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ3002");
    EXPECT_NE(errors[0].error_message.find("Use an Ascend 950PR or 950DT product"), std::string::npos);
    EXPECT_FALSE(errors[0].possible_cause.empty());
    EXPECT_NE(errors[0].possible_cause, "N/A");
    EXPECT_FALSE(errors[0].solution.empty());
    EXPECT_NE(errors[0].solution, "N/A");
}
