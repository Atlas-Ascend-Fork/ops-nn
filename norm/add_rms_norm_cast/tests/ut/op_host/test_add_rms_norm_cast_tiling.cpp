/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cstddef>
#include <limits>
#include <gtest/gtest.h>
#include "log/log.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../op_host/add_rms_norm_cast_tiling.h"
#include "../../../op_host/add_rms_norm_cast_tiling_reduce_empty_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class AddRmsNormCastTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormCastTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddRmsNormCastTiling TearDown" << std::endl; }
};

namespace {
struct EmptyReductionTilingCase {
    int64_t rows;
    uint64_t cores;
    uint64_t ubBytes;
    uint64_t expectedCores;
    uint64_t expectedRowsPerCore;
    uint64_t expectedLastCore;
    uint64_t expectedRowsPerLoop;
};

struct SingleNWorkspaceTilingCase {
    int64_t rows;
    ge::DataType dtype;
    size_t expectedUserWorkspaceBytes;
};

// Wire-layout mirror of optiling::AddRmsNormCastRegbaseTilingData (TILING_DATA_FIELD_DEF order,
// natural alignment as enforced by the tiling data generator placeholders).
struct AddRmsNormCastRegbaseTilingDataMirror {
    uint64_t numN;
    uint64_t numM;
    uint64_t baseN;
    uint64_t baseM;
    uint64_t baseNReduceAlign;
    uint64_t baseNDtypeAlign;
    uint64_t powerLoop;
    uint64_t powerSplit;
    uint64_t mLastCore;
    uint64_t mPerCore;
    float avgFactor;
    float epsilon;
    uint32_t isNddma;
};
static_assert(sizeof(AddRmsNormCastRegbaseTilingDataMirror) == 96, "unexpected regbase tiling wire size");
static_assert(offsetof(AddRmsNormCastRegbaseTilingDataMirror, isNddma) == 88, "unexpected isNddma offset");

// Wire-layout mirror of optiling::AddRmsNormCastReduceEmptyTilingData (dedicated empty-kernel tiling data).
struct AddRmsNormCastReduceEmptyTilingDataMirror {
    uint64_t numM;
    uint64_t mPerCore;
    uint64_t mLastCore;
    uint64_t rowsPerLoop;
};
static_assert(sizeof(AddRmsNormCastReduceEmptyTilingDataMirror) == 32, "unexpected reduce-empty tiling wire size");
} // namespace

class AddRmsNormCastEmptyReductionTiling : public testing::TestWithParam<EmptyReductionTilingCase> {};

TEST_P(AddRmsNormCastEmptyReductionTiling, verifies_serialized_partition)
{
    const auto& testCase = GetParam();
    gert::StorageShape inputShape = {{testCase.rows, 0}, {testCase.rows, 0}};
    gert::StorageShape gammaShape = {{0}, {0}};
    gert::StorageShape rstdShape = {{testCase.rows, 1}, {testCase.rows, 1}};

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> versionInfo = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", versionInfo);

    optiling::AddRmsNormCastCompileInfo compileInfo{testCase.cores, testCase.ubBytes,
                                                    platform_ascendc::SocVersion::ASCEND950};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormCast")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &gammaShape})
                      .OutputShapes({&inputShape, &inputShape, &rstdShape, &inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormCastReduceEmptyTiling reduceEmptyTiling(context);
    optiling::AddRmsNormCastRegbaseTiling& regbaseTiling = reduceEmptyTiling;
    EXPECT_TRUE(regbaseTiling.CheckInputShapeValue());

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_EQ(opImpl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), 8200);
    ASSERT_NE(context->GetWorkspaceSizes(1), nullptr);
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0U);
    EXPECT_EQ(context->GetBlockDim(), testCase.expectedCores);
    auto* rawTilingData = context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    // key 8200 uses the dedicated reduce-empty tiling data, not the shared regbase layout
    optiling::AddRmsNormCastReduceEmptyTilingData layoutProbe;
    ASSERT_EQ(layoutProbe.GetDataSize(), sizeof(AddRmsNormCastReduceEmptyTilingDataMirror));
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(AddRmsNormCastReduceEmptyTilingDataMirror));
    AddRmsNormCastReduceEmptyTilingDataMirror decoded{};
    std::memcpy(&decoded, rawTilingData->GetData(), sizeof(decoded));
    EXPECT_EQ(decoded.numM, static_cast<uint64_t>(testCase.rows));
    EXPECT_EQ(decoded.mPerCore, testCase.expectedRowsPerCore);
    EXPECT_EQ(decoded.mLastCore, testCase.expectedLastCore);
    EXPECT_EQ(decoded.rowsPerLoop, testCase.expectedRowsPerLoop);
}

// Expected constants cover the 32-KiB split boundary, alignment tail and UB capacity.
INSTANTIATE_TEST_SUITE_P(Ascend950, AddRmsNormCastEmptyReductionTiling,
                         testing::Values(EmptyReductionTilingCase{1, 64, 245760, 1, 1, 1, 1},
                                         EmptyReductionTilingCase{16, 64, 245760, 1, 16, 16, 16},
                                         EmptyReductionTilingCase{19, 64, 245760, 1, 19, 19, 16},
                                         EmptyReductionTilingCase{8192, 64, 245760, 1, 8192, 8192, 8192},
                                         EmptyReductionTilingCase{8193, 64, 245760, 2, 4097, 4096, 4096},
                                         EmptyReductionTilingCase{20003, 64, 245760, 3, 6668, 6667, 6664},
                                         EmptyReductionTilingCase{130000, 2, 245760, 2, 65000, 65000, 61184}));

class AddRmsNormCastEmptyReductionInvalidRstd : public testing::TestWithParam<int64_t> {};

TEST_P(AddRmsNormCastEmptyReductionInvalidRstd, rejects_invalid_rstd)
{
    // Also validate M=0,N=0 before IsCapable lets the main template handle empty outputs.
    // rstd=(4,2) fails the base-class rstd contract check (norm dim must be 1, got 2 at dim 1);
    // the subclass numel check was removed as unreachable after the base check was added.
    const int64_t rows = GetParam();
    gert::StorageShape inputShape = {{rows, 0}, {rows, 0}};
    gert::StorageShape gammaShape = {{0}, {0}};
    gert::StorageShape rstdShape = {{4, 2}, {4, 2}};

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> versionInfo = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", versionInfo);

    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormCast")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &gammaShape})
                      .OutputShapes({&inputShape, &inputShape, &rstdShape, &inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormCastReduceEmptyTiling reduceEmptyTiling(context);
    optiling::AddRmsNormCastRegbaseTiling& regbaseTiling = reduceEmptyTiling;
    EXPECT_FALSE(regbaseTiling.CheckInputShapeValue());

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

INSTANTIATE_TEST_SUITE_P(Ascend950, AddRmsNormCastEmptyReductionInvalidRstd, testing::Values(int64_t{4}, int64_t{0}));

// 文档契约：rstd 的 rank 与 x1 相同，非归一化维等于 x1 对应维，归一化维（gamma 覆盖的后几维）全为 1。
// 缺失该校验时非法 rstd（如 x1=(2,3,4,8)、gamma=(8) 下传 (2,3,4,0)）会通过 tiling，
// kernel 按行写 numM 个 fp32 造成输出越界写。
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_rejects_invalid_rstd_shape)
{
    gert::StorageShape inputShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape gammaShape = {{8}, {8}};
    gert::StorageShape validRstdShape = {{2, 3, 4, 1}, {2, 3, 4, 1}};
    gert::StorageShape zeroNormRstdShape = {{2, 3, 4, 0}, {2, 3, 4, 0}};
    gert::StorageShape wrongNormRstdShape = {{2, 3, 4, 4}, {2, 3, 4, 4}};
    gert::StorageShape wrongRankRstdShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape higherRankRstdShape = {{2, 3, 4, 8, 1}, {2, 3, 4, 8, 1}};

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> versionInfo = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", versionInfo);
    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};

    gert::StorageShape* rstdShapes[] = {&validRstdShape, &zeroNormRstdShape, &wrongNormRstdShape, &wrongRankRstdShape,
                                        &higherRankRstdShape};
    const bool expectPass[] = {true, false, false, false, false};
    for (size_t c = 0; c < sizeof(rstdShapes) / sizeof(rstdShapes[0]); c++) {
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        ASSERT_NE(tilingData, nullptr);
        ASSERT_NE(workspaceHolder, nullptr);
        auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
        auto holder = gert::TilingContextFaker()
                          .SetOpType("AddRmsNormCast")
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&inputShape, &inputShape, &gammaShape})
                          .OutputShapes({&inputShape, &inputShape, rstdShapes[c], &inputShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                          .TilingData(tilingData.get())
                          .Workspace(workspace)
                          .Build();
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        optiling::AddRmsNormCastRegbaseTiling tiling(context);
        SCOPED_TRACE(::testing::Message() << "rstd case " << c);
        EXPECT_EQ(tiling.CheckInputShapeValue(), expectPass[c]);
    }
}

// 走完整 tiling 入口（opImpl->tiling）拒绝非法 rstd：锁定 GetShapeAttrsInfo 中
// CheckInputShapeValue 先于 SetInputParams 执行的调用顺序——基类的 rstd 契约校验
// （含 gamma rank 守卫）正是在该顺序下保护 SetInputParams 的 size_t 维数相减，
// 若校验被移到参数派生之后，本用例会先触发维度比较失败以外的异常路径。
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_tiling_entry_rejects_invalid_rstd)
{
    gert::StorageShape inputShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape gammaShape = {{8}, {8}};
    gert::StorageShape rstdShape = {{2, 3, 4, 4}, {2, 3, 4, 4}};

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> versionInfo = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", versionInfo);

    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormCast")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &gammaShape})
                      .OutputShapes({&inputShape, &inputShape, &rstdShape, &inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape input_shape_x2 = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gamma_shape = {{
                                          2560,
                                      },
                                      {
                                          2560,
                                      }};
    gert::StorageShape out_shape_y = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};
    gert::StorageShape out_shape_x = {{24, 1, 2560}, {24, 1, 2560}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({nullptr})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>());

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    tiling_func(tiling_context);
    // // workspaces nullptr return failed
    // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // // todo check tiling result
    // auto tiling_key = tiling_context->GetTilingKey();
    // ASSERT_EQ(tiling_key, 13);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_tiling_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{256, 1, 256}, {256, 1, 256}};
    gert::StorageShape input_shape_x2 = {{256, 1, 256}, {256, 1, 256}};
    gert::StorageShape gamma_shape = {{
                                          256,
                                      },
                                      {
                                          256,
                                      }};
    gert::StorageShape out_shape_y = {{256, 1, 256}, {256, 1, 256}};
    gert::StorageShape rstd_shape = {{256, 1, 1}, {256, 1, 1}};
    gert::StorageShape out_shape_x = {{256, 1, 256}, {256, 1, 256}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({nullptr})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>());

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    tiling_func(tiling_context);
    // // workspaces nullptr return failed
    // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // // todo check tiling result
    // auto tiling_key = tiling_context->GetTilingKey();
    // ASSERT_EQ(tiling_key, 13);
    // dlog_setlevel(0, 3, 0);
}
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_tiling_100)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape input_shape_x2 = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape gamma_shape = {{
                                          10000,
                                      },
                                      {
                                          10000,
                                      }};
    gert::StorageShape out_shape_y = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape rstd_shape = {{256, 1, 1}, {256, 1, 1}};
    gert::StorageShape out_shape_x = {{256, 1, 10000}, {256, 1, 10000}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    // Check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 100);
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_tiling_101)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{256, 1, 16000}, {256, 1, 16000}};
    gert::StorageShape input_shape_x2 = {{256, 1, 16000}, {256, 1, 16000}};
    gert::StorageShape gamma_shape = {{
                                          16000,
                                      },
                                      {
                                          16000,
                                      }};
    gert::StorageShape out_shape_y = {{256, 1, 16000}, {256, 1, 16000}};
    gert::StorageShape rstd_shape = {{256, 1, 1}, {256, 1, 1}};
    gert::StorageShape out_shape_x = {{256, 1, 16000}, {256, 1, 16000}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    // Check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 101);
    ASSERT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);
    // dlog_setlevel(0, 3, 0);
}
namespace {
struct SplitCapacityCase {
    ge::DataType dtype;
    uint64_t ubBytes;
};
} // namespace

class AddRmsNormCastSplitCapacity : public testing::TestWithParam<SplitCapacityCase> {};

TEST_P(AddRmsNormCastSplitCapacity, checks_three_level_capacity_at_tiling_entry)
{
    const auto& testCase = GetParam();
    std::string compileInfoJson = R"({"hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )" +
                                  std::to_string(testCase.ubBytes) + R"(,
        "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536,
        "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}})";
    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoJson.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", version);
    optiling::AddRmsNormCastCompileInfo compileInfo{64, testCase.ubBytes, platform_ascendc::SocVersion::ASCEND950};
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);

    uint64_t levelSize = 0;
    auto runTiling = [&](int64_t cols, AddRmsNormCastRegbaseTilingDataMirror& decoded) {
        gert::StorageShape inputShape = {{1, cols}, {1, cols}};
        gert::StorageShape gammaShape = {{cols}, {cols}};
        gert::StorageShape rstdShape = {{1, 1}, {1, 1}};
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(4096);
        if (tilingData == nullptr || workspace == nullptr) {
            ADD_FAILURE() << "tiling data or workspace allocation failed";
            return ge::GRAPH_FAILED;
        }
        auto holder = gert::TilingContextFaker()
                          .SetOpType("AddRmsNormCast")
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&inputShape, &inputShape, &gammaShape})
                          .OutputShapes({&inputShape, &inputShape, &rstdShape, &inputShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)}})
                          .TilingData(tilingData.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                          .Build();
        auto* context = holder.GetContext<gert::TilingContext>();
        levelSize = Ops::Base::GetVRegSize(context);
        auto status = opImpl->tiling(context);
        if (status == ge::GRAPH_SUCCESS) {
            EXPECT_EQ(context->GetTilingKey(), 101U);
            auto* raw = context->GetRawTilingData();
            EXPECT_GE(raw->GetDataSize(), sizeof(decoded));
            if (raw->GetDataSize() >= sizeof(decoded)) {
                std::memcpy(&decoded, raw->GetData(), sizeof(decoded));
            }
        }
        return status;
    };

    // Discover the actual split size instead of assuming that every UB/dtype selects 4096.
    AddRmsNormCastRegbaseTilingDataMirror probe{};
    ASSERT_EQ(runTiling(1 << 20, probe), ge::GRAPH_SUCCESS);
    ASSERT_GT(probe.powerSplit, 0U);
    ASSERT_GT(levelSize, 0U);
    const uint64_t levelCapacity = levelSize * levelSize * levelSize;
    const uint64_t fullTreeCols = probe.powerSplit * levelCapacity;
    const uint64_t firstRejectedCols = fullTreeCols * 2;
    for (uint64_t cols : {fullTreeCols - 1, fullTreeCols, fullTreeCols + 1, firstRejectedCols - 1}) {
        SCOPED_TRACE(::testing::Message() << "accepted cols=" << cols << ", UB=" << testCase.ubBytes);
        AddRmsNormCastRegbaseTilingDataMirror decoded{};
        ASSERT_EQ(runTiling(static_cast<int64_t>(cols), decoded), ge::GRAPH_SUCCESS);
        EXPECT_EQ(decoded.numN, cols);
        EXPECT_EQ(decoded.numM, 1U);
        EXPECT_EQ(decoded.powerSplit, probe.powerSplit);
        EXPECT_EQ(decoded.powerLoop, cols < fullTreeCols ? levelCapacity / 2 : levelCapacity);
    }
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    // Include uint64 UB-budget multiplication wraparound traps (e.g. 2^60, ~2^64/18, ~2^64/20).
    for (uint64_t cols : {firstRejectedCols, firstRejectedCols + 1, UINT64_C(922337203685477632),
                          UINT64_C(1024819115206086208), UINT64_C(1) << 60}) {
        SCOPED_TRACE(::testing::Message() << "rejected cols=" << cols << ", UB=" << testCase.ubBytes);
        AddRmsNormCastRegbaseTilingDataMirror decoded{};
        manager.GetRawErrorMessages();
        EXPECT_EQ(runTiling(static_cast<int64_t>(cols), decoded), ge::GRAPH_FAILED);
        const auto errors = manager.GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ0009");
        EXPECT_EQ(errors[0].args_map.at("param_name"), "gamma");
        EXPECT_NE(errors[0].args_map.at("reason").find(std::to_string(cols)), std::string::npos);
        EXPECT_NE(errors[0].args_map.at("reason").find(std::to_string(levelCapacity)), std::string::npos);
    }
}

INSTANTIATE_TEST_SUITE_P(IntegerBoundary, AddRmsNormCastSplitCapacity,
                         ::testing::Values(SplitCapacityCase{ge::DT_FLOAT16, 245760},
                                           SplitCapacityCase{ge::DT_BF16, 245760},
                                           SplitCapacityCase{ge::DT_FLOAT16, 131072}));

// overflow check
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_overflow_check)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{1, 2147483648, 2147483648}, {1, 2147483648, 2147483648}};
    gert::StorageShape input_shape_x2 = {{1, 2147483648, 2147483648}, {1, 2147483648, 2147483648}};
    gert::StorageShape gamma_shape = {{2147483648, 2147483648}, {2147483648, 2147483648}};
    gert::StorageShape out_shape_y = {{1, 2147483648, 2147483648}, {1, 2147483648, 2147483648}};
    gert::StorageShape rstd_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape out_shape_x = {{1, 2147483648, 2147483648}, {1, 2147483648, 2147483648}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// Positive support: row counts at the uint32 boundary (numM >= 2^32) must be accepted and
// serialized losslessly on the regbase path — the host chain carries numM/numN in uint64
// with INT64_MAX division guards, so 4294967296 rows must pass tiling successfully instead
// of wrapping into a wrong count. Anchor numM/numN/mPerCore/mLastCore on the wire layout.
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_accepts_uint32_boundary_rows)
{
    gert::StorageShape inputShapeX1 = {{65536, 65536, 1}, {65536, 65536, 1}};
    gert::StorageShape inputShapeX2 = {{65536, 65536, 1}, {65536, 65536, 1}};
    gert::StorageShape gammaShape = {{1}, {1}};
    gert::StorageShape outShapeY = {{65536, 65536, 1}, {65536, 65536, 1}};
    gert::StorageShape rstdShape = {{65536, 65536, 1}, {65536, 65536, 1}};
    gert::StorageShape outShapeX = {{65536, 65536, 1}, {65536, 65536, 1}};

    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compileInfoString = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};

    const std::string opType("AddRmsNormCast");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    ASSERT_TRUE(parsePlatform->Init());
    parsePlatform->SetPlatformRes("SoCInfo", socInfos);
    parsePlatform->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatform->SetCoreNumByCoreType("AICore");
    parsePlatform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parsePlatform->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShapeX1, &inputShapeX2, &gammaShape})
                      .OutputShapes({&outShapeY, &outShapeY, &rstdShape, &outShapeX})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-06)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto* rawTilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(AddRmsNormCastRegbaseTilingDataMirror));
    AddRmsNormCastRegbaseTilingDataMirror decoded{};
    std::memcpy(&decoded, rawTilingData->GetData(), sizeof(decoded));
    EXPECT_EQ(decoded.numN, 1U);
    EXPECT_EQ(decoded.numM, 4294967296ULL);   // 2^32 rows survive the uint64 chain
    EXPECT_EQ(decoded.mPerCore, 67108864ULL); // CeilDiv(2^32, 64)
    EXPECT_EQ(decoded.mLastCore, 67108864ULL);
    EXPECT_GE(decoded.baseM, 1U);
}

// Positive support: a single leading dim beyond INT32_MAX must flow through the regbase
// tiling without being narrowed (numM is carried in uint64 end to end).
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_accepts_dim_over_int32_max)
{
    constexpr int64_t hugeDim = 2147483712LL; // 2^31 + 64: a multiple of 64, 65 above INT32_MAX
    gert::StorageShape inputShapeX1 = {{hugeDim, 2}, {hugeDim, 2}};
    gert::StorageShape inputShapeX2 = {{hugeDim, 2}, {hugeDim, 2}};
    gert::StorageShape gammaShape = {{2}, {2}};
    gert::StorageShape outShapeY = {{hugeDim, 2}, {hugeDim, 2}};
    gert::StorageShape rstdShape = {{hugeDim, 1}, {hugeDim, 1}};
    gert::StorageShape outShapeX = {{hugeDim, 2}, {hugeDim, 2}};

    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compileInfoString = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};

    const std::string opType("AddRmsNormCast");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    ASSERT_TRUE(parsePlatform->Init());
    parsePlatform->SetPlatformRes("SoCInfo", socInfos);
    parsePlatform->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatform->SetCoreNumByCoreType("AICore");
    parsePlatform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parsePlatform->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShapeX1, &inputShapeX2, &gammaShape})
                      .OutputShapes({&outShapeY, &outShapeY, &rstdShape, &outShapeX})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-06)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto* rawTilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(AddRmsNormCastRegbaseTilingDataMirror));
    AddRmsNormCastRegbaseTilingDataMirror decoded{};
    std::memcpy(&decoded, rawTilingData->GetData(), sizeof(decoded));
    EXPECT_EQ(decoded.numN, 2U);
    EXPECT_EQ(decoded.numM, 2147483712ULL);   // 2^31 + 64 rows pass through int64
    EXPECT_EQ(decoded.mPerCore, 33554433ULL); // CeilDiv(2147483712, 64)
    EXPECT_EQ(decoded.mLastCore, 33554433ULL);
    EXPECT_GE(decoded.baseM, 1U);
}

// Non-finite and negative epsilon must be rejected by regbase tiling: epsilon < 0 cannot
// catch NaN (comparison always false) or +Inf (+Inf >= 0 is true); the non-regbase path is
// a shared path pending owner review (see the tiling source).
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_epsilon_invalid_check)
{
    gert::StorageShape input_shape_x1 = {{2, 64}, {2, 64}};
    gert::StorageShape input_shape_x2 = {{2, 64}, {2, 64}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape out_shape_y = {{2, 64}, {2, 64}};
    gert::StorageShape rstd_shape = {{2, 1}, {2, 1}};
    gert::StorageShape out_shape_x = {{2, 64}, {2, 64}};

    fe::PlatFormInfos platform_info;
    ASSERT_TRUE(platform_info.Init());
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platform_info.SetPlatformRes("version", soc_version_infos);
    optiling::AddRmsNormCastCompileInfo compile_info{64, 245760, platform_ascendc::SocVersion::ASCEND950};

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    const float invalidEpsilons[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                     -std::numeric_limits<float>::infinity(), -1.0f};
    for (float epsilon : invalidEpsilons) {
        auto holder = gert::TilingContextFaker()
                          .SetOpType(op_type)
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                          .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                          .CompileInfo(&compile_info)
                          .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)}})
                          .TilingData(param.get())
                          .Workspace(ws_size)
                          .Build();

        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context, nullptr);
        SCOPED_TRACE(::testing::Message() << "epsilon is invalid, case " << epsilon);
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    }
}

// Positive controls for the regbase epsilon check: valid values (lower bound 0 and the
// common default 1e-6) must pass the full tiling, anchoring the failure of the negative
// cases above to the new epsilon check rather than to an unrelated earlier branch.
// Uses the same full platform fixture as add_rms_norm_cast_regbase_tiling_100.
TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_epsilon_valid_pass)
{
    gert::StorageShape input_shape_x1 = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape input_shape_x2 = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape gamma_shape = {{10000}, {10000}};
    gert::StorageShape out_shape_y = {{256, 1, 10000}, {256, 1, 10000}};
    gert::StorageShape rstd_shape = {{256, 1, 1}, {256, 1, 1}};
    gert::StorageShape out_shape_x = {{256, 1, 10000}, {256, 1, 10000}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::AddRmsNormCastCompileInfo compile_info{64, 245760, platform_ascendc::SocVersion::ASCEND950};

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    const float validEpsilons[] = {0.0f, 1e-6f};
    for (float epsilon : validEpsilons) {
        auto holder = gert::TilingContextFaker()
                          .SetOpType(op_type)
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                          .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                          .CompileInfo(&compile_info)
                          .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)}})
                          .TilingData(param.get())
                          .Workspace(ws_size)
                          .Build();

        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context, nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

        SCOPED_TRACE(::testing::Message() << "epsilon is valid, case " << epsilon);
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    }
}
// setschedulemode=1
class AddRmsNormCastSingleNWorkspaceTiling : public AddRmsNormCastTiling,
                                             public testing::WithParamInterface<SingleNWorkspaceTilingCase> {};

TEST_P(AddRmsNormCastSingleNWorkspaceTiling, allocates_workspace_for_all_single_n_core_counts)
{
    const auto& testCase = GetParam();
    const int64_t rows = testCase.rows;
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{rows, 1, 7168}, {rows, 1, 7168}};
    gert::StorageShape input_shape_x2 = {{rows, 1, 7168}, {rows, 1, 7168}};
    gert::StorageShape gamma_shape = {{
                                          7168,
                                      },
                                      {
                                          7168,
                                      }};
    gert::StorageShape out_shape_y = {{rows, 1, 7168}, {rows, 1, 7168}};
    gert::StorageShape rstd_shape = {{rows, 1, 1}, {rows, 1, 1}};
    gert::StorageShape out_shape_x = {{rows, 1, 7168}, {rows, 1, 7168}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    // Check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 102);
    ASSERT_EQ(tiling_context->GetBlockDim(), static_cast<uint64_t>(rows));
    auto platform = platform_ascendc::PlatformAscendC(tiling_context->GetPlatformInfo());
    const size_t systemWorkspace = platform.GetLibApiWorkSpaceSize();
    ASSERT_GT(systemWorkspace, 0U);
    // All SingleN configurations retain per-core slots and the generated entry's system prefix.
    const size_t expectedWorkspace = systemWorkspace + testCase.expectedUserWorkspaceBytes;
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], expectedWorkspace);
    // dlog_setlevel(0, 3, 0);
}

INSTANTIATE_TEST_SUITE_P(CoreCountBoundaries, AddRmsNormCastSingleNWorkspaceTiling,
                         testing::Values(SingleNWorkspaceTilingCase{1, ge::DT_FLOAT16, 128},
                                         SingleNWorkspaceTilingCase{7, ge::DT_FLOAT16, 896},
                                         SingleNWorkspaceTilingCase{8, ge::DT_FLOAT16, 1024},
                                         SingleNWorkspaceTilingCase{16, ge::DT_FLOAT16, 2048},
                                         SingleNWorkspaceTilingCase{1, ge::DT_BF16, 128},
                                         SingleNWorkspaceTilingCase{7, ge::DT_BF16, 896},
                                         SingleNWorkspaceTilingCase{8, ge::DT_BF16, 1024},
                                         SingleNWorkspaceTilingCase{16, ge::DT_BF16, 2048}));

TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_tiling_103)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape_x1 = {{128, 1, 7168}, {128, 1, 7168}};
    gert::StorageShape input_shape_x2 = {{128, 1, 7168}, {128, 1, 7168}};
    gert::StorageShape gamma_shape = {{
                                          7168,
                                      },
                                      {
                                          7168,
                                      }};
    gert::StorageShape out_shape_y = {{128, 1, 7168}, {128, 1, 7168}};
    gert::StorageShape rstd_shape = {{128, 1, 1}, {128, 1, 1}};
    gert::StorageShape out_shape_x = {{128, 1, 7168}, {128, 1, 7168}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    // Check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 103);
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(AddRmsNormCastTiling, add_rms_norm_cast_regbase_tiling_norm_dim_zero)
{
    // x1/x2 (16, 0), gamma (0,), rstd (16, 1) on regbase: norm dim is 0, rstd keeps one NaN per row
    gert::StorageShape input_shape_x1 = {{16, 0}, {16, 0}};
    gert::StorageShape input_shape_x2 = {{16, 0}, {16, 0}};
    gert::StorageShape gamma_shape = {{0}, {0}};
    gert::StorageShape out_shape_y = {{16, 0}, {16, 0}};
    gert::StorageShape rstd_shape = {{16, 1}, {16, 1}};
    gert::StorageShape out_shape_x = {{16, 0}, {16, 0}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct AddRmsNormCastCompileInfo {
        uint64_t totalCoreNum = 0;
        uint64_t totalUbSize = 0;
        platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    AddRmsNormCastCompileInfo compile_info;

    std::string op_type("AddRmsNormCast");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
                      .OutputShapes({&out_shape_y, &out_shape_y, &rstd_shape, &out_shape_x})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // need to run: rstd (one NaN per row) must be written, reduce empty kernel
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 8200);
}

struct AddRmsNormCastSplitTilingCase {
    ge::DataType dtype;
    int64_t columns;
    uint64_t expectedSplit;
    uint64_t expectedLoop;
};

class AddRmsNormCastSplitTiling : public testing::TestWithParam<AddRmsNormCastSplitTilingCase> {};

TEST_P(AddRmsNormCastSplitTiling, verifies_split_row_bounds)
{
    const auto& testCase = GetParam();
    gert::StorageShape inputShape = {{3, testCase.columns}, {3, testCase.columns}};
    gert::StorageShape gammaShape = {{testCase.columns}, {testCase.columns}};
    gert::StorageShape rstdShape = {{3, 1}, {3, 1}};
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> versionInfo = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", versionInfo);
    optiling::AddRmsNormCastCompileInfo compileInfo{64, 245760, platform_ascendc::SocVersion::ASCEND950};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormCast")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &inputShape, &gammaShape})
                      .OutputShapes({&inputShape, &inputShape, &rstdShape, &inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_EQ(opImpl->tiling(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetTilingKey(), 101);
    auto* rawTilingData = context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    optiling::AddRmsNormCastRegbaseTilingData layoutProbe;
    ASSERT_EQ(layoutProbe.GetDataSize(), sizeof(AddRmsNormCastRegbaseTilingDataMirror));
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(AddRmsNormCastRegbaseTilingDataMirror));
    AddRmsNormCastRegbaseTilingDataMirror decoded{};
    std::memcpy(&decoded, rawTilingData->GetData(), sizeof(decoded));
    EXPECT_EQ(decoded.numN, static_cast<uint64_t>(testCase.columns));
    EXPECT_EQ(decoded.powerSplit, testCase.expectedSplit);
    EXPECT_EQ(decoded.powerLoop, testCase.expectedLoop);
    ASSERT_GE(decoded.powerSplit, 256U);
    EXPECT_EQ(decoded.powerSplit % 256, 0U);
    EXPECT_EQ(decoded.powerSplit & (decoded.powerSplit - 1), 0U);
    ASSERT_LE(decoded.powerSplit, decoded.numN);
    ASSERT_GE(decoded.powerLoop, 1U);
    ASSERT_LE(decoded.powerLoop, decoded.numN / decoded.powerSplit);
    const uint64_t powerMain = decoded.powerSplit * decoded.powerLoop;
    ASSERT_LE(powerMain, decoded.numN);
    const uint64_t powerTail = decoded.numN - powerMain;
    const uint64_t tailBranches = powerTail / decoded.powerSplit + (powerTail % decoded.powerSplit != 0 ? 1 : 0);
    // The split kernel subtracts these branches from powerLoop to get masterLoop.
    EXPECT_LE(tailBranches, decoded.powerLoop);
}

INSTANTIATE_TEST_SUITE_P(Ascend950, AddRmsNormCastSplitTiling,
                         testing::Values(AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 16000, 8192, 1},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 16000, 8192, 1},
                                         AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 16383, 8192, 1},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 16383, 8192, 1},
                                         AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 16384, 8192, 2},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 16384, 8192, 2},
                                         AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 16385, 8192, 2},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 16385, 8192, 2},
                                         AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 32768, 8192, 4},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 32768, 8192, 4},
                                         AddRmsNormCastSplitTilingCase{ge::DT_FLOAT16, 229376, 8192, 16},
                                         AddRmsNormCastSplitTilingCase{ge::DT_BF16, 229376, 8192, 16}));
