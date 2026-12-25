/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "op_host/op_const_def_nn.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/scatter_update_tiling_arch35.h"

using namespace std;
using namespace ge;

constexpr uint64_t kUbAlignBytes = 1024UL;
constexpr uint64_t kFloatDtypeBytes = 4UL;
constexpr uint64_t kWorkspaceBytes16Mb = 16UL * 1024UL * 1024UL;
constexpr uint64_t kMaskRowCount = 40000UL;
constexpr uint64_t kMaskCoreCount = 48UL;

class ScatterUpdateTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterUpdateTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterUpdateTilingTest TearDown" << std::endl; }
};

string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                   "Intrinsic_fix_pipe_l0c2out": false,
                                                   "Intrinsic_data_move_l12ub": true,
                                                   "Intrinsic_data_move_l0c2ub": true,
                                                   "Intrinsic_data_move_out2l1_nd2nz": false,
                                                   "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                   "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                   "CORE_NUM": 48}
                                })";

static void InitPlatform(fe::PlatFormInfos& platformInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics)
{
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics);
    platformInfo.Init();
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
}

struct ScatterUpdateFakerOptions {
    bool setPlatform = true;       // tiling上下文是否设置PlatformInfo
    bool setWorkspace = true;      // 是否设置Workspace
    bool setVarDesc = true;        // 是否设置var输入desc
    bool setIndicesDesc = true;    // 是否设置indices输入desc
    bool setUpdatesDesc = true;    // 是否设置updates输入desc
    bool indicesShapeNull = false; // indices输入shape为nullptr
};

static void RunScatterUpdateTilingCase(const ScatterUpdateFakerOptions& opt, ge::graphStatus expected)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};
    // 从indices开始置空shape：框架按展平数组读取，目标输入的GetInputShape将返回空
    gert::StorageShape* indicesShapePtr = opt.indicesShapeNull ? nullptr : &indicesShape;
    gert::StorageShape* updatesShapePtr = opt.indicesShapeNull ? nullptr : &updatesShape;

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType("ScatterUpdate")
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&varShape, indicesShapePtr, updatesShapePtr})
        .OutputShapes({&outputShape})
        .CompileInfo(&compileInfo);
    if (opt.setPlatform) {
        tilingFaker.PlatformInfo(reinterpret_cast<char*>(&platformInfo));
    }
    if (opt.setVarDesc) {
        tilingFaker.NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (opt.setIndicesDesc) {
        tilingFaker.NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (opt.setUpdatesDesc) {
        tilingFaker.NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    tilingFaker.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    tilingFaker.NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}});
    tilingFaker.TilingData(param.get());
    if (opt.setWorkspace) {
        tilingFaker.Workspace(wsSize);
    }
    auto holder = tilingFaker.Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    if (opt.setPlatform) {
        ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);
    }

    EXPECT_EQ(tilingFunc(tilingContext), expected);
}

static void RunScatterUpdateParseCase(bool setPlatform, bool setCompileOutput)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ScatterUpdateCompileInfo compileInfo;

    gert::TilingParseContextFaker parseFaker;
    parseFaker.KernelIONum(2, 1);
    if (setPlatform) {
        parseFaker.Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platformInfo)});
    }
    if (setCompileOutput) {
        parseFaker.Outputs({&compileInfo});
    }
    auto kernelHolder = parseFaker.Build();

    if (setPlatform) {
        ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    }

    EXPECT_NE(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_indices_shape_null_failed)
{
    ScatterUpdateFakerOptions opt;
    opt.indicesShapeNull = true;
    RunScatterUpdateTilingCase(opt, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_workspace_null_failed)
{
    ScatterUpdateFakerOptions opt;
    opt.setWorkspace = false;
    RunScatterUpdateTilingCase(opt, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_parse_compile_info_null_failed) { RunScatterUpdateParseCase(true, false); }

TEST_F(ScatterUpdateTilingTest, tiling_float_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_float_int64_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{100, 4096}, {100, 4096}};
    gert::StorageShape indicesShape = {{50}, {50}};
    gert::StorageShape updatesShape = {{50, 4096}, {50, 4096}};
    gert::StorageShape outputShape = {{100, 4096}, {100, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_float16_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{16, 64}, {16, 64}};
    gert::StorageShape indicesShape = {{10}, {10}};
    gert::StorageShape updatesShape = {{10, 64}, {10, 64}};
    gert::StorageShape outputShape = {{16, 64}, {16, 64}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_int32_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{10, 6}, {10, 6}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 6}, {3, 6}};
    gert::StorageShape outputShape = {{10, 6}, {10, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_bf16_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{16, 64}, {16, 64}};
    gert::StorageShape indicesShape = {{10}, {10}};
    gert::StorageShape updatesShape = {{10, 64}, {10, 64}};
    gert::StorageShape outputShape = {{16, 64}, {16, 64}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_int8_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_uint8_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_int64_int64_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{10, 6}, {10, 6}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 6}, {3, 6}};
    gert::StorageShape outputShape = {{10, 6}, {10, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_float_large_shape)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{65535, 4096}, {65535, 4096}};
    gert::StorageShape indicesShape = {{63806}, {63806}};
    gert::StorageShape updatesShape = {{63806, 4096}, {63806, 4096}};
    gert::StorageShape outputShape = {{65535, 4096}, {65535, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_empty_shape)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{0, 4}, {0, 4}};
    gert::StorageShape indicesShape = {{0}, {0}};
    gert::StorageShape updatesShape = {{0, 4}, {0, 4}};
    gert::StorageShape outputShape = {{0, 4}, {0, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_uint32_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_UINT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_UINT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_uint64_int64_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{10, 6}, {10, 6}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 6}, {3, 6}};
    gert::StorageShape outputShape = {{10, 6}, {10, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterUpdateTilingTest, tiling_indices_unsupported_dtype_float)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_var_unsupported_dtype_bool)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_unsupported_dtype_bool)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_var_dtype_mismatch)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 4}, {5, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_dim_mismatch)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 2, 4}, {5, 2, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_indices_shape_mismatch)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{6, 4}, {6, 4}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_var_shape_mismatch)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{8, 4}, {8, 4}};
    gert::StorageShape indicesShape = {{5}, {5}};
    gert::StorageShape updatesShape = {{5, 3}, {5, 3}};
    gert::StorageShape outputShape = {{8, 4}, {8, 4}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_view_offset_float_int32_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varViewShape = {{4, 4}, {8, 4}};
    gert::StorageShape indicesViewShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 4}, {2, 4}};
    gert::StorageShape outputShape = {{4, 4}, {4, 4}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    // 连续视图（空 stride + 非零 offset）：走 GetTensorInfo 收集 varOffset_ 的路径，使 offset
    // 整除判据真实参与位宽提升决策（带非空 stride 的视图在 GetShapeAttrsInfo 走非连续分支、不调用
    // GetTensorInfo，故不收集 offset）
    gert::Stride varStride;
    gert::TensorV2 varView(varViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr,
                           varStride, 2);
    gert::TensorV2 indicesView(indicesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr,
                               nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(ge::DT_FLOAT);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(ge::DT_FLOAT);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(0));
    EXPECT_EQ(tilingContext->GetInputOffset(0), 2);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定位宽提升结果：FP32 offset 2 元素=8B，与 lastAxis 16B、stride 16B 均被 8 整除 → 提升到
    // 8 字节，varShape_[1] = 4 / (8/4) = 2（offset 判据被删除/取反时此断言失败）。
    // 经 TilingData::GetData() 取字段区后按 ScatterUpdateTilingData 类型读取，避免与内部布局硬编码耦合
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 2); // varShape[1]：提升到 8 字节后
}

TEST_F(ScatterUpdateTilingTest, tiling_view_offset_unaligned_float16_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varViewShape = {{4, 8}, {8, 8}};
    gert::StorageShape indicesViewShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Stride varStride;
    // 连续视图（空 stride + 非零 offset）：同 case 1，确保 offset 判据真实参与决策
    gert::TensorV2 varView(varViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr,
                           nullptr, varStride, 1);
    gert::TensorV2 indicesView(indicesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr,
                               nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(ge::DT_FLOAT16);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(ge::DT_FLOAT16);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(0));
    EXPECT_EQ(tilingContext->GetInputOffset(0), 1);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定"放弃提升"结果：FP16 offset 1 元素=2B，2%4!=0 阻断 4 字节提升（FP16 无 2 字节档），
    // varShape_[1] 保持 8——offset 判据被删除/取反时将提升到 4 字节（varShape[1]=4）而失败
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 8); // varShape[1]：未提升
}

TEST_F(ScatterUpdateTilingTest, tiling_int8_lastaxis2_improve_2byte)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{4, 2}, {4, 2}};
    gert::StorageShape indicesShape = {{2}, {2}};
    gert::StorageShape updatesShape = {{2, 2}, {2, 2}};
    gert::StorageShape outputShape = {{4, 2}, {4, 2}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定位宽提升结果：int8 尾轴 2 元素=2B 被 2 整除 → 提升到 2 字节，varShape_[1] = 2 / 2 = 1
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 1); // varShape[1]：提升到 2 字节后
}

static void Init960Platform(map<string, string>& socVersionInfos)
{
    socVersionInfos = {{"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "9201"}};
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_float16_improve_16byte)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{2}, {2}};
    gert::StorageShape updatesShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定 16 字节提升结果：FP16 尾轴 8(16B)、stride 16B、offset 0 均被 16 整除 → 提升到
    // 16 字节，varShape_[1] = 8 / (16/2) = 1
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 1); // varShape[1]：提升到 16 字节后
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_view_stride_unaligned_float16_2d)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varViewShape = {{4, 8}, {8, 8}};
    gert::StorageShape indicesViewShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Stride varStride;
    varStride.AppendStride(3);
    varStride.AppendStride(1);
    gert::TensorV2 varView(varViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr,
                           nullptr, varStride, 0);
    gert::TensorV2 indicesView(indicesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr,
                               nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(ge::DT_FLOAT16);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(ge::DT_FLOAT16);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(0));
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定"放弃提升"结果：stride 3 元素=6B，6%16/6%8/6%4 均非 0，16/8/4 字节提升全被阻断，
    // varShape_[1] 保持 8——stride 判据被删除/取反时将提升到 16 字节（varShape[1]=1）而失败
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 8); // varShape[1]：未提升
}

// HIFLOAT4 连续视图 offset 折算回归（CheckShapeForHif4 将尾轴/stride/offset 折算到 int8 单位）：
// offset=2 个 hif4 元素 = 1 字节（奇数字节），2 字节提升必须被阻断；若 offset 未折算
// （旧缺陷：按 2 元素×1B=2B 判定整除），会误提升到 2 字节导致宽化搬运不对齐
TEST_F(ScatterUpdateTilingTest, tiling_960dt_hifloat4_view_offset_unaligned)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varViewShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesViewShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Stride varStride;
    gert::TensorV2 varView(varViewShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4, nullptr,
                           nullptr, varStride, 2);
    gert::TensorV2 indicesView(indicesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4,
                               nullptr, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(0));
    EXPECT_EQ(tilingContext->GetInputOffset(0), 2);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定"放弃提升"结果：offset 2 个 hif4 元素折算后 = 1 字节（奇数），2/4/8/16 字节提升全被
    // 阻断；尾轴已按 hif4 折半为 4。offset 未折算的旧实现会算出 2B 并误提升（varShape[1]=2）
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 4); // varShape[1]：hif4 折半后 4，未再提升
}

// HIFLOAT4 连续视图 offset 对齐场景：offset=4 个 hif4 元素 = 2 字节，被 2 整除 → 提升到 2 字节，
// 尾轴 4 → 2。锁定折算不会过度阻断（正常对齐场景仍可提升）
TEST_F(ScatterUpdateTilingTest, tiling_960dt_hifloat4_view_offset_aligned)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varViewShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesViewShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Stride varStride;
    gert::TensorV2 varView(varViewShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4, nullptr,
                           nullptr, varStride, 4);
    gert::TensorV2 indicesView(indicesViewShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4,
                               nullptr, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(0));
    EXPECT_EQ(tilingContext->GetInputOffset(0), 4);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定提升结果：offset 4 个 hif4 元素折算后 = 2 字节，被 2 整除 → 提升到 2 字节，
    // 尾轴 4 / 2 = 2
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 2); // varShape[1]：hif4 折半 4，提升到 2 字节后为 2
}

// updateOffset_ 折算回归：updates 为带非零 offset 的连续视图。offset 2 个 hif4 元素折算后
// = 1 字节（奇数），阻断全部 >=2 字节提升——覆盖 CheckShapeForHif4 中 updateOffset_ 的折算
// 路径（此前用例只覆盖了 varOffset_）。若 updateOffset_ 未折算（按 2 元素×1B=2B 误判可整除），
// 会误提升到 2 字节使 varShape[1] = 2，本断言失败
TEST_F(ScatterUpdateTilingTest, tiling_960dt_hifloat4_updates_view_offset_unaligned)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{2}, {2}};
    gert::StorageShape updatesViewShape = {{2, 8}, {2, 8}};
    gert::StorageShape outputShape = {{4, 8}, {4, 8}};
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Stride updatesStride;
    gert::TensorV2 updatesView(updatesViewShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4,
                               nullptr, nullptr, updatesStride, 2);
    gert::TensorV2 varView(varShape, storageFormat, gert::TensorPlacement::kOnHost, Ops::NN::DT_HIFLOAT4, nullptr,
                           nullptr);
    gert::TensorV2 indicesView(indicesShape, storageFormat, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr,
                               nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&varView, &indicesView, &updatesView};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    auto* computeNodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    computeNodeInfo->MutableInputTdInfo(0)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    computeNodeInfo->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetDataType(Ops::NN::DT_HIFLOAT4);
    computeNodeInfo->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    computeNodeInfo->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);

    EXPECT_TRUE(tilingContext->InputIsView(2));
    EXPECT_EQ(tilingContext->GetInputOffset(2), 2);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定"放弃提升"结果：updates offset 2 个 hif4 元素折算后 = 1 字节（奇数），2/4/8/16 字节
    // 提升全被阻断；尾轴已按 hif4 折半为 4。updateOffset_ 未折算的旧实现会算出 2B 并误提升
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->varShape[0], 4);
    EXPECT_EQ(tilingData->varShape[1], 4); // hif4 折半后 4，未再提升
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_large_shape_calc_tile_split_param)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    InitPlatform(platformInfo, socInfos, aicoreSpec, intrinsics);
    // 960 平台：使 isAscend960DT_ 为真，进入 CalcTileSplitParam 的 CeilDiv 分支
    map<string, string> socVersionInfos;
    Init960Platform(socVersionInfos);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    // 大尾轴(4096*4B)，isSimt_ 为 false 走 SIMD 分支，从而执行 CalcTileSplitParam；
    // 且 varShape_[0] 较大不满足 CalcMask 的第 1 个条件，避免误入 Mask 分支
    gert::StorageShape varShape = {{65535, 4096}, {65535, 4096}};
    gert::StorageShape indicesShape = {{63806}, {63806}};
    gert::StorageShape updatesShape = {{63806, 4096}, {63806, 4096}};
    gert::StorageShape outputShape = {{65535, 4096}, {65535, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ScatterUpdate")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    // 锁定 CalcTileSplitParam 的 960(CeilDiv) 分支结果：
    // usedCoreNum = rowTileNum*colTileNum，且 former(尾块) = total - base*(tileNum-1) 落在 [1, base]。
    // FloorDiv 分支的 former 可能为 0，若误走 else 分支此处会失败。
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->usedCoreNum, tilingData->rowTileNum * tilingData->colTileNum);
    EXPECT_GE(tilingData->rowFormerNum, 1);
    EXPECT_LE(tilingData->rowFormerNum, static_cast<int32_t>(tilingData->rowBase));
    EXPECT_GE(tilingData->colFormerNum, 1);
    EXPECT_LE(tilingData->colFormerNum, static_cast<int32_t>(tilingData->colBase));
}

static const char* compile_info_string_64core_248k = R"({"hardware_info": {"BT_SIZE": 0,
                                                       "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 64}
                                    })";

static void RunMaskRouteCase(bool pcieThrough, bool scalarUpdates, uint64_t expectedTilingKey, bool expectMaskTiling)
{
    std::string opType("ScatterUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    GetPlatFormInfos(compile_info_string_64core_248k, socInfos, aicoreSpec, intrinsics);
    platformInfo.Init();
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compile_info_string_64core_248k),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape varShape = {{128, 128}, {128, 128}};
    gert::StorageShape indicesShape = {{70000}, {70000}};
    gert::StorageShape updatesShape = scalarUpdates ? gert::StorageShape{{1}, {1}} :
                                                      gert::StorageShape{{70000, 128}, {70000, 128}};
    gert::StorageShape outputShape = {{128, 128}, {128, 128}};

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType("ScatterUpdate")
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&varShape, &indicesShape, &updatesShape})
        .OutputShapes({&outputShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
        .TilingData(param.get())
        .Workspace(wsSize);
    if (pcieThrough) {
        tilingFaker.SetPcieThroughFlag(true);
    }
    auto holder = tilingFaker.Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), expectedTilingKey);
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(
        reinterpret_cast<gert::TilingData*>(param.get())->GetData());
    EXPECT_EQ(tilingData->updateUbSize > 0, expectMaskTiling);
}

TEST_F(ScatterUpdateTilingTest, tiling_mask_condition_scalar_routes_to_simd_scalar_sort)
{
    RunMaskRouteCase(false, true, 10000000000333331011UL, false);
}

TEST_F(ScatterUpdateTilingTest, tiling_mask_condition_tensor_keeps_mask_path)
{
    RunMaskRouteCase(false, false, 10000000001333330010UL, true);
}

TEST_F(ScatterUpdateTilingTest, tiling_pcie_through_scalar_does_not_keep_mask_state)
{
    RunMaskRouteCase(true, true, 10000000000333331010UL, false);
}

TEST_F(ScatterUpdateTilingTest, tiling_pcie_through_tensor_does_not_keep_mask_state)
{
    RunMaskRouteCase(true, false, 10000000000333330010UL, false);
}

// ---------------------------------------------------------------------------
// 覆盖率补齐：可配置上下文，覆盖确定性、SIMT 排序/类型转换、Mask 宽列、
// ScatterDMA、非排序大列分核、AutoTiling 分支及 hifloat4 形状错误
// ---------------------------------------------------------------------------
namespace {
struct ScatterUpdateCustomResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    ScatterUpdateTilingData tilingData{};
    uint64_t tilingKey = 0;
    size_t workspaceSize = 0;
};

static ScatterUpdateCustomResult RunScatterUpdateCustomTiling(
    const std::vector<int64_t>& varDims, ge::DataType varDtype, const std::vector<int64_t>& idxDims,
    ge::DataType idxDtype, const std::vector<int64_t>& updDims, ge::DataType updDtype, bool deterministic = false,
    bool pcieThrough = false, uint32_t ubSize = 196608U, bool is960 = false, uint32_t coreNum = 48)
{
    ScatterUpdateCustomResult result;
    std::string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                   "Intrinsic_fix_pipe_l0c2out": false,
                                                   "Intrinsic_data_move_l12ub": true,
                                                   "Intrinsic_data_move_l0c2ub": true,
                                                   "Intrinsic_data_move_out2l1_nd2nz": false,
                                                   "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                   "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                   "CORE_NUM": 48}
                                })";
    auto replaceField = [&compileInfoString](const std::string& field, uint32_t value) {
        const std::string from = "\"" + field + "\": " + (field == "UB_SIZE" ? "196608" : "48");
        const std::string to = "\"" + field + "\": " + std::to_string(value);
        auto pos = compileInfoString.find(from);
        if (pos != std::string::npos) {
            compileInfoString.replace(pos, from.size(), to);
        }
    };
    if (ubSize != 196608U) {
        replaceField("UB_SIZE", ubSize);
    }
    if (coreNum != 48U) {
        replaceField("CORE_NUM", coreNum);
    }

    std::string opType("ScatterUpdate");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return result;
    }
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    if (!platformInfo.Init()) {
        return result;
    }
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> socVersionInfos;
    if (is960) {
        Init960Platform(socVersionInfos);
        platformInfo.SetPlatformRes("version", socVersionInfos);
    }

    optiling::ScatterUpdateCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({compileInfoString.data(), static_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
        !parseContext->GetPlatformInfo()->Init()) {
        return result;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (is960) {
        parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    }
    if (tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return result;
    }

    auto MakeShape = [](const std::vector<int64_t>& dims) {
        gert::StorageShape shape;
        for (auto d : dims) {
            shape.MutableOriginShape().AppendDim(d);
            shape.MutableStorageShape().AppendDim(d);
        }
        return shape;
    };
    gert::StorageShape varShape = MakeShape(varDims);
    gert::StorageShape indicesShape = MakeShape(idxDims);
    gert::StorageShape updatesShape = MakeShape(updDims);
    gert::StorageShape outputShape = varShape;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    if (param == nullptr || workspaceSizeHolder == nullptr) {
        return result;
    }
    auto* wsSize = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceSizeHolder.get()));
    if (wsSize == nullptr) {
        return result;
    }

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType(opType)
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&varShape, &indicesShape, &updatesShape})
        .OutputShapes({&outputShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo)
        .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, idxDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, updDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
        .TilingData(param.get())
        .Workspace(wsSize)
        .DeterministicInfo(deterministic ? 1 : 0);
    if (pcieThrough) {
        tilingFaker.SetPcieThroughFlag(true);
    }
    auto holder = tilingFaker.Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (is960) {
        tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    }
    result.status = tilingFunc(tilingContext);
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }
    auto* rawTilingData = static_cast<gert::TilingData*>(static_cast<void*>(param.get()));
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr || wsSize->GetData() == nullptr) {
        return result;
    }
    const auto* tilingData = static_cast<const ScatterUpdateTilingData*>(rawTilingData->GetData());
    result.tilingData = *tilingData;
    result.tilingKey = tilingContext->GetTilingKey();
    result.workspaceSize = static_cast<const size_t*>(wsSize->GetData())[0];
    return result;
}
} // namespace

TEST_F(ScatterUpdateTilingTest, tiling_indices_shape_size_zero_rejected)
{
    auto result = RunScatterUpdateCustomTiling({8, 4}, ge::DT_FLOAT, {0}, ge::DT_INT32, {0, 4}, ge::DT_FLOAT);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_updates_shape_size_zero_rejected)
{
    auto result = RunScatterUpdateCustomTiling({8, 4}, ge::DT_FLOAT, {5}, ge::DT_INT32, {0, 4}, ge::DT_FLOAT);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_ub_size_below_reservation_rejected)
{
    auto result = RunScatterUpdateCustomTiling({4, 128}, ge::DT_FLOAT16, {2}, ge::DT_INT32, {2, 128}, ge::DT_FLOAT16,
                                               false, false, 32768U);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_hifloat4_odd_row_rejected)
{
    auto result = RunScatterUpdateCustomTiling({4, 3}, Ops::NN::DT_HIFLOAT4, {2}, ge::DT_INT32, {2, 3},
                                               Ops::NN::DT_HIFLOAT4, false, false, 196608U, true);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_hifloat4_scalar_updates_rejected)
{
    auto result = RunScatterUpdateCustomTiling({4, 8}, Ops::NN::DT_HIFLOAT4, {2}, ge::DT_INT32, {1},
                                               Ops::NN::DT_HIFLOAT4, false, false, 196608U, true);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterUpdateTilingTest, tiling_deterministic_split_col_by_small_indices)
{
    auto result = RunScatterUpdateCustomTiling({4, 64}, ge::DT_FLOAT, {5}, ge::DT_INT32, {5, 64}, ge::DT_FLOAT, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.normBlockColNum, 0UL);
    EXPECT_GT(result.tilingData.indicesLoopSize, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_deterministic_split_col_by_large_cols)
{
    auto result = RunScatterUpdateCustomTiling({4, 4096}, ge::DT_FLOAT, {5}, ge::DT_INT32, {5, 4096}, ge::DT_FLOAT,
                                               true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.updateColMany, 1);
    EXPECT_GT(result.tilingData.updateColUbFactor, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_deterministic_split_col_huge_cols_uses_limited_indices)
{
    auto result = RunScatterUpdateCustomTiling({4, 2400000}, ge::DT_FLOAT, {5}, ge::DT_INT32, {5, 2400000},
                                               ge::DT_FLOAT, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.updateColUbFactor, 0UL);
    EXPECT_LE(result.tilingData.indicesUbFactor, kUbAlignBytes / kFloatDtypeBytes);
}

TEST_F(ScatterUpdateTilingTest, tiling_deterministic_row_simt_improves_dtype)
{
    auto result = RunScatterUpdateCustomTiling({4, 8}, ge::DT_FLOAT, {48}, ge::DT_INT32, {48, 8}, ge::DT_FLOAT, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.varShape[1], 4UL);
    EXPECT_GT(result.workspaceSize, kWorkspaceBytes16Mb);
}

TEST_F(ScatterUpdateTilingTest, tiling_deterministic_row_simd_indices_cast_mode_zero)
{
    auto result = RunScatterUpdateCustomTiling({40000, 8}, ge::DT_FLOAT, {48}, ge::DT_INT32, {48, 8}, ge::DT_FLOAT,
                                               true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 0UL);
    EXPECT_EQ(result.tilingData.maskNormBlockLen, kMaskRowCount / kMaskCoreCount);
}

TEST_F(ScatterUpdateTilingTest, tiling_pcie_through_deterministic_forces_split_col)
{
    auto result = RunScatterUpdateCustomTiling({4, 512}, ge::DT_FLOAT, {100}, ge::DT_INT32, {100, 512}, ge::DT_FLOAT,
                                               true, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(result.tilingData.isPcieThrough);
    EXPECT_GT(result.tilingData.normBlockColNum, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_branch)
{
    auto result = RunScatterUpdateCustomTiling({8, 4}, ge::DT_FLOAT, {100}, ge::DT_INT32, {100, 4}, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 4UL);
    EXPECT_GT(result.tilingData.indicesFactor, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_large_indices_halves_factor)
{
    auto result = RunScatterUpdateCustomTiling({8, 4}, ge::DT_FLOAT, {40000}, ge::DT_INT32, {40000, 4}, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.indicesFactor, 0UL);
    EXPECT_GT(result.tilingData.normBlockLoop, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_int32_no_cast_branch)
{
    auto result = RunScatterUpdateCustomTiling({40000, 4}, ge::DT_FLOAT, {50000}, ge::DT_INT32, {50000, 4},
                                               ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_int32_cast_int16_branch)
{
    auto result = RunScatterUpdateCustomTiling({1000, 4}, ge::DT_FLOAT, {2000}, ge::DT_INT32, {2000, 4}, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 1UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_int64_cast_int16_branch)
{
    auto result = RunScatterUpdateCustomTiling({1000, 4}, ge::DT_FLOAT, {2000}, ge::DT_INT64, {2000, 4}, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 3UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simt_sort_int64_cast_int32_branch)
{
    auto result = RunScatterUpdateCustomTiling({40000, 4}, ge::DT_FLOAT, {50000}, ge::DT_INT64, {50000, 4},
                                               ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 2UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_mask_simd_wide_columns_split_cols)
{
    auto result = RunScatterUpdateCustomTiling({128, 2048}, ge::DT_FLOAT16, {70000}, ge::DT_INT32, {70000, 2048},
                                               ge::DT_FLOAT16);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.updateUbSize, 0UL);
    EXPECT_EQ(result.tilingData.normNeedSplitRow, 1UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simd_sort_mode_zero_and_col_ub_params)
{
    auto result = RunScatterUpdateCustomTiling({40000, 128}, ge::DT_FLOAT, {50000}, ge::DT_INT32, {50000, 128},
                                               ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.indicesCastMode, 0UL);
    EXPECT_GT(result.tilingData.simdIndicesUbFactor[0], 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simd_sort_large_cols_needs_split_col)
{
    auto result = RunScatterUpdateCustomTiling({40000, 32768}, ge::DT_FLOAT, {50000}, ge::DT_INT32, {50000, 32768},
                                               ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(result.tilingData.coreNeedSplitRow[0]);
    EXPECT_GT(result.tilingData.simdUpdateUbSize[0], 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_simd_non_sort_large_cols_needs_split_col)
{
    auto result = RunScatterUpdateCustomTiling({100000, 32768}, ge::DT_FLOAT, {1000}, ge::DT_INT32, {1000, 32768},
                                               ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(result.tilingData.coreNeedSplitRow[0]);
    EXPECT_GT(result.tilingData.simdIndicesUbFactor[0], 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_scatter_dma_small_cols)
{
    auto result = RunScatterUpdateCustomTiling({4, 128}, ge::DT_FLOAT16, {2}, ge::DT_INT32, {2, 128}, ge::DT_FLOAT16,
                                               false, false, 196608U, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.updateColUbFactor, 0UL);
    EXPECT_GT(result.tilingData.indicesUbFactor, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_960dt_scatter_dma_large_var_casts_indices)
{
    auto result = RunScatterUpdateCustomTiling({40000, 32768}, ge::DT_FLOAT, {10}, ge::DT_INT32, {10, 32768},
                                               ge::DT_FLOAT, false, false, 196608U, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.indicesUbFactor, 0UL);
    EXPECT_GT(result.tilingData.updateColUbFactor, 0UL);
}

TEST_F(ScatterUpdateTilingTest, tiling_pcie_through_auto_tiling_cut_branches)
{
    auto result = RunScatterUpdateCustomTiling({100, 1050}, ge::DT_FLOAT, {45}, ge::DT_INT32, {45, 1050}, ge::DT_FLOAT,
                                               false, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingData.usedCoreNum, 0UL);
}
