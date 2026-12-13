/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include <tuple>
#include <cstring>
#include <limits>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "../../../op_host/swi_glu_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SwiGluTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwiGluTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwiGluTiling TearDown" << std::endl; }
};

TEST_F(SwiGluTiling, swi_glu_tiling_002)
{
    // dlog_setlevel(OP,0,0);
    gert::StorageShape input_shape = {{8192, 1, 7808}, {8192, 1, 7808}};
    gert::StorageShape out_shape = {{8192, 1, 3904}, {8192, 1, 3904}};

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
    std::cout << "GetPlatFormInfos" << soc_infos.size() << " " << aicore_spec.size() << " " << intrinsics.size()
              << std::endl;

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct SwiGluCompileInfo {};
    SwiGluCompileInfo compile_info;

    std::string op_type("SwiGlu");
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwiGlu")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(OP,3,0);
}

TEST_F(SwiGluTiling, swi_glu_tiling_out_shape_mismatch_004)
{
    // dlog_setlevel(OP,0,0);
    gert::StorageShape input_shape = {{8192, 1, 7808}, {8192, 1, 7808}};
    gert::StorageShape out_shape = {{8192, 1, 3903}, {8192, 1, 3903}};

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
    std::cout << "GetPlatFormInfos" << soc_infos.size() << " " << aicore_spec.size() << " " << intrinsics.size()
              << std::endl;

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct SwiGluCompileInfo {};
    SwiGluCompileInfo compile_info;

    std::string op_type("SwiGlu");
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwiGlu")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // out 元素数不等于 x 元素数的一半，tiling 应校验失败
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// 310p does not support BF16
TEST_F(SwiGluTiling, swi_glu_tiling_003)
{
    // dlog_setlevel(OP,0,0);
    gert::StorageShape input_shape = {{8192, 1, 7808}, {8192, 1, 7808}};
    gert::StorageShape out_shape = {{8192, 1, 3904}, {8192, 1, 3904}};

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
    map<string, string> socversions = {{"Short_SoC_version", "Ascend310P"}, {"NpuArch", "2202"}}; // SocV
    map<string, string> npuarchs = {{"NpuArch", "2002"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct SwiGluCompileInfo {};
    SwiGluCompileInfo compile_info;

    std::string op_type("SwiGlu");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", socversions); // label:"version" res:socversions
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwiGlu")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&input_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions); // label:"version" res:socversions
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(OP,3,0);
}

TEST_F(SwiGluTiling, swi_glu_tiling_100)
{
    std::string op_type("SwiGlu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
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
    // compile info
    struct SwiGluCompileInfo {};
    SwiGluCompileInfo compile_info;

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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = {{0}, {0}};
    gert::StorageShape y_shape = {{0}, {0}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dims", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 100);
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
}

// UB sizes are test inputs, not hard-coded platform specifications.
class SwiGluRegbaseTiling : public testing::TestWithParam<std::tuple<std::string, uint64_t, ge::DataType, bool>> {};

TEST_P(SwiGluRegbaseTiling, platform_capacity_and_empty_input)
{
    const auto [arch, ubSize, dtype, empty] = GetParam();
    SCOPED_TRACE(::testing::Message() << "arch=" << arch << " ub=" << ubSize << " dtype=" << dtype
                                      << " empty=" << empty);
    std::string op_type("SwiGlu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    std::map<std::string, std::string> soc_version_infos = {
        {"Short_SoC_version", arch == "9201" ? "Ascend960DT" : "Ascend950"}, {"NpuArch", arch}};
    map<string, string> npuarchs = {{"NpuArch", arch}};
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64}
                            })";
    compile_info_string.replace(compile_info_string.find("245760"), 6, std::to_string(ubSize));
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct SwiGluCompileInfo {};
    SwiGluCompileInfo compile_info;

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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x_shape = empty ? gert::StorageShape{{0}, {0}} :
                                         gert::StorageShape{{1024, 16384}, {1024, 16384}};
    gert::StorageShape y_shape = empty ? gert::StorageShape{{0}, {0}} : gert::StorageShape{{1024, 8192}, {1024, 8192}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, empty ? 100U : static_cast<uint64_t>(dtype));
    EXPECT_EQ(tiling_context->GetWorkspaceSizes(1)[0], 0U);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    if (!empty) {
        // Decode the serialized kernel ABI, not TilingDataBase's host-side cached fields.
        struct KernelTilingPrefix {
            uint32_t is32BAligned;
            uint32_t isDoubleBuffer;
            uint64_t rowLen;
            uint64_t colLen;
            uint32_t baseRowLen;
            uint32_t baseColLen;
        } result{};
        static_assert(sizeof(KernelTilingPrefix) == 32);
        ASSERT_GE(tilingData->GetDataSize(), sizeof(result));
        std::memcpy(&result, tilingData->GetData(), sizeof(result));
        EXPECT_EQ(result.rowLen, 1024U);
        EXPECT_EQ(result.colLen, 8192U);
        EXPECT_EQ(result.is32BAligned, 1U);
        EXPECT_EQ(result.isDoubleBuffer, 1U);
        EXPECT_EQ(tiling_context->GetBlockDim(), 64U);
        // Fixed shapes exercise the real search, not just the UB-size query.
        const bool fp32 = dtype == ge::DT_FLOAT;
        const uint32_t expectedRows = ubSize == 262144 ? (fp32 ? 9 : 25) : (fp32 ? 27 : 19);
        const uint32_t expectedCols = ubSize == 262144 ? (fp32 ? 1024 : 512) : (fp32 ? 512 : 1024);
        EXPECT_EQ(result.baseRowLen, expectedRows);
        EXPECT_EQ(result.baseColLen, expectedCols);
        const uint64_t bytesPerElement = fp32 ? 28 : 20;
        EXPECT_LE(result.baseRowLen * result.baseColLen * bytesPerElement, ubSize);
    }
}

INSTANTIATE_TEST_SUITE_P(Arch35, SwiGluRegbaseTiling,
                         testing::Combine(testing::Values(std::string("3510"), std::string("9201")),
                                          testing::Values(uint64_t{262144}, uint64_t{393216}),
                                          testing::Values(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16), testing::Bool()));

TEST_F(SwiGluTiling, rejects_missing_platform_for_empty_and_nonempty_inputs)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGlu");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> version{{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> coreSpec{{"ub_size", "262144"}};
    platform.SetPlatformRes("version", version);
    platform.SetPlatformRes("AICoreSpec", coreSpec);
    std::map<std::string, std::string> soc{
        {"ai_core_cnt", "8"}, {"vector_core_cnt", "8"}, {"core_type_list", "AICore"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetCoreNumByCoreType("AICore");
    auto run = [&](bool empty, fe::PlatFormInfos* info, ge::graphStatus expected) {
        gert::StorageShape x = empty ? gert::StorageShape{{0}, {0}} : gert::StorageShape{{8}, {8}};
        gert::StorageShape y = empty ? gert::StorageShape{{0}, {0}} : gert::StorageShape{{4}, {4}};
        auto data = gert::TilingData::CreateCap(4096);
        auto ws = gert::ContinuousVector::Create<size_t>(1);
        struct SwiGluCompileInfo {
        } compileInfo;
        auto holder = gert::TilingContextFaker()
                          .SetOpType("SwiGlu")
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1})
                          .InputShapes({&x})
                          .OutputShapes({&y})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(&platform)
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                          .TilingData(data.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get()))
                          .Build();
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        if (info == nullptr) {
            // The SDK builder requires a platform to build the context. Clear its slot for this case.
            const auto* node = context->GetComputeNodeInfo();
            auto* slot = context->MutableInput(node->GetInputsNum() + node->GetOutputsNum() + 1);
            ASSERT_NE(slot, nullptr);
            slot->Set(nullptr, nullptr);
        }
        ASSERT_EQ(context->GetPlatformInfo(), info);
        EXPECT_EQ(impl->tiling(context), expected);
    };
    for (bool empty : {false, true}) {
        run(empty, &platform, ge::GRAPH_SUCCESS);
        run(empty, nullptr, ge::GRAPH_FAILED);
    }
}

namespace {
ge::graphStatus RunSwiGluGradTiling(gert::StorageShape& yGradShape, gert::StorageShape& xShape,
                                    gert::StorageShape& outShape, int64_t dim = -1)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluGrad");
    if (impl == nullptr || impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos platform;
    if (!platform.Init()) {
        return ge::GRAPH_FAILED;
    }
    std::map<std::string, std::string> socInfo = {
        {"ai_core_cnt", "8"}, {"vector_core_cnt", "8"}, {"core_type_list", "AICore"}};
    platform.SetPlatformRes("SoCInfo", socInfo);
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
    platform.SetPlatformRes("version", version);
    std::map<std::string, std::string> coreSpec = {{"ub_size", "262144"}};
    platform.SetPlatformRes("AICoreSpec", coreSpec);
    platform.SetCoreNumByCoreType("AICore");

    struct SwiGluCompileInfo {
    } compileInfo;
    auto data = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(1);
    if (data == nullptr || ws == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<gert::StorageShape*> inputShapes = {&yGradShape, &xShape};
    std::vector<gert::StorageShape*> outputShapes = {&outShape};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwiGluGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)}})
                      .TilingData(data.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return impl->tiling(context);
}
} // namespace

TEST_F(SwiGluTiling, swi_glu_grad_rejects_empty_y_grad)
{
    gert::StorageShape yGradShape = {{2, 0}, {2, 0}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 32}, {2, 32}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_rejects_empty_x)
{
    gert::StorageShape yGradShape = {{2, 16}, {2, 16}};
    gert::StorageShape xShape = {{0}, {0}};
    gert::StorageShape outShape = {{0}, {0}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_rejects_invalid_y_grad_shape)
{
    gert::StorageShape yGradShape = {{2, 15}, {2, 15}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 32}, {2, 32}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_rejects_rank_mismatch)
{
    gert::StorageShape yGradShape = {{2, 16, 1}, {2, 16, 1}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 32}, {2, 32}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_rejects_invalid_out_shape)
{
    gert::StorageShape yGradShape = {{2, 16}, {2, 16}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 31}, {2, 31}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_rejects_int64_max_dim)
{
    gert::StorageShape yGradShape = {{2, 16}, {2, 16}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 32}, {2, 32}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape, std::numeric_limits<int64_t>::max()), ge::GRAPH_FAILED);
}

TEST_F(SwiGluTiling, swi_glu_grad_accepts_valid_shape)
{
    gert::StorageShape yGradShape = {{2, 16}, {2, 16}};
    gert::StorageShape xShape = {{2, 32}, {2, 32}};
    gert::StorageShape outShape = {{2, 32}, {2, 32}};
    EXPECT_EQ(RunSwiGluGradTiling(yGradShape, xShape, outShape), ge::GRAPH_SUCCESS);
}
