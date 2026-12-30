/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/rms_norm_tiling.h"
#include "kernel_run_context_facker.h"
#include "tiling_context_faker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class RmsNormTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormTiling TearDown" << std::endl; }
};

TEST_F(RmsNormTiling, rms_norm_mixtype_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape gamma_shape = {{
                                          25600,
                                      },
                                      {
                                          25600,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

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
    static optiling::Tiling4RmsNormCompileInfo compile_info;

    std::string op_type("RmsNorm");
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
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gamma_shape = {{
                                          2560,
                                      },
                                      {
                                          2560,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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

    static optiling::Tiling4RmsNormCompileInfo compile_info;

    std::string op_type("RmsNorm");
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
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // workspaces nullptr return failed
    // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // // todo check tiling result
    // auto tiling_key = tiling_context->GetTilingKey();
    // ASSERT_EQ(tiling_key, 0);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape gamma_shape = {{
                                          25600,
                                      },
                                      {
                                          25600,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    static optiling::Tiling4RmsNormCompileInfo compile_info = {40, 196608, platform_ascendc::SocVersion::ASCEND910B};

    std::string op_type("RmsNorm");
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
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_003)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gamma_shape = {{
                                          2560,
                                      },
                                      {
                                          2560,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1110);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_004)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape gamma_shape = {{
                                          25600,
                                      },
                                      {
                                          25600,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;

    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_005)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{2, 1, 186175500}, {2, 1, 186175500}};
    gert::StorageShape gamma_shape = {{
                                          186175500,
                                      },
                                      {
                                          186175500,
                                      }};
    gert::StorageShape out_shape = {{2, 1, 186175500}, {2, 1, 186175500}};
    gert::StorageShape rstd_shape = {{2, 1, 1}, {2, 1, 1}};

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
    static optiling::Tiling4RmsNormCompileInfo compile_info = {40, 196608, platform_ascendc::SocVersion::ASCEND910B};

    std::string op_type("RmsNorm");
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
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_006)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape gamma_shape = {{
                                          256,
                                      },
                                      {
                                          256,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_perf_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{512, 24, 128}, {512, 24, 128}};
    gert::StorageShape gamma_shape = {{
                                          128,
                                      },
                                      {
                                          128,
                                      }};
    gert::StorageShape out_shape = {{512, 24, 128}, {512, 24, 128}};
    gert::StorageShape rstd_shape = {{512, 24, 1}, {512, 24, 1}};
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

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
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    static optiling::Tiling4RmsNormCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.totalUbSize = 245760;

    std::string op_type("RmsNorm");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND950;
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 5000);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_split_D_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{1, 24, 20000}, {1, 24, 20000}};
    gert::StorageShape gamma_shape = {{
                                          20000,
                                      },
                                      {
                                          20000,
                                      }};
    gert::StorageShape out_shape = {{1, 24, 20000}, {1, 24, 20000}};
    gert::StorageShape rstd_shape = {{1, 24, 1}, {1, 24, 1}};
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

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
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    static optiling::Tiling4RmsNormCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.totalUbSize = 245760;

    std::string op_type("RmsNorm");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND950;
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2001);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_mix_dtype_1)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape gamma_shape = {{
                                          25600,
                                      },
                                      {
                                          25600,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;

    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 1);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_mix_dtype_3)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 12288}, {24, 1, 12288}};
    gert::StorageShape gamma_shape = {{
                                          12288,
                                      },
                                      {
                                          12288,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 12288}, {24, 1, 12288}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;

    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 3);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_err_shape_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gamma_shape = {{
                                          2000,
                                      },
                                      {
                                          2000,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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

    static optiling::Tiling4RmsNormCompileInfo compile_info = {40, 196608, platform_ascendc::SocVersion::ASCEND910B};

    std::string op_type("RmsNorm");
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
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_err_shape_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 0, 256}, {24, 0, 256}};
    gert::StorageShape gamma_shape = {{
                                          256,
                                      },
                                      {
                                          256,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_err_shape_003)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape gamma_shape = {{
                                          0,
                                      },
                                      {
                                          0,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_err_shape_004)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape gamma_shape = {{
                                          256,
                                      },
                                      {
                                          256,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 33}, {24, 1, 33}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormTiling, rms_norm_tiling_err_shape_005)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape gamma_shape = {{
                                          256,
                                      },
                                      {
                                          256,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape rstd_shape = {{0, 1, 1}, {0, 1, 1}};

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
    struct Tiling4RmsNormCompileInfo {
        uint32_t totalCoreNum = 40;
        uint64_t totalUbSize = 196608;
        platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    };
    Tiling4RmsNormCompileInfo compile_info;
    std::string op_type("RmsNorm");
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
    compile_info.curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // dlog_setlevel(0, 3, 0);
}

namespace {
struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blockDim = 0;
    size_t workspaceCount = 0;
    size_t workspace = 0;
    size_t systemWorkspace = 0;
    std::array<uint8_t, 4096> data{};
};

// Wire layouts are checked independently of the host TilingDef setter cache.
struct FullLoadPacket {
    uint64_t numRow, numCol, numColAlign, blockFactor, foldPoint, ubFactor;
    float epsilon, avgFactor;
    uint64_t lastBlockFactor;
};
struct SplitARPacket {
    uint64_t numRow, numCol, rBlockFactor, rBlockNum, tailR, ubFactor, numRowAlign;
    float epsilon, avgFactor;
};
struct TransPacket {
    uint64_t numRow, numCol, rAligned, rTileBase, tileALen;
    float epsilon, avgFactor;
};
struct EmptyPacket {
    uint64_t numRow, usedCoreNum, rowsPerCore, rowsPerTailCore, tailCoreStartIndex, rowsPerLoop;
};
template <typename T>
T Decode(const TilingResult& result)
{
    T packet{};
    std::memcpy(&packet, result.data.data(), sizeof(packet));
    return packet;
}

TilingResult RunShapeTiling(gert::StorageShape x, gert::StorageShape gamma, gert::StorageShape rstd, ge::DataType dx,
                            ge::DataType dg, int32_t deterministic = 0, const char* opType = "RmsNorm",
                            uint32_t cores = 64, uint64_t ubSize = 253952, const char* soc = "Ascend950",
                            const char* arch = "3510", float epsilon = 1e-6f)
{
    gert::StorageShape y = x;
    fe::PlatFormInfos platform;
    EXPECT_TRUE(platform.Init());
    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    const char* hardware = R"({"hardware_info": {"UB_SIZE":253952, "CORE_NUM":64,
        "L2_SIZE":33554432, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":131072}})";
    GetPlatFormInfos(hardware, socInfos, aicoreSpec, intrinsics);
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    std::map<std::string, std::string> version = {{"Short_SoC_version", soc}, {"NpuArch", arch}};
    platform.SetPlatformRes("version", version);
    optiling::Tiling4RmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = cores;
    compileInfo.totalUbSize = ubSize;
    compileInfo.curSocVersion = platform_ascendc::PlatformAscendC(&platform).GetSocVersion();
    auto raw = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &gamma})
                      .OutputShapes({&y, &rstd})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, dx, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dg, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dx, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)}})
                      .DeterministicLevelInfo(deterministic)
                      .TilingData(raw.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    TilingResult result;
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr) {
        return result;
    }
    result.status = impl->tiling(context);
    result.key = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    result.systemWorkspace = platform_ascendc::PlatformAscendC(&platform).GetLibApiWorkSpaceSize();
    if (result.status == ge::GRAPH_SUCCESS) {
        result.workspaceCount = context->GetWorkspaceNum();
        if (result.workspaceCount > 0) {
            result.workspace = context->GetWorkspaceSizes(result.workspaceCount)[0];
        }
        auto* rawData = context->GetRawTilingData();
        std::memcpy(result.data.data(), rawData->GetData(), rawData->GetDataSize());
    }
    return result;
}

TilingResult RunTiling(int64_t a, int64_t r, ge::DataType dx, ge::DataType dg, int32_t deterministic = 0,
                       const char* opType = "RmsNorm", uint32_t cores = 64, uint64_t ubSize = 253952)
{
    return RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, deterministic, opType, cores, ubSize);
}

const std::array<std::pair<ge::DataType, ge::DataType>, 5> DTYPES = {{{ge::DT_FLOAT16, ge::DT_FLOAT16},
                                                                      {ge::DT_BF16, ge::DT_BF16},
                                                                      {ge::DT_FLOAT, ge::DT_FLOAT},
                                                                      {ge::DT_FLOAT16, ge::DT_FLOAT},
                                                                      {ge::DT_BF16, ge::DT_FLOAT}}};

TEST(RmsNormTemplatesTiling, LegacyMixedDtypeUbFailureReportsOnce)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    const auto result = RunShapeTiling({{2, 4096}, {2, 4096}}, {{4096}, {4096}}, {{2, 1}, {2, 1}}, ge::DT_FLOAT16,
                                       ge::DT_FLOAT, 0, "RmsNorm", 64, 2048, "Ascend910B", "2201");
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1009");
    EXPECT_EQ(errors[0].args_map.at("opName"), "RmsNorm");
    EXPECT_NE(errors[0].args_map.at("reason").find("Available UB=1024"), std::string::npos);
    EXPECT_NE(errors[0].args_map.at("reason").find("fixed buffer requirement=2560"), std::string::npos);
}

const std::array<std::pair<ge::DataType, ge::DataType>, 4> CACHE_DTYPES = {{{ge::DT_FLOAT16, ge::DT_FLOAT16},
                                                                            {ge::DT_BF16, ge::DT_BF16},
                                                                            {ge::DT_FLOAT16, ge::DT_FLOAT},
                                                                            {ge::DT_BF16, ge::DT_FLOAT}}};

const std::array<std::pair<const char*, const char*>, 2> A6_PLATFORMS = {
    {{"Ascend960DT", "9201"}, {"Ascend960PR", "9202"}}};

uint64_t FullLoadAllocatedBytes(const FullLoadPacket& data, uint64_t gammaBytes, bool saveXFp32)
{
    // Sum the actual kernel InitBuffer allocations, including each aligned rstd buffer.
    const uint64_t rstdBytes = (data.ubFactor + 7) / 8 * 32;
    const uint64_t partialSumsPerRow = ((data.foldPoint + 63) / 64 + 7) / 8 * 8;
    // The kernel rounds the FP32 X cache up to the last whole-vector read, so the
    // tail-read headroom is part of the allocation.
    const uint64_t colLoops = (data.numColAlign + 63) / 64;
    const uint64_t xFp32Bytes = saveXFp32 ? ((data.ubFactor - 1) * data.numColAlign + colLoops * 64) * sizeof(float) :
                                            0;
    return data.numColAlign * gammaBytes + 4 * data.ubFactor * data.numColAlign * sizeof(uint16_t) + 3 * rstdBytes +
           data.ubFactor * partialSumsPerRow * sizeof(float) + xFp32Bytes;
}

TEST(RmsNormTemplatesTiling, XFp32CacheAdmissionAndBufferBudget)
{
    constexpr uint64_t ubSize = 384 * 1024;
    const std::array<int64_t, 16> reductionLengths = {1,   63,  64,   65,   127,  128,  129,   511,
                                                      512, 513, 4096, 8191, 8192, 8193, 16383, 16384};
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (const auto& [dx, dg] : CACHE_DTYPES) {
            for (int64_t a : {1L, 65L, 39936L}) {
                for (int64_t r : reductionLengths) {
                    SCOPED_TRACE(::testing::Message()
                                 << soc << " A=" << a << " R=" << r << " dx=" << dx << " gamma=" << dg);
                    auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm",
                                                 64, ubSize, soc, arch);
                    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                    const auto data = Decode<FullLoadPacket>(result);
                    EXPECT_EQ(data.numRow, a);
                    EXPECT_EQ(data.numCol, r);
                    EXPECT_EQ(data.numColAlign, (r + 15) / 16 * 16);
                    EXPECT_EQ(data.blockFactor, (a + 63) / 64);
                    EXPECT_EQ((result.blockDim - 1) * data.blockFactor + data.lastBlockFactor, a);
                    EXPECT_GT(data.ubFactor, 0);
                    EXPECT_LE(data.ubFactor, data.blockFactor);
                    EXPECT_EQ(data.foldPoint & (data.foldPoint - 1), 0);
                    EXPECT_LT(data.foldPoint, data.numColAlign);
                    EXPECT_GE(2 * data.foldPoint, data.numColAlign);
                    EXPECT_FLOAT_EQ(data.avgFactor, 1.0f / static_cast<float>(r));
                    EXPECT_EQ(result.workspaceCount, 1);
                    EXPECT_EQ(result.workspace, 0);
                    const uint64_t gammaBytes = dg == ge::DT_FLOAT ? 4 : 2;
                    const uint64_t colLoops = (data.numColAlign + 63) / 64;
                    const uint64_t colOuterThreshold = colLoops * optiling::COL_OUTER_ROW_PER_VECTOR_THRESHOLD;
                    if (result.key == optiling::RMSNORM_REGBASE_XFP32_CACHE) {
                        // The cache is admitted only when column-outer traversal is predicted.
                        EXPECT_GT(data.ubFactor, colOuterThreshold);
                        EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, true), ubSize - 1024);
                    } else {
                        ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
                        EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, false), ubSize - 1024);
                    }
                    // Tiles that can never reach the column-outer threshold must not enable the cache.
                    if (data.blockFactor <= colOuterThreshold) {
                        EXPECT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
                    }
                }
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, XFp32CacheProductAndDtypeGate)
{
    constexpr int64_t a = 39936;
    constexpr int64_t r = 512;
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (const auto& [dx, dg] : DTYPES) {
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         393216, soc, arch);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, (dx == ge::DT_FLOAT16 || dx == ge::DT_BF16) ? optiling::RMSNORM_REGBASE_XFP32_CACHE :
                                                                                optiling::RMSNORM_REGBASE_NORMAL);
            auto gemma = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "GemmaRmsNorm", 64,
                                        393216, soc, arch);
            ASSERT_EQ(gemma.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(gemma.key, optiling::RMSNORM_REGBASE_NORMAL);
            EXPECT_EQ(gemma.workspaceCount, 0);
        }
    }
    for (const char* soc : {"Ascend950", "Ascend350"}) {
        for (const auto& [dx, dg] : DTYPES) {
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         393216, soc, "3510");
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
        }
    }
}

TEST(RmsNormTemplatesTiling, XFp32CacheDroppedWhenColumnOuterNotReached)
{
    // R=16384 tiles to a couple of rows on any UB, far below the column-outer
    // threshold, so the cache must be dropped instead of shrinking the tiles.
    constexpr int64_t a = 128;
    constexpr int64_t r = 16384;
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (const auto& [dx, dg] : CACHE_DTYPES) {
            SCOPED_TRACE(::testing::Message() << soc << " dx=" << dx << " gamma=" << dg);
            // Comfortably above the full-load budget: normal path whose tiling must
            // match an Ascend950 host exactly (no cache penalty on wide rows).
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         393216, soc, arch);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
            auto original = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                           393216, "Ascend950", "3510");
            ASSERT_EQ(original.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(original.key, optiling::RMSNORM_REGBASE_NORMAL);
            EXPECT_EQ(result.blockDim, original.blockDim);
            EXPECT_EQ(std::memcmp(result.data.data(), original.data.data(), sizeof(FullLoadPacket)), 0);
            // Far below the full-load budget: the normal path itself falls back to split-D.
            auto split = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                        100000, soc, arch);
            ASSERT_EQ(split.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(split.key, optiling::RMSNORM_REGBASE_SPLIT);
            EXPECT_EQ(split.blockDim, 64);
            EXPECT_EQ(split.workspaceCount, 1);
            EXPECT_EQ(split.workspace, 0);
            // Beyond the full-load reduction limit: split-D regardless of UB.
            auto splitWide = RunShapeTiling({{a, r + 1}, {a, r + 1}}, {{r + 1}, {r + 1}}, {{a, 1}, {a, 1}}, dx, dg, 0,
                                            "RmsNorm", 64, 393216, soc, arch);
            ASSERT_EQ(splitWide.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(splitWide.key, optiling::RMSNORM_REGBASE_SPLIT);
        }
    }
}

TEST(RmsNormTemplatesTiling, XFp32CacheKeepsDeterministicTiling)
{
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (const auto& [dx, dg] : CACHE_DTYPES) {
            // Exercise all four reduction ranges and both cache decisions,
            // retaining the original R=513 regression.
            for (int64_t r : {63L, 65L, 129L, 513L, 8193L}) {
                SCOPED_TRACE(::testing::Message() << soc << " R=" << r << " dx=" << dx << " gamma=" << dg);
                auto reference = RunShapeTiling({{39936, r}, {39936, r}}, {{r}, {r}}, {{39936, 1}, {39936, 1}}, dx, dg,
                                                0, "RmsNorm", 64, 393216, soc, arch);
                ASSERT_EQ(reference.status, ge::GRAPH_SUCCESS);
                ASSERT_TRUE(reference.key == optiling::RMSNORM_REGBASE_XFP32_CACHE ||
                            reference.key == optiling::RMSNORM_REGBASE_NORMAL);
                for (int32_t level : {1, 2, 3}) {
                    auto result = RunShapeTiling({{39936, r}, {39936, r}}, {{r}, {r}}, {{39936, 1}, {39936, 1}}, dx, dg,
                                                 level, "RmsNorm", 64, 393216, soc, arch);
                    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                    EXPECT_EQ(result.key, reference.key);
                    EXPECT_EQ(result.blockDim, reference.blockDim);
                    EXPECT_EQ(std::memcmp(result.data.data(), reference.data.data(), sizeof(FullLoadPacket)), 0);
                }
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, XFp32CacheNetworkShapesAndA5Regression)
{
    // batch, sequence, reduction length, established A5 rows per UB tile for 16-bit X.
    const std::array<std::array<int64_t, 4>, 2> cases = {{{624, 64, 512, 60}, {2, 4096, 4096, 7}}};
    for (const auto& shape : cases) {
        const int64_t batch = shape[0];
        const int64_t sequence = shape[1];
        const int64_t r = shape[2];
        const int64_t a = batch * sequence;
        // 512-col tiles hold dozens of cached rows (> 4*colLoops) and keep the cache;
        // 4096-col tiles only reach a handful of rows (< 4*colLoops), so the cache is
        // dropped and the A6 tiling must match the non-A6 result exactly.
        const bool cacheExpected = (r == 512);
        for (const auto& [dx, dg] : CACHE_DTYPES) {
            const uint64_t gammaBytes = dg == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
            for (const auto& [soc, arch] : A6_PLATFORMS) {
                SCOPED_TRACE(::testing::Message() << soc << " shape=" << batch << "," << sequence << "," << r
                                                  << " dx=" << dx << " gamma=" << dg);
                auto result = RunShapeTiling({{batch, sequence, r}, {batch, sequence, r}}, {{r}, {r}},
                                             {{batch, sequence, 1}, {batch, sequence, 1}}, dx, dg, 0, "RmsNorm", 64,
                                             393216, soc, arch);
                ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                ASSERT_EQ(result.key,
                          cacheExpected ? optiling::RMSNORM_REGBASE_XFP32_CACHE : optiling::RMSNORM_REGBASE_NORMAL);
                const auto data = Decode<FullLoadPacket>(result);
                EXPECT_EQ(data.numRow, a);
                EXPECT_EQ(data.numCol, r);
                EXPECT_EQ((result.blockDim - 1) * data.blockFactor + data.lastBlockFactor, a);
                EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, cacheExpected), 393216 - 1024);
                if (!cacheExpected) {
                    auto original = RunShapeTiling({{batch, sequence, r}, {batch, sequence, r}}, {{r}, {r}},
                                                   {{batch, sequence, 1}, {batch, sequence, 1}}, dx, dg, 0, "RmsNorm",
                                                   64, 393216, "Ascend950", "3510");
                    ASSERT_EQ(original.status, ge::GRAPH_SUCCESS);
                    ASSERT_EQ(original.key, optiling::RMSNORM_REGBASE_NORMAL);
                    EXPECT_EQ(result.blockDim, original.blockDim);
                    EXPECT_EQ(std::memcmp(result.data.data(), original.data.data(), sizeof(FullLoadPacket)), 0);
                }
                auto flattened = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm",
                                                64, 393216, soc, arch);
                ASSERT_EQ(flattened.status, ge::GRAPH_SUCCESS);
                EXPECT_EQ(result.key, flattened.key);
                EXPECT_EQ(result.blockDim, flattened.blockDim);
                EXPECT_EQ(std::memcmp(result.data.data(), flattened.data.data(), sizeof(FullLoadPacket)), 0);
            }
            auto original = RunShapeTiling({{batch, sequence, r}, {batch, sequence, r}}, {{r}, {r}},
                                           {{batch, sequence, 1}, {batch, sequence, 1}}, dx, dg, 0, "RmsNorm", 56,
                                           253952, "Ascend950", "3510");
            ASSERT_EQ(original.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(original.key, optiling::RMSNORM_REGBASE_NORMAL);
            const auto data = Decode<FullLoadPacket>(original);
            EXPECT_EQ(data.numRow, a);
            EXPECT_EQ(data.numCol, r);
            EXPECT_EQ(data.ubFactor, shape[3]);
            EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, false), 253952 - 1024);
        }
    }
}

TEST(RmsNormTemplatesTiling, XFp32CacheCoreCountsAndUbBoundaries)
{
    constexpr uint64_t ubSize = 384 * 1024;
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (uint32_t cores : {32U, 56U, 64U}) {
            for (const auto& [dx, dg] : CACHE_DTYPES) {
                for (int64_t a : {int64_t(cores) - 1, int64_t(cores), int64_t(cores) + 1, int64_t(39936)}) {
                    for (int64_t r : {1L, 64L, 65L, 128L, 129L, 512L, 513L, 4096L, 8192L, 8193L, 16384L}) {
                        SCOPED_TRACE(::testing::Message() << soc << " cores=" << cores << " A=" << a << " R=" << r
                                                          << " dx=" << dx << " gamma=" << dg);
                        auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0,
                                                     "RmsNorm", cores, ubSize, soc, arch);
                        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                        const auto data = Decode<FullLoadPacket>(result);
                        EXPECT_GT(result.blockDim, 0);
                        EXPECT_LE(result.blockDim, cores);
                        EXPECT_EQ(data.blockFactor, (a + cores - 1) / cores);
                        EXPECT_EQ((result.blockDim - 1) * data.blockFactor + data.lastBlockFactor, a);
                        EXPECT_GT(data.lastBlockFactor, 0);
                        EXPECT_LE(data.lastBlockFactor, data.blockFactor);
                        EXPECT_GT(data.ubFactor, 0);
                        EXPECT_LE(data.ubFactor, data.blockFactor);
                        const uint64_t gammaBytes = dg == ge::DT_FLOAT ? 4 : 2;
                        const uint64_t colLoops = (data.numColAlign + 63) / 64;
                        const uint64_t colOuterThreshold = colLoops * optiling::COL_OUTER_ROW_PER_VECTOR_THRESHOLD;
                        if (result.key == optiling::RMSNORM_REGBASE_XFP32_CACHE) {
                            EXPECT_GT(data.ubFactor, colOuterThreshold);
                            EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, true), ubSize - 1024);
                        } else {
                            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
                            EXPECT_LE(FullLoadAllocatedBytes(data, gammaBytes, false), ubSize - 1024);
                        }
                        if (data.blockFactor <= colOuterThreshold) {
                            EXPECT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
                        }
                    }
                }
                // Wide rows never reach the column-outer threshold: the cache is dropped,
                // and a tight UB falls back to split-D on the normal path.
                const int64_t a = 2 * cores;
                constexpr int64_t r = 16384;
                for (uint64_t limit : {100000ULL, 393216ULL}) {
                    SCOPED_TRACE(::testing::Message()
                                 << soc << " cores=" << cores << " dx=" << dx << " gamma=" << dg << " UB=" << limit);
                    auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm",
                                                 cores, limit, soc, arch);
                    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                    EXPECT_EQ(result.key,
                              limit == 100000ULL ? optiling::RMSNORM_REGBASE_SPLIT : optiling::RMSNORM_REGBASE_NORMAL);
                    EXPECT_EQ(result.blockDim, cores);
                    EXPECT_EQ(result.workspaceCount, 1);
                    EXPECT_EQ(result.workspace, 0);
                }
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, A6ProductFallbackAndInvalidInputs)
{
    for (const auto& [soc, arch] : A6_PLATFORMS) {
        for (uint32_t cores : {32U, 56U, 64U}) {
            for (const auto& [dx, dg] : DTYPES) {
                SCOPED_TRACE(::testing::Message() << soc << " cores=" << cores << " dx=" << dx << " dg=" << dg);
                for (const auto& [a, r] : {std::pair<int64_t, int64_t>{32769, 8}, {3, 1048579}}) {
                    for (const char* opType : {"RmsNorm", "GemmaRmsNorm"}) {
                        auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, opType,
                                                     cores, 393216, soc, arch);
                        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                        const bool isRmsNorm = std::string(opType) == "RmsNorm";
                        const uint64_t fullLoadKey = isRmsNorm && (dx == ge::DT_FLOAT16 || dx == ge::DT_BF16) ?
                                                         optiling::RMSNORM_REGBASE_XFP32_CACHE :
                                                         optiling::RMSNORM_REGBASE_NORMAL;
                        EXPECT_EQ(result.key, r == 8 ? fullLoadKey : optiling::RMSNORM_REGBASE_SPLIT);
                        EXPECT_EQ(result.workspaceCount, isRmsNorm ? 1 : 0);
                        EXPECT_EQ(result.workspace, 0);
                    }
                }
                // Empty-input support covers the whole regbase family, so Ascend 960 products behave like Ascend950.
                for (const auto& [a, r] : {std::pair<int64_t, int64_t>{7, 0}, {0, 64}, {100001, 0}}) {
                    auto empty = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm",
                                                cores, 393216, soc, arch);
                    ASSERT_EQ(empty.status, ge::GRAPH_SUCCESS);
                    EXPECT_EQ(empty.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
                    EXPECT_GE(empty.blockDim, 1U);
                    EXPECT_LE(empty.blockDim, cores);
                    EXPECT_EQ(empty.workspaceCount, 1U);
                    EXPECT_EQ(empty.workspace, 0U);
                    const auto data = Decode<EmptyPacket>(empty);
                    EXPECT_EQ(data.numRow, static_cast<uint64_t>(a));
                    EXPECT_EQ(data.usedCoreNum, empty.blockDim);
                    EXPECT_EQ(data.tailCoreStartIndex, empty.blockDim - 1);
                    EXPECT_EQ((data.usedCoreNum - 1) * data.rowsPerCore + data.rowsPerTailCore,
                              static_cast<uint64_t>(a));
                    EXPECT_GT(data.rowsPerLoop, 0U);
                    if (a > 0) {
                        EXPECT_EQ(data.rowsPerCore % 8, 0U);
                        EXPECT_GT(data.rowsPerTailCore, 0U);
                    } else {
                        EXPECT_EQ(empty.blockDim, 1U);
                        EXPECT_EQ(data.rowsPerTailCore, 0U);
                    }
                }
                EXPECT_EQ(RunShapeTiling({{64, 512}, {64, 512}}, {{512}, {512}}, {{64, 1}, {64, 1}}, dx, dg, 0,
                                         "RmsNorm", 0, 393216, soc, arch)
                              .status,
                          ge::GRAPH_FAILED);
                EXPECT_EQ(RunShapeTiling({{64, 512}, {64, 512}}, {{512}, {512}}, {{64, 1}, {64, 1}}, dx, dg, 0,
                                         "RmsNorm", cores, 2048, soc, arch)
                              .status,
                          ge::GRAPH_FAILED);
                EXPECT_EQ(RunShapeTiling({{64, 512}, {64, 512}}, {{513}, {513}}, {{64, 1}, {64, 1}}, dx, dg, 0,
                                         "RmsNorm", cores, 393216, soc, arch)
                              .status,
                          ge::GRAPH_FAILED);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, TransposeAdmissionAndBufferBudget)
{
    for (const auto& [dx, dg] : DTYPES) {
        const int64_t xBytes = dx == ge::DT_FLOAT ? 4 : 2;
        const int64_t gBytes = dg == ge::DT_FLOAT ? 4 : 2;
        const int64_t maxR = 32 / xBytes;
        EXPECT_EQ(RunTiling(32768, maxR, dx, dg).key, optiling::RMSNORM_REGBASE_NORMAL);
        for (int64_t r : {1L, maxR - 1, maxR}) {
            auto result = RunTiling(32769, r, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_TRANSPOSE);
            auto data = Decode<TransPacket>(result);
            EXPECT_LE(r * xBytes, 32);
            EXPECT_LT(r * xBytes, 128);
            const uint64_t ubBytes = data.rAligned * gBytes +
                                     data.tileALen * (data.rAligned * (xBytes * 4 + sizeof(float)) + sizeof(float) * 2);
            EXPECT_LE(ubBytes, 253952 - 1024);
            EXPECT_EQ(data.tileALen % 16, 0);
            EXPECT_GT(result.blockDim, 0);
            EXPECT_LE(result.blockDim, 64);
        }
        EXPECT_EQ(RunTiling(32769, maxR + 1, dx, dg).key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_EQ(RunTiling(32769, 128 / xBytes, dx, dg).key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_EQ(RunTiling(32769, maxR, dx, dg, 3).key, optiling::RMSNORM_REGBASE_NORMAL);
    }
}

TEST(RmsNormTemplatesTiling, TransposeFullVectorReadHeadroom)
{
    constexpr uint64_t ubSize = 253952;
    constexpr uint64_t reservedBytes = 1024;
    for (const auto& [dx, dg] : DTYPES) {
        const uint64_t xBytes = dx == ge::DT_FLOAT ? 4 : 2;
        const uint64_t gBytes = dg == ge::DT_FLOAT ? 4 : 2;
        for (int64_t a : {32769L, 65537L, 242688L, 288768L, 1000001L}) {
            for (uint32_t cores : {32U, 56U, 64U}) {
                auto result = RunTiling(a, 32 / xBytes, dx, dg, 0, "RmsNorm", cores);
                ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_TRANSPOSE);
                const auto data = Decode<TransPacket>(result);
                const uint64_t allocatedBytes = data.rAligned * gBytes +
                                                data.tileALen *
                                                    (data.rAligned * (4 * xBytes + sizeof(float)) + 2 * sizeof(float));
                const uint64_t tailElements = (64 - data.tileALen % 64) % 64;
                EXPECT_EQ(data.tileALen % 16, 0);
                EXPECT_LE(tailElements, 48);
                EXPECT_LE(allocatedBytes, ubSize - reservedBytes);
                // This checks the UB-wide read window, not individual buffer padding.
                EXPECT_LE(allocatedBytes + tailElements * sizeof(float), ubSize);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, NewPerformanceTemplatesOnlyOnAscend950)
{
    for (const auto& [dx, dg] : DTYPES) {
        for (const auto& [a, r, oldKey] : {std::array<int64_t, 3>{32769, 8, optiling::RMSNORM_REGBASE_NORMAL},
                                           std::array<int64_t, 3>{3, 1048579, optiling::RMSNORM_REGBASE_SPLIT}}) {
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         253952, "Ascend350", "3510");
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, oldKey);
        }
    }
}

TEST(RmsNormTemplatesTiling, DeterministicLevelsKeepFixedReductionTemplates)
{
    for (const auto& [dx, dg] : DTYPES) {
        for (int32_t level : {0, 1, 2}) {
            EXPECT_EQ(RunTiling(32769, 8, dx, dg, level).key, optiling::RMSNORM_REGBASE_TRANSPOSE);
            EXPECT_EQ(RunTiling(3, 1048579, dx, dg, level).key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        }
        EXPECT_EQ(RunTiling(32769, 8, dx, dg, 3).key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_EQ(RunTiling(3, 1048579, dx, dg, 3).key, optiling::RMSNORM_REGBASE_SPLIT);
    }
}

TEST(RmsNormTemplatesTiling, SplitReduceAdmissionWorkspaceAndTails)
{
    for (const auto& [dx, dg] : DTYPES) {
        for (int64_t a : {1L, 3L, 7L, 8L}) {
            auto result = RunTiling(a, 1048579, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
            auto data = Decode<SplitARPacket>(result);
            EXPECT_EQ(data.rBlockNum, result.blockDim);
            EXPECT_GE(result.blockDim, 2);
            EXPECT_LE(result.blockDim, 64);
            EXPECT_LT(a * 4, 64 * 32);
            const uint64_t xBytes = dx == ge::DT_FLOAT ? 4 : 2;
            const uint64_t gBytes = dg == ge::DT_FLOAT ? 4 : 2;
            EXPECT_EQ(data.rBlockFactor * xBytes % 32, 0);
            EXPECT_EQ(data.rBlockFactor * gBytes % 32, 0);
            EXPECT_EQ((data.rBlockNum - 1) * data.rBlockFactor + data.tailR, 1048579);
            EXPECT_GT(data.tailR, 0);
            EXPECT_LE(data.tailR, data.rBlockFactor);
            EXPECT_EQ(data.ubFactor & (data.ubFactor - 1), 0);
            EXPECT_GE(data.rBlockFactor, data.ubFactor);
            EXPECT_EQ(result.workspace - result.systemWorkspace, data.rBlockNum * data.numRowAlign * 4);
        }
        auto huge = RunTiling(1, 1048579, dx, dg);
        auto data = Decode<SplitARPacket>(huge);
        const int64_t threshold = data.ubFactor * 8 * 2;
        EXPECT_EQ(RunTiling(1, threshold - 1, dx, dg).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(1, threshold, dx, dg).key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        // The fixed A cap and inherited R threshold are independent boundaries.
        // Include low-core platforms so the two-way R parallelism cap is retained.
        for (uint32_t cores : {2U, 8U, 16U, 32U, 56U, 64U}) {
            const int64_t maxA = std::min<int64_t>(8, cores / 2);
            for (int64_t a : {1L, maxA}) {
                auto reference = RunTiling(a, 1048579, dx, dg, 0, "RmsNorm", cores);
                ASSERT_EQ(reference.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
                auto packet = Decode<SplitARPacket>(reference);
                const int64_t rThreshold = 16 * packet.ubFactor;
                EXPECT_EQ(RunTiling(a, rThreshold - 1, dx, dg, 0, "RmsNorm", cores).key,
                          optiling::RMSNORM_REGBASE_SPLIT);
                for (int64_t r : {rThreshold, rThreshold + 1, 2 * rThreshold - 1, 2 * rThreshold + 1}) {
                    auto boundary = RunTiling(a, r, dx, dg, 0, "RmsNorm", cores);
                    ASSERT_EQ(boundary.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
                    auto boundaryData = Decode<SplitARPacket>(boundary);
                    EXPECT_GE(boundaryData.rBlockFactor, boundaryData.ubFactor);
                }
            }
            EXPECT_EQ(RunTiling(maxA + 1, 1048579, dx, dg, 0, "RmsNorm", cores).key, optiling::RMSNORM_REGBASE_SPLIT);
        }
        EXPECT_EQ(RunTiling(1, 1048579, dx, dg, 0, "RmsNorm", 1).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(9, 1048579, dx, dg).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(28, 1048579, dx, dg, 0, "RmsNorm", 56).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(28, threshold, dx, dg, 0, "RmsNorm", 56).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(33, 1048579, dx, dg).key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(RunTiling(1, 1048579, dx, dg, 3).key, optiling::RMSNORM_REGBASE_SPLIT);
    }
    EXPECT_EQ(RunTiling(1, (1LL << 32) + 1, ge::DT_FLOAT, ge::DT_FLOAT).key, optiling::RMSNORM_REGBASE_SPLIT_AR);
}

TEST(RmsNormTemplatesTiling, SplitReduceAvoidsRepeatedTinyTiles)
{
    for (const auto& [dx, dg] : DTYPES) {
        if (dx == ge::DT_FLOAT) {
            continue;
        }
        auto result = RunTiling(8, 262147, dx, dg, 0, "RmsNorm", 56);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        auto data = Decode<SplitARPacket>(result);
        // 32 个完整 tile 和一个三元素尾块，避免 31 个核各有一个 16 元素尾 tile。
        EXPECT_EQ(data.ubFactor, 8192);
        EXPECT_EQ(data.rBlockFactor, 8192);
        EXPECT_EQ(data.rBlockNum, 33);
        EXPECT_EQ(data.tailR, 3);
        EXPECT_EQ(result.blockDim, 33);
        EXPECT_EQ(result.workspace - result.systemWorkspace, 33 * data.numRowAlign * sizeof(float));
    }
}

TEST(RmsNormTemplatesTiling, SplitReduceTileAlignmentRespectsCoreLimit)
{
    for (const auto& [dx, dg] : DTYPES) {
        auto result = RunTiling(8, 1048576, dx, dg, 0, "RmsNorm", 56);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        auto data = Decode<SplitARPacket>(result);
        // 向下对齐需要 64 核，超过实际 56 核时必须保留原分块。
        EXPECT_EQ(data.rBlockFactor, dx == ge::DT_FLOAT ? 18728 : 18736);
        EXPECT_EQ(data.rBlockNum, 56);
        EXPECT_EQ((data.rBlockNum - 1) * data.rBlockFactor + data.tailR, 1048576);
        auto aligned = RunTiling(8, 1048576, dx, dg, 0, "RmsNorm", 64);
        ASSERT_EQ(aligned.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        auto alignedData = Decode<SplitARPacket>(aligned);
        EXPECT_EQ(alignedData.rBlockFactor, 16384);
        EXPECT_EQ(alignedData.rBlockNum, 64);
        EXPECT_EQ(alignedData.tailR, 16384);
    }
}

TEST(RmsNormTemplatesTiling, SplitReduceSingleRowKeepsBalancedPartitions)
{
    for (const auto& [dx, dg] : DTYPES) {
        const bool isFp32 = dx == ge::DT_FLOAT;
        const int64_t r = isFp32 ? 65537 : 131073;
        auto result = RunTiling(1, r, dx, dg, 0, "RmsNorm", 56);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        auto data = Decode<SplitARPacket>(result);
        EXPECT_EQ(data.rBlockNum, 2);
        EXPECT_EQ(data.rBlockFactor, isFp32 ? 32776 : 65552);
        EXPECT_EQ(data.tailR, isFp32 ? 32761 : 65521);
    }
}

TEST(RmsNormTemplatesTiling, EmptyReduceAndEmptyOuterDimension)
{
    for (const auto& [dx, dg] : DTYPES) {
        for (int64_t a : {0L, 1L, 7L, 8193L, 1000001L}) {
            auto result = RunTiling(a, 0, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
            auto data = Decode<EmptyPacket>(result);
            EXPECT_EQ(data.numRow, a);
            EXPECT_EQ(data.usedCoreNum, result.blockDim);
            EXPECT_GT(data.rowsPerLoop, 0);
            EXPECT_EQ((data.usedCoreNum - 1) * data.rowsPerCore + data.rowsPerTailCore, a);
            if (a > 0) {
                EXPECT_EQ(data.rowsPerCore % 8, 0);
            }
        }
        EXPECT_EQ(RunTiling(0, 64, dx, dg).key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
        EXPECT_EQ(RunTiling(7, 0, dx, dg, 3).key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
    }
}

TEST(RmsNormTemplatesTiling, EmptyReductionMultiLoopBoundaries)
{
    struct EmptyReductionCase {
        uint64_t numRow;
        uint64_t expectedRowsPerCore;
        uint64_t expectedRowsPerTailCore;
        uint64_t expectedNormalLoops;
        uint64_t expectedTailLoops;
        uint64_t expectedNormalLast;
        uint64_t expectedTailLast;
    };
    // Raw UB is 253952 B; host reserves 1024 B before the empty-reduction tiler.
    constexpr uint64_t rowsPerLoop = 63232;
    constexpr uint64_t rowsPerBlock = 8;
    for (uint32_t cores : {32U, 56U, 64U}) {
        const uint64_t boundary = cores * rowsPerLoop;
        const uint64_t firstMultiLoopTail = rowsPerLoop - rowsPerBlock * (cores - 1) + 1;
        const std::array<EmptyReductionCase, 6> cases = {{
            {boundary - 1, rowsPerLoop, rowsPerLoop - 1, 1, 1, rowsPerLoop, rowsPerLoop - 1},
            {boundary, rowsPerLoop, rowsPerLoop, 1, 1, rowsPerLoop, rowsPerLoop},
            {boundary + 1, rowsPerLoop + rowsPerBlock, firstMultiLoopTail, 2, 1, rowsPerBlock, firstMultiLoopTail},
            {cores * (rowsPerLoop + rowsPerBlock) - 1, rowsPerLoop + rowsPerBlock, rowsPerLoop + rowsPerBlock - 1, 2, 2,
             rowsPerBlock, rowsPerBlock - 1},
            {2 * boundary, 2 * rowsPerLoop, 2 * rowsPerLoop, 2, 2, rowsPerLoop, rowsPerLoop},
            {cores * (2 * rowsPerLoop + rowsPerBlock) - 1, 2 * rowsPerLoop + rowsPerBlock,
             2 * rowsPerLoop + rowsPerBlock - 1, 3, 3, rowsPerBlock, rowsPerBlock - 1},
        }};
        for (const auto& [dx, dg] : DTYPES) {
            for (const auto& testCase : cases) {
                SCOPED_TRACE(::testing::Message()
                             << "cores=" << cores << " A=" << testCase.numRow << " dx=" << dx << " dg=" << dg);
                auto result = RunTiling(testCase.numRow, 0, dx, dg, 0, "RmsNorm", cores);
                ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
                const auto data = Decode<EmptyPacket>(result);
                EXPECT_EQ(result.blockDim, cores);
                EXPECT_EQ(data.usedCoreNum, cores);
                EXPECT_EQ(data.numRow, testCase.numRow);
                ASSERT_EQ(data.rowsPerLoop, rowsPerLoop);
                ASSERT_EQ(data.rowsPerCore, testCase.expectedRowsPerCore);
                ASSERT_EQ(data.rowsPerTailCore, testCase.expectedRowsPerTailCore);
                EXPECT_EQ(data.tailCoreStartIndex, cores - 1);
                EXPECT_EQ((cores - 1) * data.rowsPerCore + data.rowsPerTailCore, testCase.numRow);
                // Check both full-round reuse and the final DataCopyPad length.
                EXPECT_EQ((data.rowsPerCore - 1) / data.rowsPerLoop + 1, testCase.expectedNormalLoops);
                EXPECT_EQ((data.rowsPerTailCore - 1) / data.rowsPerLoop + 1, testCase.expectedTailLoops);
                EXPECT_EQ((data.rowsPerCore - 1) % data.rowsPerLoop + 1, testCase.expectedNormalLast);
                EXPECT_EQ((data.rowsPerTailCore - 1) % data.rowsPerLoop + 1, testCase.expectedTailLast);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, EmptyOutputMustMatchReducedShape)
{
    const gert::StorageShape x = {{2, 3, 0, 4}, {2, 3, 0, 4}};
    const gert::StorageShape gamma = {{0, 4}, {0, 4}};
    for (const auto& [dx, dg] : DTYPES) {
        for (const gert::StorageShape& valid :
             {gert::StorageShape{{2, 3, 1, 1}, {2, 3, 1, 1}}, gert::StorageShape{{2, 3}, {2, 3}}}) {
            auto result = RunShapeTiling(x, gamma, valid, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
            EXPECT_EQ(Decode<EmptyPacket>(result).numRow, 6);
        }
        for (const gert::StorageShape& invalid :
             {gert::StorageShape{{2, 3, 0, 1}, {2, 3, 0, 1}}, gert::StorageShape{{1, 1, 1, 1}, {1, 1, 1, 1}},
              gert::StorageShape{{2, 1}, {2, 1}}, gert::StorageShape{{2, 3, 1}, {2, 3, 1}},
              gert::StorageShape{{2, 3, 1, 1, 1}, {2, 3, 1, 1, 1}}}) {
            EXPECT_NE(RunShapeTiling(x, gamma, invalid, dx, dg).status, ge::GRAPH_SUCCESS);
        }
        // A==0 的合法输出为空，不能接受非空输出，也不能访问额外的 rank。
        EXPECT_EQ(RunShapeTiling({{0, 3, 4}, {0, 3, 4}}, {{4}, {4}}, {{0, 3, 1}, {0, 3, 1}}, dx, dg).status,
                  ge::GRAPH_SUCCESS);
        EXPECT_NE(RunShapeTiling({{0, 3, 4}, {0, 3, 4}}, {{4}, {4}}, {{1, 3, 1}, {1, 3, 1}}, dx, dg).status,
                  ge::GRAPH_SUCCESS);
    }
}

TEST(RmsNormTemplatesTiling, FullAxisEmptyReductionAcceptsScalarOutput)
{
    const gert::StorageShape scalar = {{}, {}};
    ASSERT_TRUE(scalar.GetStorageShape().IsScalar());
    ASSERT_EQ(scalar.GetStorageShape().GetShapeSize(), 1);
    for (const auto& [dx, dg] : DTYPES) {
        for (const gert::StorageShape& x :
             {gert::StorageShape{{0}, {0}}, gert::StorageShape{{0, 4}, {0, 4}},
              gert::StorageShape{{2, 0, 4}, {2, 0, 4}}, gert::StorageShape{{0, 0}, {0, 0}}}) {
            auto result = RunShapeTiling(x, x, scalar, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
            auto data = Decode<EmptyPacket>(result);
            EXPECT_EQ(data.numRow, scalar.GetStorageShape().GetShapeSize());
            EXPECT_EQ(data.usedCoreNum, 1);
            EXPECT_EQ(data.rowsPerTailCore, 1);
        }
    }
}

TEST(RmsNormTemplatesTiling, FullAxisEmptyReductionRejectsZeroElementOutput)
{
    const gert::StorageShape x = {{0}, {0}};
    ASSERT_EQ(x.GetStorageShape().GetShapeSize(), 0);
    for (const auto& [dx, dg] : DTYPES) {
        EXPECT_NE(RunShapeTiling(x, x, x, dx, dg).status, ge::GRAPH_SUCCESS);
    }
}

TEST(RmsNormTemplatesTiling, EmptyInputProductScope)
{
    for (const auto& [dx, dg] : DTYPES) {
        for (const char* soc : {"Ascend950", "Ascend350"}) {
            auto empty = RunShapeTiling({{2, 0}, {2, 0}}, {{0}, {0}}, {{2, 1}, {2, 1}}, dx, dg, 0, "RmsNorm", 56,
                                        253952, soc);
            ASSERT_EQ(empty.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(empty.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
            EXPECT_EQ(empty.blockDim, 1U);
            EXPECT_EQ(empty.workspaceCount, 1U);
            EXPECT_EQ(empty.workspace, 0U);
            const auto data = Decode<EmptyPacket>(empty);
            EXPECT_EQ(data.numRow, 2U);
            EXPECT_EQ(data.usedCoreNum, empty.blockDim);
            EXPECT_EQ(data.rowsPerTailCore, 2U);
            EXPECT_EQ(data.tailCoreStartIndex, 0U);
            EXPECT_GT(data.rowsPerLoop, 0U);
            EXPECT_EQ(data.rowsPerCore % 8, 0U);
            auto nonEmpty = RunShapeTiling({{2, 16}, {2, 16}}, {{16}, {16}}, {{2, 1}, {2, 1}}, dx, dg, 0, "RmsNorm", 56,
                                           253952, soc);
            EXPECT_EQ(nonEmpty.status, ge::GRAPH_SUCCESS);
        }
        EXPECT_NE(RunShapeTiling({{2, 0}, {2, 0}}, {{0}, {0}}, {{2, 1}, {2, 1}}, dx, dg, 0, "RmsNorm", 56, 253952,
                                 "Ascend910B", "2201")
                      .status,
                  ge::GRAPH_SUCCESS);
        EXPECT_NE(RunTiling(2, 0, dx, dg, 0, "GemmaRmsNorm").status, ge::GRAPH_SUCCESS);
    }
}

TEST(RmsNormTemplatesTiling, WorkspaceOnlyForSplitAR)
{
    const std::array<std::pair<int64_t, int64_t>, 5> shapes = {{{0, 64}, {7, 0}, {32769, 3}, {64, 256}, {16, 1048579}}};
    const std::array<uint64_t, 5> keys = {{optiling::RMSNORM_REGBASE_REDUCE_EMPTY,
                                           optiling::RMSNORM_REGBASE_REDUCE_EMPTY, optiling::RMSNORM_REGBASE_TRANSPOSE,
                                           optiling::RMSNORM_REGBASE_NORMAL, optiling::RMSNORM_REGBASE_SPLIT}};
    for (const auto& [dx, dg] : DTYPES) {
        for (size_t i = 0; i < shapes.size(); ++i) {
            auto result = RunTiling(shapes[i].first, shapes[i].second, dx, dg);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, keys[i]);
            EXPECT_EQ(result.workspaceCount, 1);
            EXPECT_EQ(result.workspace, 0);
        }
        auto split = RunTiling(3, 1048579, dx, dg);
        ASSERT_EQ(split.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(split.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        EXPECT_EQ(split.workspaceCount, 1);
        auto data = Decode<SplitARPacket>(split);
        EXPECT_EQ(split.workspace, split.systemWorkspace + data.rBlockNum * data.numRowAlign * sizeof(float));
        auto deterministic = RunTiling(3, 1048579, dx, dg, 3);
        ASSERT_EQ(deterministic.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(deterministic.key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_EQ(deterministic.workspaceCount, 1);
        EXPECT_EQ(deterministic.workspace, 0);
    }
}

TEST(RmsNormTemplatesTiling, GemmaWorkspaceRemainsUnchanged)
{
    for (const auto& [a, r] : {std::pair<int64_t, int64_t>{32769, 8}, {1, 1048579}}) {
        auto result = RunTiling(a, r, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "GemmaRmsNorm");
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        // Gemma 的 arch35 入口原本不申请 workspace。
        EXPECT_EQ(result.workspaceCount, 0);
        EXPECT_EQ(result.workspace, 0);
    }
}

TEST(RmsNormTemplatesTiling, ExistingFallbackAndInvalidPlatform)
{
    EXPECT_EQ(RunTiling(64, 256, ge::DT_FLOAT16, ge::DT_FLOAT16).key, optiling::RMSNORM_REGBASE_NORMAL);
    EXPECT_EQ(RunTiling(1, 20000, ge::DT_FLOAT16, ge::DT_FLOAT16).key, optiling::RMSNORM_REGBASE_SPLIT);
    EXPECT_EQ(RunTiling(1, 1048579, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "RmsNorm", 0).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(1, 1, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "RmsNorm", 64, 2048).status, ge::GRAPH_FAILED);
    for (uint64_t ubSize : {0UL, 512UL, 1024UL}) {
        EXPECT_EQ(RunTiling(1, 1, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "RmsNorm", 64, ubSize).status, ge::GRAPH_FAILED);
    }
    EXPECT_EQ(RunTiling(33, std::numeric_limits<uint32_t>::max(), ge::DT_FLOAT16, ge::DT_FLOAT16).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(32769, 8, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "GemmaRmsNorm").key,
              optiling::RMSNORM_REGBASE_NORMAL);
    EXPECT_EQ(RunTiling(1, 1048579, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "GemmaRmsNorm").key,
              optiling::RMSNORM_REGBASE_SPLIT);
    EXPECT_EQ(RunTiling(1, 0, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, "GemmaRmsNorm").status, ge::GRAPH_FAILED);
}

void ExpectRmsNormMissingShapeFailure(bool missingX)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    gert::StorageShape x = {{2, 4, 16}, {2, 4, 16}};
    gert::StorageShape rstd = {{1, 1, 1}, {1, 1, 1}};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    optiling::Tiling4RmsNormCompileInfo compileInfo;
    auto raw = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RmsNorm")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &x})
                      .OutputShapes({&x, &rstd})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)}})
                      .TilingData(raw.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    const auto* nodeInfo = context->GetComputeNodeInfo();
    ASSERT_NE(nodeInfo, nullptr);
    // Inject a missing shape after the SDK builder has created the required tensors.
    auto* shapeSlot = holder.GetContext<gert::KernelContext>()->MutableInput(missingX ? 0U :
                                                                                        nodeInfo->GetInputsNum() + 1U);
    ASSERT_NE(shapeSlot, nullptr);
    shapeSlot->Set(nullptr, nullptr);
    ASSERT_EQ(missingX ? context->GetInputShape(0) : context->GetOutputShape(1), nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
}

TEST(RmsNormTemplatesTiling, RejectsMissingXShape) { ExpectRmsNormMissingShapeFailure(true); }

TEST(RmsNormTemplatesTiling, RejectsMissingRstdShape) { ExpectRmsNormMissingShapeFailure(false); }

gert::StorageShape MakeRstdRankTestShape(size_t rank, int64_t lastDim = 1)
{
    gert::StorageShape shape;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = i + 1 == rank ? lastDim : 1;
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

TEST(RmsNormTemplatesTiling, RejectsRstdRankAboveLimit)
{
    const gert::StorageShape x = {{2, 4, 16}, {2, 4, 16}};
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201"),
                                 std::make_pair("Ascend910_93", "2201"), std::make_pair("Ascend310P", "2002")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            if (std::string(platform.first) == "Ascend310P" && (dx == ge::DT_BF16 || dx != dg)) {
                continue;
            }
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            for (size_t rank : {9U, 10U, 25U}) {
                SCOPED_TRACE(rank);
                const auto rstd = MakeRstdRankTestShape(rank);
                EXPECT_EQ(RunShapeTiling(x, x, rstd, dx, dg, 0, "RmsNorm", 64, 253952, platform.first, platform.second)
                              .status,
                          ge::GRAPH_FAILED);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, RejectsRstdRankAboveInputRank)
{
    const gert::StorageShape x = {{2, 4, 16}, {2, 4, 16}};
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201"),
                                 std::make_pair("Ascend910_93", "2201"), std::make_pair("Ascend310P", "2002")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            if (std::string(platform.first) == "Ascend310P" && (dx == ge::DT_BF16 || dx != dg)) {
                continue;
            }
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            for (size_t rank = 4; rank <= 8; ++rank) {
                SCOPED_TRACE(rank);
                for (int64_t lastDim : {1, 4}) {
                    SCOPED_TRACE(lastDim);
                    const auto rstd = MakeRstdRankTestShape(rank, lastDim);
                    EXPECT_EQ(
                        RunShapeTiling(x, x, rstd, dx, dg, 0, "RmsNorm", 64, 253952, platform.first, platform.second)
                            .status,
                        ge::GRAPH_FAILED);
                }
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, AcceptsRstdRanksWithinLimit)
{
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201"),
                                 std::make_pair("Ascend910_93", "2201"), std::make_pair("Ascend310P", "2002")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            if (std::string(platform.first) == "Ascend310P" && (dx == ge::DT_BF16 || dx != dg)) {
                continue;
            }
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            for (size_t rank = 1; rank <= 8; ++rank) {
                SCOPED_TRACE(rank);
                const auto x = MakeRstdRankTestShape(rank, 64);
                const auto rstd = MakeRstdRankTestShape(rank);
                EXPECT_EQ(RunShapeTiling(x, x, rstd, dx, dg, 0, "RmsNorm", 64, 253952, platform.first, platform.second)
                              .status,
                          ge::GRAPH_SUCCESS);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, RejectsNonemptyRstdRankBelowInputRank)
{
    const gert::StorageShape x = {{2, 3, 4}, {2, 3, 4}};
    const gert::StorageShape gamma = {{4}, {4}};
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            // Includes a scalar and the squeezed, equal-numel representation (2, 3).
            for (const gert::StorageShape& rstd :
                 {gert::StorageShape{{}, {}}, gert::StorageShape{{2}, {2}}, gert::StorageShape{{2, 3}, {2, 3}}}) {
                SCOPED_TRACE(rstd.GetStorageShape().GetDimNum());
                EXPECT_EQ(
                    RunShapeTiling(x, gamma, rstd, dx, dg, 0, "RmsNorm", 64, 253952, platform.first, platform.second)
                        .status,
                    ge::GRAPH_FAILED);
            }
            // Full-axis normalization still retains all dimensions for nonempty inputs.
            EXPECT_EQ(RunShapeTiling(x, x, {{}, {}}, dx, dg, 0, "RmsNorm", 64, 253952, platform.first, platform.second)
                          .status,
                      ge::GRAPH_FAILED);
        }
    }
}

TEST(RmsNormTemplatesTiling, RejectsNonemptyRstdDimensionMismatch)
{
    struct ShapeCase {
        gert::StorageShape x;
        gert::StorageShape gamma;
        gert::StorageShape rstd;
    };
    const ShapeCase cases[] = {
        // Each non-reduced dimension must match x, even when the supplied dimension is 1.
        {{{2, 3, 4}, {2, 3, 4}}, {{4}, {4}}, {{1, 3, 1}, {1, 3, 1}}},
        {{{2, 3, 4}, {2, 3, 4}}, {{4}, {4}}, {{2, 1, 1}, {2, 1, 1}}},
        // A reduced dimension cannot retain the corresponding non-unit x dimension.
        {{{2, 3, 4}, {2, 3, 4}}, {{4}, {4}}, {{2, 3, 4}, {2, 3, 4}}},
        // Same element count as (2, 3, 1), but the axes are wrong.
        {{{2, 3, 2}, {2, 3, 2}}, {{2}, {2}}, {{1, 3, 2}, {1, 3, 2}}},
        // Both dimensions of a multi-axis normalization must be 1.
        {{{2, 3, 4, 8}, {2, 3, 4, 8}}, {{4, 8}, {4, 8}}, {{2, 3, 4, 1}, {2, 3, 4, 1}}},
        {{{2, 3, 4, 8}, {2, 3, 4, 8}}, {{4, 8}, {4, 8}}, {{2, 3, 1, 8}, {2, 3, 1, 8}}},
        // Full-axis normalization requires all output dimensions to be 1.
        {{{2, 3, 4}, {2, 3, 4}}, {{2, 3, 4}, {2, 3, 4}}, {{2, 1, 1}, {2, 1, 1}}},
    };
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            size_t caseIndex = 0;
            for (const auto& shape : cases) {
                SCOPED_TRACE(caseIndex++);
                EXPECT_EQ(RunShapeTiling(shape.x, shape.gamma, shape.rstd, dx, dg, 0, "RmsNorm", 64, 253952,
                                         platform.first, platform.second)
                              .status,
                          ge::GRAPH_FAILED);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, AcceptsNonemptyRstdReducedShape)
{
    struct ShapeCase {
        gert::StorageShape x;
        gert::StorageShape gamma;
        gert::StorageShape rstd;
    };
    const ShapeCase cases[] = {
        {{{2, 3, 4}, {2, 3, 4}}, {{4}, {4}}, {{2, 3, 1}, {2, 3, 1}}},
        {{{2, 3, 4, 8}, {2, 3, 4, 8}}, {{4, 8}, {4, 8}}, {{2, 3, 1, 1}, {2, 3, 1, 1}}},
        {{{2, 3, 4}, {2, 3, 4}}, {{2, 3, 4}, {2, 3, 4}}, {{1, 1, 1}, {1, 1, 1}}},
        // Unit dimensions are valid in both the outer and normalized portions.
        {{{1, 3, 1, 8}, {1, 3, 1, 8}}, {{1, 8}, {1, 8}}, {{1, 3, 1, 1}, {1, 3, 1, 1}}},
        {{{3, 1, 8}, {3, 1, 8}}, {{8}, {8}}, {{3, 1, 1}, {3, 1, 1}}},
    };
    for (const auto& platform : {std::make_pair("Ascend950", "3510"), std::make_pair("Ascend910B", "2201")}) {
        SCOPED_TRACE(platform.first);
        for (const auto& [dx, dg] : DTYPES) {
            SCOPED_TRACE(dx);
            SCOPED_TRACE(dg);
            size_t caseIndex = 0;
            for (const auto& shape : cases) {
                SCOPED_TRACE(caseIndex++);
                EXPECT_EQ(RunShapeTiling(shape.x, shape.gamma, shape.rstd, dx, dg, 0, "RmsNorm", 64, 253952,
                                         platform.first, platform.second)
                              .status,
                          ge::GRAPH_SUCCESS);
            }
        }
    }
}

TEST(RmsNormTemplatesTiling, NonRegbaseRstdNumelMustEqualRows)
{
    // 非 regbase 平台（910B，NpuArch=2201）：rstdOut 元素数小于归一化行数 x.numel / gamma.numel 时，
    // GemmaRmsNorm 内核按行数写 rstd 会产生越界写（issue #7333），tiling 应失败。
    // RmsNorm 通过独立的完整输出形状校验拒绝同样的非法形态。
    auto badGemma = RunShapeTiling({{8, 128}, {8, 128}}, {{128}, {128}}, {{1, 1}, {1, 1}}, ge::DT_FLOAT16, ge::DT_FLOAT,
                                   0, "GemmaRmsNorm", 64, 253952, "Ascend910B", "2201");
    EXPECT_EQ(badGemma.status, ge::GRAPH_FAILED);

    // RmsNorm 的非归一化维必须与 x 相等，因此拒绝 (1, 1)。
    auto rmsBad = RunShapeTiling({{8, 128}, {8, 128}}, {{128}, {128}}, {{1, 1}, {1, 1}}, ge::DT_FLOAT16, ge::DT_FLOAT,
                                 0, "RmsNorm", 64, 253952, "Ascend910B", "2201");
    EXPECT_EQ(rmsBad.status, ge::GRAPH_FAILED);

    // 合法形态（rstdOut 元素数等于行数）不被新增校验误伤。
    auto goodGemma = RunShapeTiling({{8, 128}, {8, 128}}, {{128}, {128}}, {{8, 1}, {8, 1}}, ge::DT_FLOAT16,
                                    ge::DT_FLOAT, 0, "GemmaRmsNorm", 64, 253952, "Ascend910B", "2201");
    EXPECT_EQ(goodGemma.status, ge::GRAPH_SUCCESS);
}

TEST(RmsNormTemplatesTiling, RstdDimNumOutOfRangeIsRejected)
{
    // rstdOut 维度数此前缺少上限校验：x 为 8 维时传入 9 维 rstdOut（多余维为 1）可绕过逐维
    // 检查静默成功，超出文档声明的 1-8 维范围，tiling 应失败。
    // 9 维 rstdOut 的元素数等于归一化行数（8），保证失败仅来自维度数校验而非 numel 校验。
    const gert::StorageShape x = {{8, 128}, {8, 128}};
    const gert::StorageShape gamma = {{128}, {128}};
    const gert::StorageShape rstdDim9 = {{8, 1, 1, 1, 1, 1, 1, 1, 1}, {8, 1, 1, 1, 1, 1, 1, 1, 1}};
    for (const char* opType : {"RmsNorm", "GemmaRmsNorm"}) {
        EXPECT_EQ(RunShapeTiling(x, gamma, rstdDim9, ge::DT_FLOAT16, ge::DT_FLOAT, 0, opType, 64, 253952, "Ascend910B",
                                 "2201")
                      .status,
                  ge::GRAPH_FAILED);
    }
    // 合法 8 维 rstdOut 不被维度数上限误伤：x 与 rstdOut 同为 8 维，同时满足既有前置约束
    // （rstd rank ≤ x rank、非归一化前缀维相等、归约维为 1），仅验证上限校验不误伤合法边界。
    const gert::StorageShape xDim8 = {{8, 1, 1, 1, 1, 1, 1, 128}, {8, 1, 1, 1, 1, 1, 1, 128}};
    const gert::StorageShape rstdDim8 = {{8, 1, 1, 1, 1, 1, 1, 1}, {8, 1, 1, 1, 1, 1, 1, 1}};
    EXPECT_EQ(RunShapeTiling(xDim8, gamma, rstdDim8, ge::DT_FLOAT16, ge::DT_FLOAT, 0, "RmsNorm", 64, 253952,
                             "Ascend910B", "2201")
                  .status,
              ge::GRAPH_SUCCESS);
    // RmsNorm 950 regbase 空归约的 0 维标量 rstdOut 场景不受影响。
    const gert::StorageShape scalar = {{}, {}};
    for (const auto& [dx, dg] : DTYPES) {
        EXPECT_EQ(RunShapeTiling({{0}, {0}}, {{0}, {0}}, scalar, dx, dg).status, ge::GRAPH_SUCCESS);
    }
}
TEST(RmsNormTemplatesTiling, NegativeEpsilonFollowsRegbaseScope)
{
    const gert::StorageShape x = {{8, 128}, {8, 128}};
    const gert::StorageShape gamma = {{128}, {128}};
    const gert::StorageShape rstd = {{8, 1}, {8, 1}};
    struct PlatformCase {
        const char* soc;
        const char* arch;
        bool regbaseSoc;
    };
    const PlatformCase platforms[] = {
        {"Ascend950", "3510", true},     {"Ascend350", "3510", true},    {"Ascend960DT", "9201", true},
        {"Ascend960PR", "9202", true},   {"Ascend910_55", "5162", true}, {"Ascend910B", "2201", false},
        {"Ascend910_93", "2201", false}, {"KirinX90", "3003", false},    {"Kirin9030", "3113", false},
    };
    for (const auto& platform : platforms) {
        SCOPED_TRACE(platform.soc);
        for (const auto& [dx, dg] : DTYPES) {
            for (float epsilon : {-std::numeric_limits<float>::max(), -1e38f, -0.5f, -1e-6f, -1e-12f, 0.0f, 1e-6f}) {
                SCOPED_TRACE(epsilon);
                const auto result = RunShapeTiling(x, gamma, rstd, dx, dg, 0, "RmsNorm", 64, 253952, platform.soc,
                                                   platform.arch, epsilon);
                if (platform.regbaseSoc) {
                    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                    ASSERT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
                    EXPECT_FLOAT_EQ(Decode<FullLoadPacket>(result).epsilon, epsilon);
                } else {
                    EXPECT_EQ(result.status, epsilon < 0 ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS);
                }
            }
        }
    }
    // GemmaRmsNorm shares the file but retains its existing epsilon contract across regbase products.
    for (const auto& [soc, arch] : {std::pair<const char*, const char*>{"Ascend950", "3510"},
                                    std::pair<const char*, const char*>{"Ascend960DT", "9201"}}) {
        EXPECT_EQ(
            RunShapeTiling(x, gamma, rstd, ge::DT_FLOAT, ge::DT_FLOAT, 0, "GemmaRmsNorm", 64, 253952, soc, arch, -0.5f)
                .status,
            ge::GRAPH_FAILED);
    }
    for (float epsilon : {0.0f, 1e-6f}) {
        EXPECT_EQ(RunShapeTiling(x, gamma, rstd, ge::DT_FLOAT, ge::DT_FLOAT, 0, "RmsNorm", 64, 253952, "Ascend950",
                                 "3510", epsilon)
                      .status,
                  ge::GRAPH_SUCCESS);
    }
}

TEST(RmsNormTemplatesTiling, NegativeEpsilonKeepsTemplatesAndIsPassedToKernel)
{
    // 负 epsilon 不改变模板选择，并原样写入 tiling 数据，由 kernel 在根号内为负时输出 NaN。
    constexpr float epsilon = -1.0f;
    const std::array<std::pair<int64_t, int64_t>, 5> shapes = {
        {{64, 256}, {1, 20000}, {3, 1048579}, {131072, 4}, {7, 0}}};
    const std::array<uint64_t, 5> keys = {{optiling::RMSNORM_REGBASE_NORMAL, optiling::RMSNORM_REGBASE_SPLIT,
                                           optiling::RMSNORM_REGBASE_SPLIT_AR, optiling::RMSNORM_REGBASE_TRANSPOSE,
                                           optiling::RMSNORM_REGBASE_REDUCE_EMPTY}};
    for (const auto& [dx, dg] : DTYPES) {
        for (size_t i = 0; i < shapes.size(); ++i) {
            SCOPED_TRACE(::testing::Message() << "Ascend950 A=" << shapes[i].first << " R=" << shapes[i].second
                                              << " dx=" << dx << " gamma=" << dg);
            const int64_t a = shapes[i].first;
            const int64_t r = shapes[i].second;
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         253952, "Ascend950", "3510", epsilon);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, keys[i]);
            if (result.key == optiling::RMSNORM_REGBASE_NORMAL) {
                EXPECT_FLOAT_EQ(Decode<FullLoadPacket>(result).epsilon, epsilon);
            } else if (result.key == optiling::RMSNORM_REGBASE_SPLIT_AR) {
                EXPECT_FLOAT_EQ(Decode<SplitARPacket>(result).epsilon, epsilon);
            } else if (result.key == optiling::RMSNORM_REGBASE_TRANSPOSE) {
                EXPECT_FLOAT_EQ(Decode<TransPacket>(result).epsilon, epsilon);
            }
        }
        const uint64_t cachedKey = (dx == ge::DT_FLOAT16 || dx == ge::DT_BF16) ? optiling::RMSNORM_REGBASE_XFP32_CACHE :
                                                                                 optiling::RMSNORM_REGBASE_NORMAL;
        const std::array<std::pair<int64_t, int64_t>, 4> shapes960 = {{{64, 256}, {1, 20000}, {131072, 4}, {7, 0}}};
        const std::array<uint64_t, 4> keys960 = {{optiling::RMSNORM_REGBASE_NORMAL, optiling::RMSNORM_REGBASE_SPLIT,
                                                  cachedKey, optiling::RMSNORM_REGBASE_REDUCE_EMPTY}};
        for (size_t i = 0; i < shapes960.size(); ++i) {
            SCOPED_TRACE(::testing::Message() << "Ascend960DT A=" << shapes960[i].first << " R=" << shapes960[i].second
                                              << " dx=" << dx << " gamma=" << dg);
            const int64_t a = shapes960[i].first;
            const int64_t r = shapes960[i].second;
            auto result = RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, {{a, 1}, {a, 1}}, dx, dg, 0, "RmsNorm", 64,
                                         393216, "Ascend960DT", "9201", epsilon);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, keys960[i]);
            if (result.key == optiling::RMSNORM_REGBASE_NORMAL || result.key == optiling::RMSNORM_REGBASE_XFP32_CACHE) {
                EXPECT_FLOAT_EQ(Decode<FullLoadPacket>(result).epsilon, epsilon);
            }
        }
    }
}

} // namespace

// Negative: platform UB does not cover the fixed buffer requirement of the SplitD fallback, tiling fails
// and the EZ1009 report must carry units ("Available UB=... bytes does not exceed fixed buffer requirement=... bytes").
TEST_F(RmsNormTiling, rms_norm_tiling_ub_insufficient)
{
    gert::StorageShape input_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape gamma_shape = {{
                                          25600,
                                      },
                                      {
                                          25600,
                                      }};
    gert::StorageShape out_shape = {{24, 1, 25600}, {24, 1, 25600}};
    gert::StorageShape rstd_shape = {{24, 1, 1}, {24, 1, 1}};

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
    optiling::Tiling4RmsNormCompileInfo compile_info = {40, 196608, platform_ascendc::SocVersion::ASCEND910B};

    std::string op_type("RmsNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // Skip gracefully in partial CI builds where the op's tiling registration may be incomplete.
    if (tiling_func == nullptr || tiling_parse_func == nullptr) {
        GTEST_SKIP() << "tiling/parse function not registered (partial build)";
    }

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

    // Inject a minimal UB after tiling parse (parse overwrites compile info from the platform):
    // 2048 - UB_USED(1024) = 1024 bytes, which is below the fixed buffer requirement of the SplitD fallback.
    compile_info.totalUbSize = 2048;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape, &gamma_shape})
                      .OutputShapes({&out_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GetRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1009");
    EXPECT_NE(errors[0].args_map.at("reason").find(
                  "Available UB=1024 bytes does not exceed fixed buffer requirement=2560 bytes"),
              std::string::npos);
}

namespace {
const std::array<std::pair<const char*, const char*>, 2> KIRIN_RMS_PLATFORMS = {
    {{"KirinX90", "3003"}, {"Kirin9030", "3113"}}};

struct LegacySplitPacket {
    uint64_t numRow, numCol, numColAlign, blockFactor;
    uint32_t rowFactor, ubFactor, reduceMask, leftNum, lastReduceMask, lastLeftNum, rstdSize;
    uint32_t ubLoop, colBufferLength, multiNNum, isNddma;
    float epsilon, avgFactor;
};

TilingResult RunKirinShapeTiling(const std::pair<const char*, const char*>& platform, int64_t a, int64_t r,
                                 const char* opType = "RmsNorm", const gert::StorageShape* rstdOverride = nullptr,
                                 float epsilon = 1e-6f)
{
    gert::StorageShape rstd = rstdOverride == nullptr ? gert::StorageShape{{a, 1}, {a, 1}} : *rstdOverride;
    return RunShapeTiling({{a, r}, {a, r}}, {{r}, {r}}, rstd, ge::DT_FLOAT16, ge::DT_FLOAT16, 0, opType, 64, 253952,
                          platform.first, platform.second, epsilon);
}
} // namespace

TEST(RmsNormKirinTiling, KirinFullLoadAndSplitTiling)
{
    for (const auto& platform : KIRIN_RMS_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        auto full = RunKirinShapeTiling(platform, 2, 4096);
        ASSERT_EQ(full.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(full.key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_EQ(full.blockDim, 2U);
        EXPECT_EQ(full.workspaceCount, 1U);
        EXPECT_EQ(full.workspace, 0U);
        auto fullData = Decode<FullLoadPacket>(full);
        EXPECT_EQ(fullData.numRow, 2U);
        EXPECT_EQ(fullData.numCol, 4096U);
        EXPECT_EQ(fullData.numColAlign, 4096U);
        EXPECT_EQ(fullData.blockFactor, 1U);
        EXPECT_EQ(fullData.foldPoint, 2048U);
        EXPECT_EQ(fullData.ubFactor, 1U);
        EXPECT_FLOAT_EQ(fullData.epsilon, 1e-6f);
        EXPECT_FLOAT_EQ(fullData.avgFactor, 1.0f / 4096.0f);
        EXPECT_EQ(fullData.lastBlockFactor, 1U);

        auto split = RunKirinShapeTiling(platform, 1, 20000);
        ASSERT_EQ(split.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(split.key, optiling::RMSNORM_REGBASE_SPLIT);
        EXPECT_NE(split.key, optiling::RMSNORM_REGBASE_TRANSPOSE);
        EXPECT_NE(split.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        EXPECT_NE(split.key, optiling::RMSNORM_REGBASE_REDUCE_EMPTY);
        EXPECT_EQ(split.blockDim, 1U);
        EXPECT_EQ(split.workspaceCount, 1U);
        EXPECT_EQ(split.workspace, 0U);
        auto splitData = Decode<LegacySplitPacket>(split);
        EXPECT_EQ(splitData.numRow, 1U);
        EXPECT_EQ(splitData.numCol, 20000U);
        EXPECT_EQ(splitData.numColAlign, 20224U);
        EXPECT_EQ(splitData.blockFactor, 1U);
        EXPECT_EQ(splitData.rowFactor, 64U);
        EXPECT_EQ(splitData.ubFactor, 8192U);
        EXPECT_EQ(splitData.ubLoop, 2U);
        EXPECT_EQ(splitData.colBufferLength, 8192U);
        EXPECT_EQ(splitData.multiNNum, 0U);
        EXPECT_EQ(splitData.isNddma, 0U);
        EXPECT_FLOAT_EQ(splitData.epsilon, 1e-6f);
    }
}

TEST(RmsNormKirinTiling, KirinSkipsRegbaseOnlyTemplates)
{
    for (const auto& platform : KIRIN_RMS_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        auto result = RunKirinShapeTiling(platform, 1024, 64);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_NE(result.key, optiling::RMSNORM_REGBASE_TRANSPOSE);
        EXPECT_NE(result.key, optiling::RMSNORM_REGBASE_SPLIT_AR);
        EXPECT_EQ(result.blockDim, 64U);
        auto data = Decode<FullLoadPacket>(result);
        EXPECT_EQ(data.numRow, 1024U);
        EXPECT_EQ(data.numCol, 64U);
        EXPECT_EQ(data.numColAlign, 64U);
        EXPECT_EQ(data.blockFactor, 16U);
        EXPECT_EQ(data.foldPoint, 32U);
        EXPECT_EQ(data.ubFactor, 16U);
        EXPECT_EQ(data.lastBlockFactor, 16U);
    }
}

TEST(RmsNormKirinTiling, KirinGemmaRmsNormAndValidation)
{
    for (const auto& platform : KIRIN_RMS_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        auto gemma = RunKirinShapeTiling(platform, 2, 4096, "GemmaRmsNorm");
        ASSERT_EQ(gemma.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(gemma.key, optiling::RMSNORM_REGBASE_NORMAL);
        EXPECT_EQ(gemma.blockDim, 2U);
        EXPECT_EQ(gemma.workspaceCount, 0U);
        auto gemmaData = Decode<FullLoadPacket>(gemma);
        EXPECT_EQ(gemmaData.numRow, 2U);
        EXPECT_EQ(gemmaData.numCol, 4096U);
        EXPECT_EQ(gemmaData.blockFactor, 1U);
        EXPECT_EQ(gemmaData.ubFactor, 1U);

        gert::StorageShape smallRstd{{1, 1}, {1, 1}};
        auto badGemmaRstd = RunKirinShapeTiling(platform, 2, 4096, "GemmaRmsNorm", &smallRstd);
        EXPECT_EQ(badGemmaRstd.status, ge::GRAPH_FAILED);

        auto negativeEpsRms = RunKirinShapeTiling(platform, 2, 4096, "RmsNorm", nullptr, -1.0f);
        EXPECT_EQ(negativeEpsRms.status, ge::GRAPH_FAILED);
        auto negativeEpsGemma = RunKirinShapeTiling(platform, 2, 4096, "GemmaRmsNorm", nullptr, -0.5f);
        EXPECT_EQ(negativeEpsGemma.status, ge::GRAPH_FAILED);

        auto emptyInput = RunShapeTiling({{0, 128}, {0, 128}}, {{128}, {128}}, {{0, 1}, {0, 1}}, ge::DT_FLOAT16,
                                         ge::DT_FLOAT16, 0, "RmsNorm", 64, 253952, platform.first, platform.second);
        EXPECT_EQ(emptyInput.status, ge::GRAPH_FAILED);
        auto emptyInputGemma = RunShapeTiling({{0, 128}, {0, 128}}, {{128}, {128}}, {{0, 1}, {0, 1}}, ge::DT_FLOAT16,
                                              ge::DT_FLOAT16, 0, "GemmaRmsNorm", 64, 253952, platform.first,
                                              platform.second);
        EXPECT_EQ(emptyInputGemma.status, ge::GRAPH_FAILED);

        gert::StorageShape badRstd{{2, 2}, {2, 2}};
        auto invalidRstd = RunKirinShapeTiling(platform, 2, 4096, "RmsNorm", &badRstd);
        EXPECT_EQ(invalidRstd.status, ge::GRAPH_FAILED);
    }
}
