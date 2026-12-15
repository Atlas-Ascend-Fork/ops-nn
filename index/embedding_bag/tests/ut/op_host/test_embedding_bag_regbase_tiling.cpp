/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_embedding_bag_tiling.cpp
 * \brief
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
#include "platform/platform_infos_def.h"
#include "../../../op_host/embedding_bag_regbase_tiling.h"
#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include <cstdarg>
#include <cstdio>

using namespace std;
using namespace ge;

class EmbeddingBagRegbaseTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingBagRegbaseTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingBagRegbaseTiling TearDown" << std::endl; }
};

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_0)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape input_1 = {{1024}, {1024}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 100);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_1)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape input_1 = {{1024, 2}, {1024, 2}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 200);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_3)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 40960}, {1024, 40960}};
    gert::StorageShape input_1 = {{1024, 200}, {1024, 200}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 200);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_300)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    // embeddingDim=64, weightTypeSize=4(float) -> 64*4=256 <= 256
    gert::StorageShape input_0 = {{1024, 64}, {1024, 64}};
    gert::StorageShape input_1 = {{512}, {512}};             // indices
    gert::StorageShape input_2 = {{32}, {32}};               // offsets
    gert::StorageShape output_shape0 = {{32, 64}, {32, 64}}; // [num_bags, embedding_dim]
    gert::StorageShape output_shape1 = {{512}, {512}};       // offset2bag
    gert::StorageShape output_shape2 = {{32}, {32}};         // bag_size
    gert::StorageShape output_shape3 = {{32, 64}, {32, 64}}; // max_indices

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("max")}, // 使用MAX模式
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)  // weight: float
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  // indices: int32
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  //
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND) // y: float
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // offset2bag: int32
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // bag_size: int32
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // max_indices: int32
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 300);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_301)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;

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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    // embedding_dim=64, vocab_size=67108864 (64 * 67108864 = 4294967296 > UINT32_MAX=4294967295)
    gert::StorageShape input_0 = {{67108864, 64}, {67108864, 64}};
    gert::StorageShape input_1 = {{512}, {512}};
    gert::StorageShape input_2 = {{32}, {32}};
    gert::StorageShape output_shape0 = {{32, 64}, {32, 64}};
    gert::StorageShape output_shape1 = {{512}, {512}};
    gert::StorageShape output_shape2 = {{32}, {32}};
    gert::StorageShape output_shape3 = {{32, 64}, {32, 64}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("max")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)  // weight: float
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  // indices: int32
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  // offsets: int32
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND) // y: float
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // offset2bag: int32
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // bag_size: int32
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // max_indices: int32
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 301);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_302)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;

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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape input_0 = {{1024, 64}, {1024, 64}}; // 小vocab_size
    gert::StorageShape input_1 = {{512}, {512}};           // indices
    gert::StorageShape input_2 = {{32}, {32}};             // offsets
    gert::StorageShape output_shape0 = {{32, 64}, {32, 64}};
    gert::StorageShape output_shape1 = {{512}, {512}};
    gert::StorageShape output_shape2 = {{32}, {32}};
    gert::StorageShape output_shape3 = {{32, 64}, {32, 64}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("max")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)  // weight: float
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  // indices: int32
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)  // offsets: int64
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND) // y: float
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // offset2bag: int32
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // bag_size: int32
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND) // max_indices: int32
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 302);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_303)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;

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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape input_0 = {{67108864, 64}, {67108864, 64}};
    gert::StorageShape input_1 = {{512}, {512}};
    gert::StorageShape input_2 = {{32}, {32}};
    gert::StorageShape output_shape0 = {{32, 64}, {32, 64}};
    gert::StorageShape output_shape1 = {{512}, {512}};
    gert::StorageShape output_shape2 = {{32}, {32}};
    gert::StorageShape output_shape3 = {{32, 64}, {32, 64}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("max")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 303);
}

TEST_F(EmbeddingBagRegbaseTiling, optional_offsets_preserves_sample_weights_and_dtype)
{
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64}) {
        gert::StorageShape weight = {{10, 4}, {10, 4}};
        gert::StorageShape indices = {{2, 3}, {2, 3}};
        gert::StorageShape sampleWeights = {{2, 3}, {2, 3}};
        gert::StorageShape output = {{2, 4}, {2, 4}};
        gert::StorageShape offset2bag = {{6}, {6}};
        gert::StorageShape bagSize = {{2}, {2}};
        gert::StorageShape maxIndices = {{0}, {0}};
        optiling::EmbeddingBagCompileInfo compileInfo;
        fe::PlatFormInfos platformInfo;
        platformInfo.Init();
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(8);
        auto holder = gert::TilingContextFaker()
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 0, 1})
                          .InputShapes({&weight, &indices, &sampleWeights})
                          .OutputShapes({&output, &offset2bag, &bagSize, &maxIndices})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(&platformInfo)
                          .TilingData(tilingData.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                      {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                      {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                      {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                          .Build();
        auto context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        optiling::EmbeddingBagRegBaseTiling tiling(context);
        ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.offsetsType_, dtype);
        EXPECT_EQ(tiling.promoteTypeSize_, ge::GetSizeByDataType(dtype));
        EXPECT_EQ(tiling.numBags_, 2);
        EXPECT_EQ(tiling.indiceSize_, 3);
        EXPECT_EQ(tiling.isNeedSampleWeight_, 1);
        EXPECT_EQ(tiling.sampleWeightNum_, 6);
        EXPECT_FALSE(tiling.inclueLastOfst_);
    }
}

namespace {
uint64_t RunEmbeddingBagRegbaseTiling(
    gert::StorageShape& weight, gert::StorageShape& indices, gert::StorageShape& offsets, gert::StorageShape& output,
    gert::StorageShape& offset2bag, gert::StorageShape& bagSize, gert::StorageShape& maxIndices,
    ge::DataType indicesDtype, ge::DataType offsetsDtype, gert::StorageShape* perSampleWeights = nullptr,
    const char* mode = "max", ge::graphStatus* status = nullptr, ge::DataType weightDtype = ge::DT_FLOAT,
    ge::DataType perSampleWeightsDtype = ge::DT_FLOAT, ge::DataType yDtype = ge::DT_FLOAT)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag");
    EXPECT_NE(opImpl, nullptr);
    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                        "Intrinsic_fix_pipe_l0c2out": false,
                                                        "Intrinsic_data_move_l12ub": true,
                                                        "Intrinsic_data_move_l0c2ub": true,
                                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                                        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                        "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    EXPECT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    EXPECT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::TilingContextFaker faker;
    faker.NodeIoNum(perSampleWeights == nullptr ? 3 : 4, 4)
        .IrInstanceNum(perSampleWeights == nullptr ? std::vector<uint32_t>{1, 1, 1} : std::vector<uint32_t>{1, 1, 1, 1})
        .InputShapes(perSampleWeights == nullptr ?
                         std::vector<gert::StorageShape*>{&weight, &indices, &offsets} :
                         std::vector<gert::StorageShape*>{&weight, &indices, &offsets, perSampleWeights})
        .OutputShapes({&output, &offset2bag, &bagSize, &maxIndices})
        .CompileInfo(&compile_info)
        .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>(mode)},
                    {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, weightDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, offsetsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (perSampleWeights != nullptr) {
        faker.NodeInputTd(3, perSampleWeightsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    auto tilingStatus = opImpl->tiling(tiling_context);
    if (status != nullptr) {
        *status = tilingStatus;
    } else {
        EXPECT_EQ(tilingStatus, ge::GRAPH_SUCCESS);
    }
    return tiling_context->GetTilingKey();
}
} // namespace

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_301_large_nbags)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{67108864}, {67108864}};
    gert::StorageShape offsets = {{67108864}, {67108864}};
    gert::StorageShape output = {{67108864, 64}, {67108864, 64}};
    gert::StorageShape offset2bag = {{67108864}, {67108864}};
    gert::StorageShape bagSize = {{67108864}, {67108864}};
    gert::StorageShape maxIndices = {{67108864, 64}, {67108864, 64}};
    EXPECT_EQ(RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices,
                                           ge::DT_INT32, ge::DT_INT32),
              301);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_300_large_nbags_boundary)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{67108863}, {67108863}};
    gert::StorageShape offsets = {{67108863}, {67108863}};
    gert::StorageShape output = {{67108863, 64}, {67108863, 64}};
    gert::StorageShape offset2bag = {{67108863}, {67108863}};
    gert::StorageShape bagSize = {{67108863}, {67108863}};
    gert::StorageShape maxIndices = {{67108863, 64}, {67108863, 64}};
    EXPECT_EQ(RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices,
                                           ge::DT_INT32, ge::DT_INT32),
              300);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_simt_401_large_indices_numel)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{33554432, 128}, {33554432, 128}};
    gert::StorageShape offsets = {{1}, {1}};
    gert::StorageShape output = {{33554432, 64}, {33554432, 64}};
    gert::StorageShape offset2bag = {{33554432, 128}, {33554432, 128}};
    gert::StorageShape bagSize = {{33554432}, {33554432}};
    gert::StorageShape maxIndices = {{33554432, 64}, {33554432, 64}};
    EXPECT_EQ(RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices,
                                           ge::DT_INT32, ge::DT_INT32),
              401);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_empty)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{32}, {32}};
    gert::StorageShape perSampleWeights = {{0}, {0}};
    gert::StorageShape output = {{32, 64}, {32, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{32}, {32}};
    gert::StorageShape maxIndices = {{0}, {0}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, &perSampleWeights, "sum", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_size_mismatch)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{32}, {32}};
    gert::StorageShape perSampleWeights = {{100}, {100}};
    gert::StorageShape output = {{32, 64}, {32, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{32}, {32}};
    gert::StorageShape maxIndices = {{0}, {0}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, &perSampleWeights, "sum", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_size_match)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{32}, {32}};
    gert::StorageShape perSampleWeights = {{512}, {512}};
    gert::StorageShape output = {{32, 64}, {32, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{32}, {32}};
    gert::StorageShape maxIndices = {{0}, {0}};
    EXPECT_EQ(RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices,
                                           ge::DT_INT32, ge::DT_INT32, &perSampleWeights, "sum"),
              300);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_empty_with_empty_indices)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{0}, {0}};
    gert::StorageShape offsets = {{0}, {0}};
    gert::StorageShape perSampleWeights = {{0}, {0}};
    gert::StorageShape output = {{0, 64}, {0, 64}};
    gert::StorageShape offset2bag = {{0}, {0}};
    gert::StorageShape bagSize = {{0}, {0}};
    gert::StorageShape maxIndices = {{0}, {0}};
    EXPECT_EQ(RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices,
                                           ge::DT_INT32, ge::DT_INT32, &perSampleWeights, "sum"),
              300);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_indices_zero_dim)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{}, {}};
    gert::StorageShape offsets = {{2}, {2}};
    gert::StorageShape output = {{2, 64}, {2, 64}};
    gert::StorageShape offset2bag = {{1}, {1}};
    gert::StorageShape bagSize = {{2}, {2}};
    gert::StorageShape maxIndices = {{2, 64}, {2, 64}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, nullptr, "max", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_indices_three_dim)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{4, 8, 2}, {4, 8, 2}};
    gert::StorageShape offsets = {{4}, {4}};
    gert::StorageShape output = {{4, 64}, {4, 64}};
    gert::StorageShape offset2bag = {{64}, {64}};
    gert::StorageShape bagSize = {{4}, {4}};
    gert::StorageShape maxIndices = {{4, 64}, {4, 64}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, nullptr, "max", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_offsets_two_dim)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{2, 4}, {2, 4}};
    gert::StorageShape output = {{8, 64}, {8, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{8}, {8}};
    gert::StorageShape maxIndices = {{8, 64}, {8, 64}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, nullptr, "max", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_three_dim)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{32}, {32}};
    gert::StorageShape offsets = {{4}, {4}};
    gert::StorageShape perSampleWeights = {{2, 4, 4}, {2, 4, 4}};
    gert::StorageShape output = {{4, 64}, {4, 64}};
    gert::StorageShape offset2bag = {{32}, {32}};
    gert::StorageShape bagSize = {{4}, {4}};
    gert::StorageShape maxIndices = {{0}, {0}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, &perSampleWeights, "sum", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_per_sample_weights_dtype_mismatch)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{32}, {32}};
    gert::StorageShape offsets = {{4}, {4}};
    gert::StorageShape perSampleWeights = {{32}, {32}};
    gert::StorageShape output = {{4, 64}, {4, 64}};
    gert::StorageShape offset2bag = {{32}, {32}};
    gert::StorageShape bagSize = {{4}, {4}};
    gert::StorageShape maxIndices = {{0}, {0}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, &perSampleWeights, "sum", &status, ge::DT_FLOAT, ge::DT_FLOAT16);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_y_dtype_mismatch)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{32}, {32}};
    gert::StorageShape output = {{32, 64}, {32, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{32}, {32}};
    gert::StorageShape maxIndices = {{32, 64}, {32, 64}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, nullptr, "max", &status, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_mode_invalid)
{
    gert::StorageShape weight = {{1024, 64}, {1024, 64}};
    gert::StorageShape indices = {{512}, {512}};
    gert::StorageShape offsets = {{32}, {32}};
    gert::StorageShape output = {{32, 64}, {32, 64}};
    gert::StorageShape offset2bag = {{512}, {512}};
    gert::StorageShape bagSize = {{32}, {32}};
    gert::StorageShape maxIndices = {{32, 64}, {32, 64}};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    RunEmbeddingBagRegbaseTiling(weight, indices, offsets, output, offset2bag, bagSize, maxIndices, ge::DT_INT32,
                                 ge::DT_INT32, nullptr, "avg", &status);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
}

namespace errmsg_capture {
struct ReportedError {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::string message;
};

inline bool& Enabled()
{
    static bool enabled = false;
    return enabled;
}

inline std::vector<ReportedError>& Store()
{
    static std::vector<ReportedError> store;
    return store;
}
} // namespace errmsg_capture

// Test-side definitions that take precedence over the weak liberror_manager symbols. While a capture is enabled,
// every report is recorded with its error code, keys, values and message, so assertions do not depend on the
// toolkit error registry. Otherwise the report is passed to the real implementation unchanged.
namespace error_message {
__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    if (!errmsg_capture::Enabled()) {
        std::map<std::string, std::string> argsMap;
        for (size_t i = 0; i < key.size() && i < value.size(); ++i) {
            argsMap.emplace(key[i] != nullptr ? key[i] : "", value[i] != nullptr ? value[i] : "");
        }
        return ErrorManager::GetInstance().ReportErrMessage(error_code != nullptr ? error_code : "", argsMap);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    for (const char* k : key) {
        error.keys.emplace_back(k != nullptr ? k : "");
    }
    for (const char* v : value) {
        error.values.emplace_back(v != nullptr ? v : "");
    }
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}

__attribute__((weak)) int32_t ReportInnerErrMsg(const char* file_name, const char* func, uint32_t line,
                                                const char* error_code, const char* format, ...)
{
    char message[2048] = {0};
    va_list args;
    va_start(args, format);
    (void)vsnprintf(message, sizeof(message), format != nullptr ? format : "", args);
    va_end(args);
    if (!errmsg_capture::Enabled()) {
        (void)func;
        (void)line;
        return ErrorManager::GetInstance().ReportInterErrMessage(error_code != nullptr ? error_code : "", message);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    error.message = message;
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}
} // namespace error_message

namespace errmsg_test {
class CaptureGuard {
public:
    CaptureGuard()
    {
        errmsg_capture::Store().clear();
        errmsg_capture::Enabled() = true;
    }

    ~CaptureGuard()
    {
        errmsg_capture::Enabled() = false;
        errmsg_capture::Store().clear();
    }
};

inline void StopCapture()
{
    errmsg_capture::Enabled() = false;
    errmsg_capture::Store().clear();
}

inline std::string Describe(const errmsg_capture::ReportedError& report)
{
    std::string text = report.code;
    for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
        text += " " + report.keys[i] + "=" + report.values[i];
    }
    return text + " " + report.message;
}

inline void ExpectReport(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs = {},
                         const std::vector<std::string>& expectedPhrases = {})
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error report was captured";
    std::string captured;
    for (const auto& report : reports) {
        if (report.code == expectedCode) {
            bool matched = true;
            for (const auto& expected : expectedArgs) {
                bool found = false;
                for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
                    if (report.keys[i] == expected.first) {
                        found = true;
                        if (report.values[i] != expected.second) {
                            matched = false;
                        }
                    }
                }
                if (!found) {
                    matched = false;
                }
            }
            for (const auto& phrase : expectedPhrases) {
                if (report.message.find(phrase) == std::string::npos) {
                    matched = false;
                }
            }
            if (matched) {
                return;
            }
        }
        captured += "[" + Describe(report) + "]";
    }
    FAIL() << "error " << expectedCode << " with the expected arguments was not reported, captured: " << captured;
}
} // namespace errmsg_test

TEST_F(EmbeddingBagRegbaseTiling, errmsg_offsets_required_for_1d_indices_reports_ez0037)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape input_1 = {{1024}, {1024}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, nullptr})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_context->GetOptionalInputShape(2), nullptr);
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "offsets"}});
}

TEST_F(EmbeddingBagRegbaseTiling, errmsg_missing_padding_idx_attr_reports_ez0037)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape input_1 = {{1024}, {1024}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "padding_idx"}});
}

TEST_F(EmbeddingBagRegbaseTiling, get_shape_attrs_missing_weight_shape_failed)
{
    gert::StorageShape weight = {{10, 4}, {10, 4}};
    gert::StorageShape indices = {{2, 3}, {2, 3}};
    gert::StorageShape sampleWeights = {{2, 3}, {2, 3}};
    optiling::EmbeddingBagCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(8);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .OutputShapes({&indices, &indices, &indices, &indices})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = reinterpret_cast<gert::KernelContext*>(context);
    ASSERT_NE(kernelContext->MutableInput(0), nullptr);
    kernelContext->MutableInput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    optiling::EmbeddingBagRegBaseTiling tiling(context);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, get_shape_attrs_missing_indices_shape_failed)
{
    gert::StorageShape weight = {{10, 4}, {10, 4}};
    gert::StorageShape indices = {{2, 3}, {2, 3}};
    gert::StorageShape sampleWeights = {{2, 3}, {2, 3}};
    optiling::EmbeddingBagCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(8);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .OutputShapes({&weight, &weight, &weight, &weight})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = reinterpret_cast<gert::KernelContext*>(context);
    ASSERT_NE(kernelContext->MutableInput(1), nullptr);
    kernelContext->MutableInput(1)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(1), nullptr);
    optiling::EmbeddingBagRegBaseTiling tiling(context);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, get_shape_attrs_missing_include_last_offset_failed)
{
    gert::StorageShape weight = {{10, 4}, {10, 4}};
    gert::StorageShape indices = {{2, 3}, {2, 3}};
    gert::StorageShape sampleWeights = {{2, 3}, {2, 3}};
    optiling::EmbeddingBagCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(8);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .OutputShapes({&weight, &weight, &weight, &weight})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::EmbeddingBagRegBaseTiling tiling(context);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(EmbeddingBagRegbaseTiling, embedding_bag_regbase_tiling_core_num_zero_failed)
{
    std::string op_type("EmbeddingBag");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 0}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct EmbeddingBagCompileInfo {
        int32_t totalCoreNum = 0;
        int64_t sysWorkspaceSize = 0;
        int64_t ubSizePlatForm = 0;
        bool isRegBase = true;
    } compile_info;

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

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape input_1 = {{1024}, {1024}};
    gert::StorageShape input_2 = {{1024}, {1024}};
    gert::StorageShape output_shape0 = {{1024, 4096}, {1024, 4096}};
    gert::StorageShape output_shape1 = {{1024}, {1024}};
    gert::StorageShape output_shape2 = {{1024}, {1024}};
    gert::StorageShape output_shape3 = {{1024}, {1024}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_0, &input_1, &input_2})
                      .OutputShapes({&output_shape0, &output_shape1, &output_shape2, &output_shape3})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
