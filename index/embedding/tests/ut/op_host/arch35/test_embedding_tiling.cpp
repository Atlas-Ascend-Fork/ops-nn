/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_embedding_tiling.cpp
 * \brief
 */
#include <iostream>
#include <vector>
#include <fstream>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "../../../../op_host/arch35/embedding_tiling_simt.h"
#include "../../../../op_host/arch35/embedding_no_contiguous_tiling.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "runtime/context_extend.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include <nlohmann/json.hpp>

using namespace std;
using namespace ge;

class EmbeddingTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingTiling TearDown" << std::endl; }
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int64_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
        memcpy_s(&tmp, sizeof(tmp), data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    string result;
    const int64_t* data = reinterpret_cast<const int64_t*>(tiling_data->GetData());
    size_t len = tiling_data->GetDataSize() / sizeof(int64_t);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }

    return result;
}

TEST_F(EmbeddingTiling, embedding_simt_tiling_1)
{
    gert::StorageShape params_shape = {{7, 8}, {7, 8}};
    gert::StorageShape indices_shape = {{450}, {450}};
    gert::StorageShape y_shape = {{450, 8}, {450, 8}};
    ge::DataType params_dtype = ge::DT_FLOAT;
    ge::DataType indices_dtype = ge::DT_INT32;
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
    ASSERT_EQ(tiling_key, 2000000008);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    EXPECT_EQ(tiling_data_result, "30073159695 549755813892 8 ");
}

TEST_F(EmbeddingTiling, embedding_simt_tiling_2)
{
    gert::StorageShape params_shape = {{2, 18}, {2, 18}};
    gert::StorageShape indices_shape = {{130}, {130}};
    gert::StorageShape y_shape = {{130, 8}, {130, 8}};
    ge::DataType params_dtype = ge::DT_INT8;
    ge::DataType indices_dtype = ge::DT_INT64;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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
    optiling::EmbeddingCompileInfo compile_info;

    std::string op_type("Embedding");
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
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
    ASSERT_EQ(tiling_key, 2000000002);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    EXPECT_EQ(tiling_data_result, "8598323210 549755813897 18 ");
}

TEST_F(EmbeddingTiling, embedding_simt_tiling_3)
{
    gert::StorageShape params_shape = {{11, 69}, {11, 69}};
    gert::StorageShape indices_shape = {{800}, {800}};
    gert::StorageShape y_shape = {{800, 69}, {800, 69}};
    ge::DataType params_dtype = ge::DT_FLOAT;
    ge::DataType indices_dtype = ge::DT_INT32;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
    ASSERT_EQ(tiling_key, 2000000004);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    EXPECT_EQ(tiling_data_result, "47311749174 4398046511173 928 ");
}

TEST_F(EmbeddingTiling, embedding_simt_tiling_4)
{
    gert::StorageShape params_shape = {{12, 69}, {12, 69}};
    gert::StorageShape indices_shape = {{780}, {780}};
    gert::StorageShape y_shape = {{780, 69}, {780, 69}};
    ge::DataType params_dtype = ge::DT_INT8;
    ge::DataType indices_dtype = ge::DT_INT32;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
    ASSERT_EQ(tiling_key, 2000000001);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    EXPECT_EQ(tiling_data_result, "51606716469 4398046511173 572 ");
}

TEST_F(EmbeddingTiling, embedding_simt_tiling_5)
{
    gert::StorageShape params_shape = {{2163, 164},
                                       {
                                           3547320,
                                       }};
    gert::StorageShape indices_shape = {{160, 400},
                                        {
                                            80000,
                                        }};
    gert::Stride xStride_({1640, 1});
    gert::Stride indicesStride_({500, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_INT8, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{160, 400, 164}, {160, 400, 164}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // compile info
    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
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
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 101);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    EXPECT_EQ(tiling_data_result, "2048 10496000 2163 164 400 1640 1 500 1 64 165888 45056 ");
}

struct EmbeddingOffsetCase {
    ge::DataType dtype;
    int64_t offset;
    int64_t expectedWidth;
};

class EmbeddingOffsetTiling : public EmbeddingTiling, public testing::WithParamInterface<EmbeddingOffsetCase> {};

TEST_P(EmbeddingOffsetTiling, simt_view_offset)
{
    const auto& testCase = GetParam();
    // The view is contiguous, but its shape differs from the backing storage.
    gert::StorageShape xShape = {{7, 8}, {8, 16}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape yShape = {{3, 8}, {3, 8}};
    gert::TensorV2 xTensor(xShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                           gert::TensorPlacement::kOnHost, testCase.dtype, nullptr, nullptr, gert::Stride({8, 1}),
                           testCase.offset);
    gert::TensorV2 indicesTensor(indicesShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr);

    const string compileInfoString = R"({"hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1", "CORE_NUM": 64,
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072
    }})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    optiling::EmbeddingCompileInfo compileInfo = {64, 196608};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Embedding")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputTensors(std::vector<gert::TensorV2*>{&xTensor, &indicesTensor})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, testCase.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    auto* nodeInfo = context->GetComputeNodeInfo();
    ASSERT_NE(nodeInfo, nullptr);
    // InputTensors supplies the TensorV2 objects; set their descriptor types explicitly.
    nodeInfo->MutableInputTdInfo(0)->SetDataType(testCase.dtype);
    nodeInfo->MutableInputTdInfo(1)->SetDataType(ge::DT_INT32);
    ASSERT_TRUE(context->InputIsView(0));
    ASSERT_EQ(context->GetInputOffset(0), testCase.offset);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Embedding");
    ASSERT_NE(impl, nullptr);
    if (testCase.offset < 0) {
        EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), 2000000000UL + testCase.expectedWidth);
    struct {
        int16_t needCoreNum;
        int16_t threadNum;
        int32_t gatherDimSize;
        int32_t innerSize;
        int32_t perCoreElements;
        int32_t lastCoreElements;
    } result{};
    ASSERT_GE(context->GetRawTilingData()->GetDataSize(), sizeof(result));
    ASSERT_EQ(memcpy_s(&result, sizeof(result), context->GetRawTilingData()->GetData(), sizeof(result)), EOK);
    EXPECT_EQ(result.gatherDimSize, 7);
    const auto expectedInnerSize = 8 * ge::GetSizeByDataType(testCase.dtype) / testCase.expectedWidth;
    EXPECT_EQ(result.innerSize, expectedInnerSize);
    EXPECT_EQ((result.needCoreNum - 1) * result.perCoreElements + result.lastCoreElements, 3 * expectedInnerSize);
}

INSTANTIATE_TEST_SUITE_P(
    ViewOffsets, EmbeddingOffsetTiling,
    testing::Values(EmbeddingOffsetCase{ge::DT_INT8, 0, 8}, EmbeddingOffsetCase{ge::DT_INT8, 8, 8},
                    EmbeddingOffsetCase{ge::DT_INT8, 4, 4}, EmbeddingOffsetCase{ge::DT_INT8, 2, 2},
                    EmbeddingOffsetCase{ge::DT_INT8, 1, 1}, EmbeddingOffsetCase{ge::DT_FLOAT16, 4, 8},
                    EmbeddingOffsetCase{ge::DT_FLOAT16, 2, 4}, EmbeddingOffsetCase{ge::DT_FLOAT16, 1, 2},
                    EmbeddingOffsetCase{ge::DT_FLOAT, 1, 4}, EmbeddingOffsetCase{ge::DT_FLOAT, 2, 8},
                    EmbeddingOffsetCase{ge::DT_FLOAT16, -1, 2}));

// ==================== embedding_tiling_simt.cpp OP_LOGE_FOR Error Branches ====================
// 以下用例使用 InputShapes（连续tensor），触发 EmbeddingTilingBase（priority=1）的 OP_LOGE_FOR 分支

// EmbeddingTilingBase::GetXInfoAndCheck - OP_LOGE_FOR_INVALID_DTYPE for x (line 132)
TEST_F(EmbeddingTiling, simt_invalid_x_dtype)
{
    gert::StorageShape params_shape = {{7, 8}, {7, 8}};
    gert::StorageShape indices_shape = {{450}, {450}};
    gert::StorageShape y_shape = {{450, 8}, {450, 8}};
    ge::DataType params_dtype = ge::DT_STRING;
    ge::DataType indices_dtype = ge::DT_INT32;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
}

// EmbeddingTilingBase::GetIndicesInfoAndCheck - OP_LOGE_FOR_INVALID_DTYPE for indices (line 148)
TEST_F(EmbeddingTiling, simt_invalid_indices_dtype)
{
    gert::StorageShape params_shape = {{7, 8}, {7, 8}};
    gert::StorageShape indices_shape = {{450}, {450}};
    gert::StorageShape y_shape = {{450, 8}, {450, 8}};
    ge::DataType params_dtype = ge::DT_FLOAT;
    ge::DataType indices_dtype = ge::DT_FLOAT;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::EmbeddingCompileInfo compile_info;
    std::string op_type("Embedding");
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
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&params_shape, &indices_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
}
// ==================== embedding_no_contiguous_tiling.cpp OP_LOGE_FOR Error Branches ====================
// 以下用例使用 InputTensors（非连续stride），触发 EmbeddingNoContiguousTiling（priority=0）的 OP_LOGE_FOR 分支

// EmbeddingNoContiguousTiling::CheckInAndOutDtype - OP_LOGE_FOR_INVALID_DTYPE for x (line 144)
TEST_F(EmbeddingTiling, no_contiguous_invalid_x_dtype)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_STRING, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 50, 2048}, {10, 50, 2048}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_STRING, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckInAndOutDtype - OP_LOGE_FOR_INVALID_DTYPE for indices (line 154)
TEST_F(EmbeddingTiling, no_contiguous_invalid_indices_dtype)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 50, 2048}, {10, 50, 2048}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckInAndOutDtype - OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON for x/y (line 165)
TEST_F(EmbeddingTiling, no_contiguous_y_dtype_mismatch)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 50, 2048}, {10, 50, 2048}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckOutShape - OP_LOGE_FOR_INVALID_SHAPEDIM for y (line 186)
TEST_F(EmbeddingTiling, no_contiguous_invalid_y_shapedim)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 50},
                                                      {
                                                          500,
                                                      }});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckOutShape - OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON for indices/y dim0 (line 204)
TEST_F(EmbeddingTiling, no_contiguous_indices_y_dim0_mismatch)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{20, 50, 2048}, {20, 50, 2048}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckOutShape - OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON for indices/y dim1 (line 212)
TEST_F(EmbeddingTiling, no_contiguous_indices_y_dim1_mismatch)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 30, 2048}, {10, 30, 2048}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// EmbeddingNoContiguousTiling::CheckOutShape - OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON for y dim2 vs x dim1 (line
// 220)
TEST_F(EmbeddingTiling, no_contiguous_y_dim2_x_dim1_mismatch)
{
    gert::StorageShape params_shape = {{100, 2048},
                                       {
                                           204800,
                                       }};
    gert::StorageShape indices_shape = {{10, 50},
                                        {
                                            500,
                                        }};
    gert::Stride xStride_({4096, 1});
    gert::Stride indicesStride_({100, 1});

    gert::TensorV2 params_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr, nullptr, xStride_, 0);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr, indicesStride_, 0);

    std::vector<gert::StorageShape> output_shapes(1, {{10, 50, 100}, {10, 50, 100}});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    std::string op_type("Embedding");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&params_tensor, &indices_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .IrInstanceNum({1, 1}, {1})
                      .OutputShapes(output_shapes_ref)
                      .InputTensors(inputTensors)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// ==================== embedding_no_contiguous_tiling.cpp 正向用例 ====================
// 以下用例使用 InputTensors（非连续stride），触发 EmbeddingNoContiguousTiling（priority=0）的 DoOpTiling 成功路径
struct NoContiguousTilingCase {
    ge::DataType xDtype;
    ge::DataType indicesDtype;
    gert::StorageShape xShape;
    gert::Stride xStride;
    gert::StorageShape indicesShape;
    gert::Stride indicesStride;
    gert::StorageShape yShape;
    uint64_t expectedTilingKey;
    uint64_t expectedBlockDim;
    const char* expectedTilingData;
    // PCIe through 场景：ops::IsPcieThrough 返回 true，走 SIMD 切分，按以下三个期望值校验
    bool pcieThrough = false;
    int64_t expectedBlockFactor = 0;
    int64_t expectedTailBlockFactor = 0;
    int64_t expectedMaxElement = 0;
};

class EmbeddingNoContiguousPositiveTiling : public EmbeddingTiling,
                                            public testing::WithParamInterface<NoContiguousTilingCase> {};

TEST_P(EmbeddingNoContiguousPositiveTiling, no_contiguous_tiling)
{
    const auto& testCase = GetParam();
    gert::TensorV2 xTensor(testCase.xShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                           gert::TensorPlacement::kOnHost, testCase.xDtype, nullptr, nullptr, testCase.xStride, 0);
    gert::TensorV2 indicesTensor(testCase.indicesShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, testCase.indicesDtype, nullptr, nullptr,
                                 testCase.indicesStride, 0);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    optiling::EmbeddingCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("Embedding");
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(impl, nullptr);
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(impl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(tilingData, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&xTensor, &indicesTensor};
    std::vector<gert::StorageShape> outputShapes(1, testCase.yShape);
    std::vector<void*> outputShapesRef(1, &outputShapes[0]);
    gert::TilingContextFaker tilingContextFaker;
    tilingContextFaker.SetOpType(opType)
        .NodeIoNum(2, 1)
        .IrInstanceNum({1, 1}, {1})
        .OutputShapes(outputShapesRef)
        .InputTensors(inputTensors)
        .NodeInputTd(0, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, testCase.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, testCase.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()));
    if (testCase.pcieThrough) {
        tilingContextFaker.SetPcieThroughFlag(true);
    }
    auto holder = tilingContextFaker.Build();

    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // InputTensors supplies the TensorV2 objects; set their descriptor types explicitly.
    auto* nodeInfo = tilingContext->GetComputeNodeInfo();
    ASSERT_NE(nodeInfo, nullptr);
    nodeInfo->MutableInputTdInfo(0)->SetDataType(testCase.xDtype);
    nodeInfo->MutableInputTdInfo(1)->SetDataType(testCase.indicesDtype);

    EXPECT_EQ(impl->tiling(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), testCase.expectedTilingKey);
    EXPECT_EQ(tilingContext->GetBlockDim(), testCase.expectedBlockDim);
    if (!testCase.pcieThrough) {
        EXPECT_EQ(TilingData2Str(tilingContext->GetRawTilingData()), testCase.expectedTilingData);
    } else {
        // 字段顺序与 EmbeddingNoContiguousSimdTilingData 保持一致
        struct {
            int16_t needCoreNum;
            int32_t indiceFactor;
            int32_t dtypeSize;
            int64_t gatherDimSize;
            int64_t gatherSize;
            int64_t innerSize;
            int64_t indicesDim1Size;
            int64_t xDim0Stride;
            int64_t xDim1Stride;
            int64_t indicesDim0Stride;
            int64_t indicesDim1Stride;
            int64_t blockFactor;
            int64_t tailBlockFactor;
            int64_t maxElement;
        } simdResult{};
        ASSERT_GE(tilingContext->GetRawTilingData()->GetDataSize(), sizeof(simdResult));
        ASSERT_EQ(
            memcpy_s(&simdResult, sizeof(simdResult), tilingContext->GetRawTilingData()->GetData(), sizeof(simdResult)),
            EOK);
        EXPECT_EQ(static_cast<uint64_t>(simdResult.needCoreNum), testCase.expectedBlockDim);
        EXPECT_EQ(simdResult.indiceFactor, static_cast<int32_t>(8192 / ge::GetSizeByDataType(testCase.indicesDtype)));
        EXPECT_EQ(simdResult.dtypeSize, static_cast<int32_t>(ge::GetSizeByDataType(testCase.xDtype)));
        EXPECT_EQ(simdResult.gatherDimSize, testCase.xShape.GetShape().GetDim(0));
        EXPECT_EQ(simdResult.gatherSize, testCase.indicesShape.GetShape().GetShapeSize());
        EXPECT_EQ(simdResult.innerSize, testCase.xShape.GetShape().GetDim(1));
        EXPECT_EQ(simdResult.indicesDim1Size, testCase.indicesShape.GetShape().GetDim(1));
        EXPECT_EQ(simdResult.xDim0Stride, testCase.xStride.GetStride(0));
        EXPECT_EQ(simdResult.xDim1Stride, testCase.xStride.GetStride(1));
        EXPECT_EQ(simdResult.indicesDim0Stride, testCase.indicesStride.GetStride(0));
        EXPECT_EQ(simdResult.indicesDim1Stride, testCase.indicesStride.GetStride(1));
        EXPECT_EQ(simdResult.blockFactor, testCase.expectedBlockFactor);
        EXPECT_EQ(simdResult.tailBlockFactor, testCase.expectedTailBlockFactor);
        EXPECT_EQ(simdResult.maxElement, testCase.expectedMaxElement);
    }
    ASSERT_NE(tilingContext->GetWorkspaceSizes(1), nullptr);
    EXPECT_EQ(tilingContext->GetWorkspaceSizes(1)[0], 16 * 1024 * 1024);
}

INSTANTIATE_TEST_SUITE_P(NoContiguous, EmbeddingNoContiguousPositiveTiling,
                         testing::Values(NoContiguousTilingCase{ge::DT_FLOAT,
                                                                ge::DT_INT32,
                                                                {{100, 2048}, {100, 2048}},
                                                                {4096, 1},
                                                                {{10, 50}, {10, 50}},
                                                                {100, 1},
                                                                {{10, 50, 2048}, {10, 50, 2048}},
                                                                104,
                                                                63,
                                                                "2048 1024000 100 2048 50 4096 1 100 1 63 16384 8192 "},
                                         NoContiguousTilingCase{
                                             ge::DT_FLOAT16,
                                             ge::DT_INT64,
                                             {{1000, 2048}, {1000, 2048}},
                                             {4194304, 1},
                                             {{10, 50}, {10, 50}},
                                             {100, 1},
                                             {{10, 50, 2048}, {10, 50, 2048}},
                                             112,
                                             63,
                                             "1024 1024000 1000 2048 50 4194304 1 100 1 63 16384 8192 "},
                                         NoContiguousTilingCase{ge::DT_INT8,
                                                                ge::DT_INT32,
                                                                {{100, 2048}, {100, 2048}},
                                                                {4096, 1},
                                                                {{10, 50}, {10, 50}},
                                                                {50, 1},
                                                                {{10, 50, 2048}, {10, 50, 2048}},
                                                                101,
                                                                63,
                                                                "2048 1024000 100 2048 50 4096 1 50 1 63 16384 8192 "},
                                         NoContiguousTilingCase{ge::DT_FLOAT16,
                                                                ge::DT_INT32,
                                                                {{100, 8}, {100, 8}},
                                                                {4096, 1},
                                                                {{2, 3}, {2, 3}},
                                                                {100, 1},
                                                                {{2, 3, 8}, {2, 3, 8}},
                                                                102,
                                                                1,
                                                                "128 48 100 8 3 4096 1 100 1 1 48 48 "},
                                         NoContiguousTilingCase{ge::DT_FLOAT,
                                                                ge::DT_INT64,
                                                                {{100, 10}, {100, 10}},
                                                                {4096, 1},
                                                                {{10, 3}, {10, 3}},
                                                                {100, 1},
                                                                {{10, 3, 10}, {10, 3, 10}},
                                                                104,
                                                                3,
                                                                "128 300 100 10 3 4096 1 100 1 3 128 44 "},
                                         NoContiguousTilingCase{ge::DT_FLOAT,
                                                                ge::DT_INT32,
                                                                {{100, 2048}, {100, 2048}},
                                                                {4096, 1},
                                                                {{10, 50}, {10, 50}},
                                                                {100, 1},
                                                                {{10, 50, 2048}, {10, 50, 2048}},
                                                                150,
                                                                64,
                                                                "",
                                                                true,
                                                                7,
                                                                52,
                                                                23552},
                                         NoContiguousTilingCase{ge::DT_FLOAT16,
                                                                ge::DT_INT64,
                                                                {{100, 8}, {100, 8}},
                                                                {4096, 1},
                                                                {{2, 3}, {2, 3}},
                                                                {100, 1},
                                                                {{2, 3, 8}, {2, 3, 8}},
                                                                151,
                                                                6,
                                                                "",
                                                                true,
                                                                0,
                                                                6,
                                                                47104}));
