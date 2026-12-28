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
#include <utility>
#include <vector>
#include <string>
#include "array_ops.h"
#include <gtest/gtest.h>
#include "log/log.h"
#include "base/err_mgr.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "base/context_builder/op_tiling_context_builder.h"
#include "../../../op_host/masked_softmax_with_rel_pos_bias_tiling.h"

using namespace std;

class MaskedSoftmaxWithRelPosBiasTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaskedSoftmaxWithRelPosBiasTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaskedSoftmaxWithRelPosBiasTiling TearDown" << std::endl; }
};

using namespace ge;
using namespace ut_util;
using namespace optiling;

void testTiling(gert::StorageShape& x_shape, gert::StorageShape& atten_mask_shape, gert::StorageShape& bias_shape,
                gert::StorageShape& y_shape, float scaleValue, bool hasAtten, uint32_t key,
                bool includeOptionalAttrs = true)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;

    std::string op_type("MaskedSoftmaxWithRelPosBias");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    ge::DataType testDataType[] = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (includeOptionalAttrs) {
        attrs = {{"scale_value", Ops::NN::AnyValue::CreateFrom<float>(scaleValue)},
                 {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
    }
    for (uint32_t i = 0; i < sizeof(testDataType) / sizeof(ge::DataType); i++) {
        gert::KernelRunContextHolder holder;
        if (hasAtten) {
            holder = gert::TilingContextFaker()
                         .NodeIoNum(3, 1)
                         .IrInstanceNum({1, 1, 1})
                         .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                         .OutputShapes({&y_shape})
                         .CompileInfo(&compile_info)
                         .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                         .NodeInputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(2, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs(attrs)
                         .TilingData(param.get())
                         .Workspace(ws_size)
                         .SetOpType(op_type)
                         .Build();
        } else {
            holder = gert::TilingContextFaker()
                         .NodeIoNum(3, 1)
                         .IrInstanceNum({1, 1, 1})
                         .InputShapes({&x_shape, nullptr, &bias_shape})
                         .OutputShapes({&y_shape})
                         .CompileInfo(&compile_info)
                         .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                         .NodeInputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(2, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs(attrs)
                         .TilingData(param.get())
                         .Workspace(ws_size)
                         .SetOpType(op_type)
                         .Build();
        }

        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
        ASSERT_NE(tiling_context->GetAttrs(), nullptr);
        if (!includeOptionalAttrs) {
            ASSERT_EQ(tiling_context->GetAttrs()->GetAttrNum(), 0U);
        }
        map<string, string> socversions = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
        tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions); // label:"version" res:socversions
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);

        ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_SUCCESS);
        auto tiling_key = tiling_context->GetTilingKey();
        ASSERT_EQ(tiling_key, key + 10 * i);
    }
}

void testTilingFailed(gert::StorageShape& x_shape, gert::StorageShape& atten_mask_shape, gert::StorageShape& bias_shape,
                      gert::StorageShape& y_shape, float scaleValue, bool hasAtten, ge::DataType dataType)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;

    std::string op_type("MaskedSoftmaxWithRelPosBias");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    gert::KernelRunContextHolder holder;
    if (hasAtten) {
        holder = gert::TilingContextFaker()
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                     .OutputShapes({&y_shape})
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .NodeInputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(1, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(2, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeAttrs({
                         {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(scaleValue)},
                         {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                     })
                     .TilingData(param.get())
                     .Workspace(ws_size)
                     .SetOpType(op_type)
                     .Build();
    } else {
        holder = gert::TilingContextFaker()
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&x_shape, nullptr, &bias_shape})
                     .OutputShapes({&y_shape})
                     .CompileInfo(&compile_info)
                     .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                     .NodeInputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(1, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(2, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeAttrs({
                         {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(scaleValue)},
                         {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                     })
                     .TilingData(param.get())
                     .Workspace(ws_size)
                     .SetOpType(op_type)
                     .Build();
    }

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_FAILED);
}

void testTilingShapeCheckFailed(gert::StorageShape& x_shape, gert::StorageShape& atten_mask_shape,
                                gert::StorageShape& bias_shape, gert::StorageShape& y_shape)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;

    std::string op_type("MaskedSoftmaxWithRelPosBias");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::KernelRunContextHolder holder = gert::TilingContextFaker()
                                              .NodeIoNum(3, 1)
                                              .IrInstanceNum({1, 1, 1})
                                              .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                                              .OutputShapes({&y_shape})
                                              .CompileInfo(&compile_info)
                                              .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                                              .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeAttrs({
                                                  {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                                  {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                              })
                                              .TilingData(param.get())
                                              .Workspace(ws_size)
                                              .SetOpType(op_type)
                                              .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_50)
{
    int32_t B = 48;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 16;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 5001);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5002);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 5003);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5004);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, missing_optional_attrs_use_opdef_defaults)
{
    int32_t B = 48;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 16;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5002, false);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5004, false);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_51)
{
    int32_t B = 48;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 32;
    int32_t S2 = 31;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 5101);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5102);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 5103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_52)
{
    int32_t B = 1023;
    int32_t W = 4;
    int32_t N = 2;
    int32_t S1 = 8;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 5001);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5002);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 5003);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5004);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_53)
{
    int32_t B = 49;
    int32_t W = 3;
    int32_t N = 5;
    int32_t S1 = 4;
    int32_t S2 = 3;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 5101);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5102);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 5103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_54)
{
    int32_t B = 525;
    int32_t W = 3;
    int32_t N = 5;
    int32_t S1 = 4;
    int32_t S2 = 3;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 5101);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5102);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 5103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, BWN_tiling_30)
{
    uint32_t B = 2;
    uint32_t W = 2;
    uint32_t N = 128;
    uint32_t S1 = 8;
    uint32_t S2 = 8;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 301);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 302);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 303);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 304);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, BWN_tiling_31)
{
    uint32_t B = 2;
    uint32_t W = 3;
    uint32_t N = 127;
    uint32_t S1 = 5;
    uint32_t S2 = 5;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 301);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 302);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 303);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 304);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_40)
{
    int32_t B = 2;
    int32_t W = 95;
    int32_t N = 1;
    int32_t S1 = 8;
    int32_t S2 = 8;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 401);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 402);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 403);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 404);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_41)
{
    int32_t B = 2;
    int32_t W = 96;
    int32_t N = 1;
    int32_t S1 = 8;
    int32_t S2 = 8;
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 401);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 402);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 403);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 404);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_42)
{
    int32_t B = 2;
    int32_t W = 96;
    int32_t N = 5;
    int32_t S1 = 8;
    int32_t S2 = 7;
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 401);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 402);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 403);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 404);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_20)
{
    int32_t B = 2;
    int32_t W = 1;
    int32_t N = 16;
    int32_t S1 = 144;
    int32_t S2 = 144;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 203);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 204);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_21)
{
    int32_t B = 2;
    int32_t W = 1;
    int32_t N = 16;
    int32_t S1 = 144;
    int32_t S2 = 145;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 2103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 2104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_22)
{
    int32_t B = 2;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 4;
    int32_t S2 = 144;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 203);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 204);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_23)
{
    int32_t B = 1;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 49;
    int32_t S2 = 145;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 2103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 2104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_24)
{
    int32_t B = 1;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 1;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 203);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 204);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_25)
{
    int32_t B = 1;
    int32_t W = 1;
    int32_t N = 1;
    int32_t S1 = 1;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 2103);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 2104);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_20_12)
{
    int32_t B = 2;
    int32_t W = 3;
    int32_t N = 5;
    int32_t S1 = 36;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 201);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 202);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_20_12_failed)
{
    int32_t B = 2;
    int32_t W = 3;
    int32_t N = 5;
    int32_t S1 = 35;
    int32_t S2 = 6200;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTilingFailed(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, ge::DT_FLOAT);

    B = 48;
    W = 1;
    N = 1;
    S1 = 1;
    S2 = 10000;
    x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    bias_shape = {{N, S1, S2}, {N, S1, S2}};
    y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTilingFailed(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, ge::DT_FLOAT);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_21_12)
{
    int32_t B = 2;
    int32_t W = 3;
    int32_t N = 5;
    int32_t S1 = 36;
    int32_t S2 = 15;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 201);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 202);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_2)
{
    int32_t B = 1;
    int32_t W = 128;
    int32_t N = 3;
    int32_t S1 = 8;
    int32_t S2 = 8;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 3);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_3)
{
    int32_t B = 20;
    int32_t W = 38;
    int32_t N = 3;
    int32_t S1 = 7;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, tiling_4_dim)
{
    int32_t B = 2;
    int32_t W = 95;
    int32_t N = 1;
    int32_t S1 = 8;
    int32_t S2 = 8;
    gert::StorageShape x_shape = {{B * W, N, S1, S2}, {B * W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, true, 401);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_ShapeCheckFailed)
{
    int32_t B = 20;
    int32_t W = 38;
    int32_t N = 0;
    int32_t S1 = 7;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 校验xshpae中有0的场景
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);

    N = 3;
    x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    atten_mask_shape = {{W, 0, S2}, {W, 0, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    atten_mask_shape = {{W, 5, S2}, {W, 5, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    atten_mask_shape = {{W, 4, S1, S2}, {W, 4, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    atten_mask_shape = {{3, W, 4, S1, S2}, {3, W, 4, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);

    atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    bias_shape = {{N, S1, 0}, {N, S1, 0}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    bias_shape = {{N, S1, 5}, {N, S1, 5}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    bias_shape = {{4, N, S1, 5}, {4, N, S1, 5}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
    atten_mask_shape = {{3, 4, N, S1, S2}, {3, 4, N, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, dims_exceed_uint32_ShapeCheckFailed)
{
    int64_t B = 1;
    int64_t W = 1;
    int64_t N = 1;
    int64_t S1 = 1;
    int64_t S2 = 8;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // S2 = 2^32 + 8：维度必须按 int64 校验并拒绝，不能被截断成 8 后放行
    int64_t maskS2 = 4294967304LL;
    gert::StorageShape atten_mask_shape = {{B, W, N, S1, maskS2}, {B, W, N, S1, maskS2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);

    // x 自身维度超出 uint32 同样拒绝
    int64_t xs2 = 4294967304LL;
    gert::StorageShape big_x = {{B, W, N, S1, xs2}, {B, W, N, S1, xs2}};
    gert::StorageShape big_y = {{B, W, N, S1, xs2}, {B, W, N, S1, xs2}};
    gert::StorageShape normal_mask = {{B, W, N, S1, xs2}, {B, W, N, S1, xs2}};
    gert::StorageShape big_bias = {{N, S1, xs2}, {N, S1, xs2}};
    testTilingShapeCheckFailed(big_x, normal_mask, big_bias, big_y);

    // 负维（动态 shape/rank）在 tiling 入口直接拒绝
    gert::StorageShape neg_x = {{-1, W, N, S1, S2}, {-1, W, N, S1, S2}};
    gert::StorageShape neg_y = {{-1, W, N, S1, S2}, {-1, W, N, S1, S2}};
    testTilingShapeCheckFailed(neg_x, atten_mask_shape, bias_shape, neg_y);

    gert::StorageShape neg_mask_shape = {{B, W, N, S1, -1}, {B, W, N, S1, -1}};
    testTilingShapeCheckFailed(x_shape, neg_mask_shape, bias_shape, y_shape);

    // bias 单独超界/负维（x、mask 合法，确保命中 bias 校验）
    gert::StorageShape ok_mask = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape big_bias_only = {{N, S1, xs2}, {N, S1, xs2}};
    testTilingShapeCheckFailed(x_shape, ok_mask, big_bias_only, y_shape);

    gert::StorageShape neg_bias = {{N, S1, -1}, {N, S1, -1}};
    testTilingShapeCheckFailed(x_shape, ok_mask, neg_bias, y_shape);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, input_output_ShapeCheckFailed)
{
    int32_t B = 20;
    int32_t W = 38;
    int32_t N = 3;
    int32_t S1 = 7;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2 + 1}, {B, W, N, S1, S2 + 1}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, input_output_ShapeCheckFailed2)
{
    int32_t B = 20;
    int32_t W = 38;
    int32_t N = 3;
    int32_t S1 = 7;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B * W + 1, N, S1, S2}, {B * W + 1, N, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, input_output_ShapeCheckFailed3)
{
    int32_t B = 20;
    int32_t W = 38;
    int32_t N = 3;
    int32_t S1 = 7;
    int32_t S2 = 7;
    gert::StorageShape x_shape = {{B * W, N, S1, S2}, {B * W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B * W * N, S1, S2}, {B * W * N, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, input_atten_ShapeCheckFailed)
{
    int32_t S1 = 14;
    int32_t S2 = 16;
    gert::StorageShape x_shape = {{2, 4, S1, S2}, {2, 4, S1, S2}};
    gert::StorageShape atten_mask_shape = {{3, S1, S2}, {3, S1, S2}};
    gert::StorageShape bias_shape = {{4, S1, S2}, {4, S1, S2}};
    gert::StorageShape y_shape = {{2, 4, S1, S2}, {2, 4, S1, S2}};
    testTilingShapeCheckFailed(x_shape, atten_mask_shape, bias_shape, y_shape);
}

// tiling失败，超过UB空间
TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_failed)
{
    int32_t B = 48;
    int32_t W = 2;
    int32_t N = 3;
    int32_t S1 = 256;
    int32_t S2 = 256;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;

    std::string op_type("MaskedSoftmaxWithRelPosBias");
    // ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    // ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .SetOpType(op_type)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_s2_1)
{
    int32_t B = 4;
    int32_t W = 256;
    int32_t N = 128;
    int32_t S1 = 1;
    int32_t S2 = 1;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    // 因为要根据此处的tilingdata来进行kernel的UT, scaleValue固定为1.0和2.0，勿改
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 402);
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_with_tail)
{
    int32_t B = 64;
    int32_t W = 5;
    int32_t N = 1;
    int32_t S1 = 1;
    int32_t S2 = 128;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 0.125, true, 5001);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, true, 5002);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 0.125, false, 5003);
    testTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 5004);
}

void test310PTiling(gert::StorageShape& x_shape, gert::StorageShape& atten_mask_shape, gert::StorageShape& bias_shape,
                    gert::StorageShape& y_shape, float scaleValue, bool hasAtten, uint32_t key)
{
    string compile_info_string = R"({
        "hardware_info": {"CORE_NUM": 8, "L2_SIZE": 16777216, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536,
        "L0C_SIZE": 262144, "UB_SIZE": 262144, "BT_SIZE": 0, "cube_vector_split_bool": false,
        "ddr_read_rate": 17, "ddr_write_rate": 17, "l2_rate": 114, "l2_read_rate": 114, "l2_write_rate": 114, "l1_to_l0_a_rate": 512,
        "l1_to_l0_b_rate": 256, "l1_to_ub_rate": 128, "l0_c_to_ub_rate": 256, "ub_to_l2_rate": 114,
        "ub_to_ddr_rate": 17, "ub_to_l1_rate": 256, "cube_bandwidth": 0, "vector_bandwidth": 0, "vector_core_cnt": 7}})";

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;

    std::string op_type("MaskedSoftmaxWithRelPosBias");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    ge::DataType testDataType[] = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    for (uint32_t i = 0; i < sizeof(testDataType) / sizeof(ge::DataType); i++) {
        gert::KernelRunContextHolder holder;
        if (hasAtten) {
            holder = gert::TilingContextFaker()
                         .NodeIoNum(3, 1)
                         .IrInstanceNum({1, 1, 1})
                         .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                         .OutputShapes({&y_shape})
                         .CompileInfo(&compile_info)
                         .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                         .NodeInputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(2, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs({
                             {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(scaleValue)},
                             {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                         })
                         .TilingData(param.get())
                         .Workspace(ws_size)
                         .SetOpType(op_type)
                         .Build();
        } else {
            holder = gert::TilingContextFaker()
                         .NodeIoNum(3, 1)
                         .IrInstanceNum({1, 1, 1})
                         .InputShapes({&x_shape, nullptr, &bias_shape})
                         .OutputShapes({&y_shape})
                         .CompileInfo(&compile_info)
                         .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                         .NodeInputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(1, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeInputTd(2, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, testDataType[i], ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeAttrs({
                             {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(scaleValue)},
                             {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                         })
                         .TilingData(param.get())
                         .Workspace(ws_size)
                         .SetOpType(op_type)
                         .Build();
        }

        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
        map<string, string> socversions = {{"Short_SoC_version", "Ascend310P"}, {"NpuArch", "2202"}};
        tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions); // label:"version" res:socversions
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);

        ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_SUCCESS);
        auto tiling_key = tiling_context->GetTilingKey();
        ASSERT_EQ(tiling_key, key + 10 * i);
        auto workspace_size_ptr = tiling_context->GetWorkspaceSizes(1);
        ASSERT_NE(workspace_size_ptr, nullptr);
        ASSERT_EQ(workspace_size_ptr[0], 0);
    }
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, B_tiling_310p_20)
{
    int32_t B = 2;
    int32_t W = 1;
    int32_t N = 16;
    int32_t S1 = 144;
    int32_t S2 = 144;
    gert::StorageShape x_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    gert::StorageShape atten_mask_shape = {{W, S1, S2}, {W, S1, S2}};
    gert::StorageShape bias_shape = {{N, S1, S2}, {N, S1, S2}};
    gert::StorageShape y_shape = {{B, W, N, S1, S2}, {B, W, N, S1, S2}};
    test310PTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 2.0, false, 203);
    test310PTiling(x_shape, atten_mask_shape, bias_shape, y_shape, 1.0, false, 204);
}

namespace {
void CheckIndependentDtypes(bool hasMask, ge::DataType xType, ge::DataType maskType, ge::DataType biasType,
                            ge::DataType yType, const std::string& code,
                            const std::map<std::string, std::string>& expectedFields)
{
    gert::StorageShape xShape = {{2, 2, 16, 16}, {2, 2, 16, 16}};
    gert::StorageShape maskShape = {{1, 16, 16}, {1, 16, 16}};
    gert::StorageShape biasShape = {{2, 16, 16}, {2, 16, 16}};
    gert::StorageShape yShape = xShape;
    const std::string compileInfoStr =
        R"({"hardware_info":{"UB_SIZE":196352,"L2_SIZE":33554432,"L1_SIZE":524032,"L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":131072,"CORE_NUM":24,"cube_core_cnt":24,"vector_core_cnt":48,"core_type_list":"CubeCore,VectorCore"}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    struct CompileInfo {
    } compileInfo;
    auto data = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(data, nullptr);
    ASSERT_NE(workspace, nullptr);
    auto faker = gert::TilingContextFaker();
    faker.SetOpType("MaskedSoftmaxWithRelPosBias")
        .NodeIoNum(hasMask ? 3 : 2, 1)
        .IrInstanceNum({1, hasMask ? 1U : 0U, 1})
        .InputShapes(hasMask ? std::vector<gert::StorageShape*>{&xShape, &maskShape, &biasShape} :
                               std::vector<gert::StorageShape*>{&xShape, &biasShape})
        .OutputShapes({&yShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, xType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, yType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"scale_value", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                    {"inner_precision_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    if (hasMask) {
        faker.NodeInputTd(1, maskType, ge::FORMAT_ND, ge::FORMAT_ND);
        faker.NodeInputTd(2, biasType, ge::FORMAT_ND, ge::FORMAT_ND);
    } else {
        faker.NodeInputTd(1, biasType, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetRequiredInputDesc(2), nullptr);
    EXPECT_EQ(context->GetRequiredInputDesc(2)->GetDataType(), biasType);
    if (hasMask) {
        ASSERT_NE(context->GetOptionalInputDesc(1), nullptr);
        EXPECT_EQ(context->GetOptionalInputDesc(1)->GetDataType(), maskType);
    } else {
        EXPECT_EQ(context->GetOptionalInputDesc(1), nullptr);
    }
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), code);
    ASSERT_EQ(errors.front().args_key.size(), 4U);
    ASSERT_EQ(errors.front().args_value.size(), 4U);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    auto expected = expectedFields;
    expected.emplace("op_name", "MaskedSoftmaxWithRelPosBias");
    EXPECT_EQ(actual, expected);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, int32_x_reports_single_dtype_error_without_mask)
{
    CheckIndependentDtypes(false, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, "EZ0020",
                           {{"param_name", "x"},
                            {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_INT32)},
                            {"reason", "supported dtypes are FLOAT16, BF16 and FLOAT"}});
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, bias_mismatch_reports_single_relation_without_mask)
{
    CheckIndependentDtypes(false, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, "EZ0021",
                           {{"param_names", "x, relative_pos_bias"},
                            {"incorrect_dtypes", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT) + ", " +
                                                     ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                            {"reason", "relative_pos_bias dtype must match x"}});
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, mask_mismatch_reports_single_relation_with_present_mask)
{
    CheckIndependentDtypes(true, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, "EZ0021",
                           {{"param_names", "x, atten_mask"},
                            {"incorrect_dtypes", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT) + ", " +
                                                     ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                            {"reason", "atten_mask dtype must match x"}});
}

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, y_mismatch_reports_single_relation_without_mask)
{
    CheckIndependentDtypes(false, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, "EZ0021",
                           {{"param_names", "x, y"},
                            {"incorrect_dtypes", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT) + ", " +
                                                     ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                            {"reason", "y dtype must match x"}});
}

// ---------------------------------------------------------------------------
// 错误码整改(批次B)负向用例: inner_precision_mode 非 0 时, GetTensorAttrs 产出 EZ0026
// 唯一正式首报(param_name/incorrect_value/reason 字段齐全)。
// ---------------------------------------------------------------------------
namespace {
void TestInnerPrecisionModeRejected(int64_t innerPrecisionMode)
{
    gert::StorageShape x_shape = {{2, 2, 16, 16}, {2, 2, 16, 16}};
    gert::StorageShape atten_mask_shape = {{1, 16, 16}, {1, 16, 16}};
    gert::StorageShape bias_shape = {{2, 16, 16}, {2, 16, 16}};
    gert::StorageShape y_shape = x_shape;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct MaskedSoftmaxWithRelPosBiasCompileInfo {};
    MaskedSoftmaxWithRelPosBiasCompileInfo compile_info;
    std::string op_type("MaskedSoftmaxWithRelPosBias");
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::KernelRunContextHolder holder = gert::TilingContextFaker()
                                              .NodeIoNum(3, 1)
                                              .IrInstanceNum({1, 1, 1})
                                              .InputShapes({&x_shape, &atten_mask_shape, &bias_shape})
                                              .OutputShapes({&y_shape})
                                              .CompileInfo(&compile_info)
                                              .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                                              .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                              .NodeAttrs({
                                                  {"scale_value", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                                  {"inner_precision_mode",
                                                   Ops::NN::AnyValue::CreateFrom<int64_t>(innerPrecisionMode)},
                                              })
                                              .TilingData(param.get())
                                              .Workspace(ws_size)
                                              .SetOpType(op_type)
                                              .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    ASSERT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tiling_context), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), "EZ0026");
    ASSERT_EQ(errors.front().args_key.size(), 4U);
    ASSERT_EQ(errors.front().args_value.size(), 4U);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    EXPECT_EQ(actual.at("param_name"), "inner_precision_mode");
    EXPECT_EQ(actual.at("incorrect_value"), std::to_string(innerPrecisionMode));
    EXPECT_EQ(actual.at("reason"),
              "inner_precision_mode only supports 0 now; other values are reserved for future use");
    EXPECT_FALSE(actual.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace

TEST_F(MaskedSoftmaxWithRelPosBiasTiling, inner_precision_mode_nonzero_reports_ez0026)
{
    TestInnerPrecisionModeRejected(1);
}

// ---------------------------------------------------------------------------
// 输出连续性约束: y 仅支持连续 Tensor。aclnn 路径下 tiling 取到的输出存储形状即视图形状, 连续性只能由
// 步长判断, 因此用例按 tiling 实际可见的信息构造: 输入、输出均为携带步长的 gert::TensorV2 (与 aclTensor
// 经框架转换后的形态一致), 并直接用 gert::OpTilingContextBuilder 组装上下文。
// ---------------------------------------------------------------------------
namespace {
gert::Stride ContiguousStridesOf(const gert::Shape& shape)
{
    std::vector<int64_t> strides(shape.GetDimNum(), 1);
    for (size_t i = shape.GetDimNum(); i-- > 0;) {
        strides[i] = (i + 1 == shape.GetDimNum()) ? 1 : strides[i + 1] * shape.GetDim(i + 1);
    }
    gert::Stride stride;
    stride.SetDimNum(strides.size());
    for (size_t i = 0; i < strides.size(); ++i) {
        stride.SetStride(i, strides[i]);
    }
    return stride;
}

// tiling 上下文依赖的平台信息、tiling data 与 workspace, 在用例期间保活
struct OutViewContextEnv {
    gert::StorageFormat storageFormat{ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()};
    struct CompileInfo {
    } compileInfo;
    decltype(gert::TilingData::CreateCap(4096)) tilingData = gert::TilingData::CreateCap(4096);
    decltype(gert::ContinuousVector::Create<size_t>(4096)) workspaces = gert::ContinuousVector::Create<size_t>(4096);
    fe::PlatFormInfos platformInfo;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;

    OutViewContextEnv()
    {
        string compileInfoStr = R"({
            "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                              "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,"CORE_NUM": 24,
                              "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                              })";
        GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
        platformInfo.Init();
        std::map<std::string, std::string> socVersions = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
        platformInfo.SetPlatformRes("version", socVersions);
        platformInfo.SetPlatformRes("SoCInfo", socInfos);
        platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
        platformInfo.SetCoreNumByCoreType("AICore");
        platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }

    gert::TensorV2 MakeTensor(const gert::StorageShape& shape, ge::DataType dtype, const gert::Stride& stride,
                              int64_t offset = 0) const
    {
        return gert::TensorV2(shape, storageFormat, gert::kOnHost, dtype, nullptr, nullptr, stride, offset);
    }

    // atten_mask 不实例化; 输入为 x、bias, 输出为 y
    // x、bias、y 的数据类型与格式取自张量自身 (与 TilingContextFaker::NodeInputTd/NodeOutputTd 的做法一致)
    gert::ContextHolder<gert::TilingContext> Build(gert::Tensor* x, gert::Tensor* bias, gert::Tensor* y)
    {
        gert::OpTilingContextBuilder builder;
        builder.OpType(ge::AscendString("MaskedSoftmaxWithRelPosBias"))
            .OpName(ge::AscendString("MaskedSoftmaxWithRelPosBias"))
            .IOInstanceNum({1, 0, 1}, {1})
            .InputTensors({x, bias})
            .OutputTensors({y})
            .AppendAttr(1.0f)
            .AppendAttr(static_cast<int64_t>(0))
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<const char*>(&platformInfo))
            .TilingData(reinterpret_cast<const gert::TilingData*>(tilingData.get()))
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaces.get()));
        return builder.Build();
    }
};

// 断言 tiling 因输出非连续而失败, 且只产生一条 EZ0028 正式首报 (param_name/op_name/incorrect_stride/correct_stride)
void ExpectNonContiguousOutputRejected(gert::TilingContext* tilingContext, const std::string& incorrectStride,
                                       const std::string& correctStride)
{
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_TRUE(tilingContext->OutputIsView(0));
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tilingContext), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), "EZ0028");
    ASSERT_EQ(errors.front().args_key.size(), 4U);
    ASSERT_EQ(errors.front().args_value.size(), 4U);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    std::map<std::string, std::string> expected = {{"op_name", "MaskedSoftmaxWithRelPosBias"},
                                                   {"param_name", "y"},
                                                   {"incorrect_stride", incorrectStride},
                                                   {"correct_stride", correctStride}};
    EXPECT_EQ(actual, expected);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace

// 切片视图输出 (非连续): 视图形状 (270, 1, 1, 62), 步长 (124, 62, 62, 1),
// 偏移 124。tiling 中输出的存储形状与视图形状相同, 只能由步长识别出非连续。
TEST_F(MaskedSoftmaxWithRelPosBiasTiling, non_contiguous_output_slice_reports_ez0028)
{
    OutViewContextEnv env;
    ASSERT_NE(env.tilingData, nullptr);
    ASSERT_NE(env.workspaces, nullptr);
    gert::StorageShape xShape = {{270, 1, 1, 62}, {270, 1, 1, 62}};
    gert::StorageShape biasShape = {{1, 1, 1, 62}, {1, 1, 1, 62}};
    auto x = env.MakeTensor(xShape, ge::DT_FLOAT16, ContiguousStridesOf(xShape.GetStorageShape()));
    auto bias = env.MakeTensor(biasShape, ge::DT_FLOAT16, ContiguousStridesOf(biasShape.GetStorageShape()));
    auto y = env.MakeTensor(xShape, ge::DT_FLOAT16, gert::Stride({124, 62, 62, 1}), 124);
    auto holder = env.Build(reinterpret_cast<gert::Tensor*>(&x), reinterpret_cast<gert::Tensor*>(&bias),
                            reinterpret_cast<gert::Tensor*>(&y));
    ExpectNonContiguousOutputRejected(holder.GetContext(), "[124, 62, 62, 1]", "[62, 62, 62, 1]");
}

// 广播视图输出 (非连续): 由 1 个元素广播为视图形状 (1, 7, 3, 4, 16), 步长全为 0。
TEST_F(MaskedSoftmaxWithRelPosBiasTiling, non_contiguous_output_broadcast_reports_ez0028)
{
    OutViewContextEnv env;
    ASSERT_NE(env.tilingData, nullptr);
    ASSERT_NE(env.workspaces, nullptr);
    gert::StorageShape xShape = {{1, 7, 3, 4, 16}, {1, 7, 3, 4, 16}};
    gert::StorageShape biasShape = {{1, 1, 3, 4, 16}, {1, 1, 3, 4, 16}};
    auto x = env.MakeTensor(xShape, ge::DT_BF16, ContiguousStridesOf(xShape.GetStorageShape()));
    auto bias = env.MakeTensor(biasShape, ge::DT_BF16, ContiguousStridesOf(biasShape.GetStorageShape()));
    auto y = env.MakeTensor(xShape, ge::DT_BF16, gert::Stride({0, 0, 0, 0, 0}));
    auto holder = env.Build(reinterpret_cast<gert::Tensor*>(&x), reinterpret_cast<gert::Tensor*>(&bias),
                            reinterpret_cast<gert::Tensor*>(&y));
    ExpectNonContiguousOutputRejected(holder.GetContext(), "[0, 0, 0, 0, 0]", "[1344, 192, 64, 16, 1]");
}

// 连续输出不得被误拒: 输出携带连续步长且偏移非零、大小为 1 的维度步长取任意值, 均视为连续,
// 其 tilingKey 与 blockDim 与不携带步长的输出相同。
TEST_F(MaskedSoftmaxWithRelPosBiasTiling, contiguous_output_with_view_info_is_accepted)
{
    OutViewContextEnv env;
    ASSERT_NE(env.tilingData, nullptr);
    ASSERT_NE(env.workspaces, nullptr);
    gert::StorageShape xShape = {{270, 1, 1, 62}, {270, 1, 1, 62}};
    gert::StorageShape biasShape = {{1, 1, 1, 62}, {1, 1, 1, 62}};
    auto x = env.MakeTensor(xShape, ge::DT_FLOAT16, ContiguousStridesOf(xShape.GetStorageShape()));
    auto bias = env.MakeTensor(biasShape, ge::DT_FLOAT16, ContiguousStridesOf(biasShape.GetStorageShape()));
    gert::Tensor yWithoutStride(xShape, env.storageFormat, ge::DT_FLOAT16);
    auto yContiguousWithOffset = env.MakeTensor(xShape, ge::DT_FLOAT16, ContiguousStridesOf(xShape.GetStorageShape()),
                                                124);
    // 大小为 1 的维度 (第 1、2 维) 的步长不影响内存布局
    auto yUnitDimArbitraryStride = env.MakeTensor(xShape, ge::DT_FLOAT16, gert::Stride({62, 0, 999, 1}), 0);

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    std::vector<gert::Tensor*> outputs = {&yWithoutStride, reinterpret_cast<gert::Tensor*>(&yContiguousWithOffset),
                                          reinterpret_cast<gert::Tensor*>(&yUnitDimArbitraryStride)};
    gert::Tensor* xTensor = reinterpret_cast<gert::Tensor*>(&x);
    gert::Tensor* biasTensor = reinterpret_cast<gert::Tensor*>(&bias);
    std::vector<uint64_t> tilingKeys;
    std::vector<uint32_t> blockDims;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto holder = env.Build(xTensor, biasTensor, outputs[i]);
        auto tilingContext = holder.GetContext();
        ASSERT_NE(tilingContext, nullptr);
        EXPECT_EQ(tilingContext->OutputIsView(0), i != 0);
        EXPECT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tilingContext), ge::GRAPH_SUCCESS);
        tilingKeys.push_back(tilingContext->GetTilingKey());
        blockDims.push_back(tilingContext->GetBlockDim());
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    ASSERT_EQ(tilingKeys.size(), 3U);
    EXPECT_EQ(tilingKeys[1], tilingKeys[0]);
    EXPECT_EQ(tilingKeys[2], tilingKeys[0]);
    EXPECT_EQ(blockDims[1], blockDims[0]);
    EXPECT_EQ(blockDims[2], blockDims[0]);
}

// 单元素输出的零步长视图: 只有一个元素, 步长不影响内存布局, 视为连续, 不得被误拒。
TEST_F(MaskedSoftmaxWithRelPosBiasTiling, single_element_output_with_zero_stride_is_accepted)
{
    OutViewContextEnv env;
    ASSERT_NE(env.tilingData, nullptr);
    ASSERT_NE(env.workspaces, nullptr);
    gert::StorageShape xShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    gert::StorageShape biasShape = {{1, 1, 1}, {1, 1, 1}};
    auto x = env.MakeTensor(xShape, ge::DT_FLOAT, ContiguousStridesOf(xShape.GetStorageShape()));
    auto bias = env.MakeTensor(biasShape, ge::DT_FLOAT, ContiguousStridesOf(biasShape.GetStorageShape()));
    auto y = env.MakeTensor(xShape, ge::DT_FLOAT, gert::Stride({0, 0, 0, 0}));
    auto holder = env.Build(reinterpret_cast<gert::Tensor*>(&x), reinterpret_cast<gert::Tensor*>(&bias),
                            reinterpret_cast<gert::Tensor*>(&y));
    auto tilingContext = holder.GetContext();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_TRUE(tilingContext->OutputIsView(0));
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
