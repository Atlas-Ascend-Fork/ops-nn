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
#include <map>
#include "base/err_mgr.h"
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "tiling_case_executor.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "graph/types.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "optim/lamb_apply_optimizer_assign/op_host/arch35/lamb_apply_optimizer_assign_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class LambApplyOptimizerAssignTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(LambApplyOptimizerAssignTilingTest, collapsed_broadcast_row_must_fit_tiling_field)
{
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo{64, 245760};
    auto check = [&](int64_t height, ge::graphStatus expected) {
        SCOPED_TRACE(height);
        using Desc = gert::TilingContextPara::TensorDescription;
        const gert::StorageShape full = {{2, height, 65536}, {2, height, 65536}};
        const gert::StorageShape broadcast = {{2, 1, 1}, {2, 1, 1}};
        std::vector<Desc> inputs(12, Desc(full, ge::DT_FLOAT16, ge::FORMAT_ND));
        inputs[0] = Desc(broadcast, ge::DT_FLOAT16, ge::FORMAT_ND);
        const std::vector<Desc> outputs(3, Desc(full, ge::DT_FLOAT16, ge::FORMAT_ND));
        const gert::TilingContextPara para("LambApplyOptimizerAssign", inputs, outputs, &compileInfo);
        ExecuteTestCase(para, expected, 200, EMPTY_EXPECT_TILING_DATA, {0});
    };
    check(65535, ge::GRAPH_SUCCESS);
    check(65536, ge::GRAPH_FAILED);
}

TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_tiling_test_fp32)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{1}, {1}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambApplyOptimizerAssignCompileInfo compile_info;
    string op_type("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_tiling_test_fp16)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{1}, {1}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambApplyOptimizerAssignCompileInfo compile_info;
    string op_type("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_tiling_test_dtype_mismatch)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{1}, {1}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambApplyOptimizerAssignCompileInfo compile_info;
    string op_type("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_tiling_test_empty_scalar)
{
    // 标量类输入 mul0_x (index 4) 传入空Tensor, 应被拒绝返回 GRAPH_FAILED。
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{0}, {0}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{1}, {1}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambApplyOptimizerAssignCompileInfo compile_info;
    string op_type("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_tiling_test_invalid_dtype)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{1}, {1}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambApplyOptimizerAssignCompileInfo compile_info;
    string op_type("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(12, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

namespace {
void CheckDtypeNameDiagnostic(bool outputMismatch)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    const char* platformJson = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64,"socVersion":"Ascend950"}})";
    std::map<std::string, std::string> soc, spec, intrinsic, version;
    GetPlatFormInfos(platformJson, soc, spec, intrinsic, version);
    fe::PlatFormInfos platform;
    platform.Init();
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("version", version);
    optiling::LambApplyOptimizerAssignCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape shape = {{2, 4}, {2, 4}};
    auto data = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(data, nullptr);
    ASSERT_NE(workspace, nullptr);
    auto faker = gert::TilingContextFaker();
    faker.SetOpType("LambApplyOptimizerAssign")
        .NodeIoNum(12, 3)
        .InputShapes({&shape, &shape, &shape, &shape, &shape, &shape, &shape, &shape, &shape, &shape, &shape, &shape})
        .OutputShapes({&shape, &shape, &shape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    for (int i = 0; i < 12; ++i) {
        faker.NodeInputTd(i, !outputMismatch && i == 1 ? ge::DT_FLOAT16 : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (int i = 0; i < 3; ++i) {
        faker.NodeOutputTd(i, outputMismatch && i == 0 ? ge::DT_FLOAT16 : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("LambApplyOptimizerAssign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    ASSERT_NE(messages[0].error_id, nullptr);
    EXPECT_EQ(std::string(messages[0].error_id.get()), "EZ0021");
    ASSERT_EQ(messages[0].args_key.size(), 4U);
    ASSERT_EQ(messages[0].args_value.size(), 4U);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < messages[0].args_key.size(); ++i) {
        ASSERT_NE(messages[0].args_key[i], nullptr);
        ASSERT_NE(messages[0].args_value[i], nullptr);
        EXPECT_TRUE(args.emplace(messages[0].args_key[i].get(), messages[0].args_value[i].get()).second);
    }
    EXPECT_EQ(args.at("param_names"), outputMismatch ? "output0 and grad" : "inputv and grad");
    EXPECT_EQ(args.at("incorrect_dtypes"), "DT_FLOAT16 and DT_FLOAT");
    EXPECT_EQ(args.at("reason"), "Their dtypes should be the same");
    EXPECT_FALSE(args.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace
TEST_F(LambApplyOptimizerAssignTilingTest, exact_input_dtype_parameter_names) { CheckDtypeNameDiagnostic(false); }
TEST_F(LambApplyOptimizerAssignTilingTest, exact_output_dtype_parameter_names) { CheckDtypeNameDiagnostic(true); }

// 负向用例：注册回调入口收到空 TilingContext（框架契约破坏）。根因层（TilingForLambApplyOptimizerAssign）
// 应产出唯一 EZ1008 正式首错，外层不重复上报。
TEST_F(LambApplyOptimizerAssignTilingTest, null_tiling_context_reports_single_ez1008_error)
{
    const std::string opType("LambApplyOptimizerAssign");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(tilingFunc(nullptr), ge::GRAPH_FAILED);
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), "EZ1008");
    ASSERT_EQ(message.args_key.size(), 2U);
    ASSERT_EQ(message.args_value.size(), 2U);
    std::map<std::string, std::string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(arguments.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    EXPECT_EQ(arguments.at("opName"), "LambApplyOptimizerAssignTiling");
    EXPECT_NE(arguments.at("reason").find("tiling context is null"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

namespace {
ge::graphStatus RunLambApplyOptimizerAssignFormatCase(const std::vector<ge::Format>& originFormats,
                                                      const std::vector<ge::Format>& storageFormats)
{
    constexpr size_t inputNum = 12;
    constexpr size_t outputNum = 3;
    const char* platformJson = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64,"socVersion":"Ascend950"}})";
    std::map<std::string, std::string> soc, spec, intrinsic, version;
    GetPlatFormInfos(platformJson, soc, spec, intrinsic, version);
    fe::PlatFormInfos platform;
    platform.Init();
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsic);
    platform.SetPlatformRes("version", version);

    optiling::LambApplyOptimizerAssignCompileInfo compileInfo{64, 245760};
    gert::StorageShape shape = {{1, 2, 2, 2}, {1, 2, 2, 2}};
    auto data = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    if (data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto faker = gert::TilingContextFaker();
    faker.SetOpType("LambApplyOptimizerAssign")
        .NodeIoNum(inputNum, outputNum)
        .IrInstanceNum(std::vector<uint32_t>(inputNum, 1))
        .InputShapes(std::vector<gert::StorageShape*>(inputNum, &shape))
        .OutputShapes(std::vector<gert::StorageShape*>(outputNum, &shape))
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    for (size_t i = 0; i < inputNum; ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), ge::DT_FLOAT, originFormats[i], storageFormats[i]);
    }
    for (size_t i = 0; i < outputNum; ++i) {
        faker.NodeOutputTd(static_cast<int32_t>(i), ge::DT_FLOAT, originFormats[inputNum + i],
                           storageFormats[inputNum + i]);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("LambApplyOptimizerAssign");
    if (context == nullptr || impl == nullptr || impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return impl->tiling(context);
}
} // namespace

TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_rejects_private_storage_format_on_each_port)
{
    constexpr size_t totalPorts = 15;
    const std::vector<ge::Format> ndFormats(totalPorts, ge::FORMAT_ND);
    const auto nzWithSubformat = static_cast<ge::Format>(ge::GetFormatFromSub(ge::FORMAT_FRACTAL_NZ, 1));
    for (auto format : {ge::FORMAT_FRACTAL_NZ, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_Z, nzWithSubformat}) {
        for (size_t port = 0; port < totalPorts; ++port) {
            SCOPED_TRACE(testing::Message() << "port=" << port << ", storage_format=" << format);
            auto storageFormats = ndFormats;
            storageFormats[port] = format;
            EXPECT_EQ(RunLambApplyOptimizerAssignFormatCase(ndFormats, storageFormats), ge::GRAPH_FAILED);
        }
    }
}

TEST_F(LambApplyOptimizerAssignTilingTest, lamb_apply_optimizer_assign_accepts_public_storage_format_on_each_port)
{
    constexpr size_t totalPorts = 15;
    const std::vector<ge::Format> ndFormats(totalPorts, ge::FORMAT_ND);
    for (auto format : {ge::FORMAT_NCHW, ge::FORMAT_NHWC}) {
        for (size_t port = 0; port < totalPorts; ++port) {
            SCOPED_TRACE(testing::Message() << "port=" << port << ", storage_format=" << format);
            auto originFormats = ndFormats;
            auto storageFormats = ndFormats;
            originFormats[port] = format;
            storageFormats[port] = format;
            EXPECT_EQ(RunLambApplyOptimizerAssignFormatCase(originFormats, storageFormats), ge::GRAPH_SUCCESS);
        }
    }
    const std::vector<ge::Format> nchwOrigin(totalPorts, ge::FORMAT_NCHW);
    EXPECT_EQ(RunLambApplyOptimizerAssignFormatCase(nchwOrigin, ndFormats), ge::GRAPH_SUCCESS);
}
