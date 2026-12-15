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
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "array_ops.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "norm/ada_layer_norm_grad/op_host/ada_layer_norm_grad_tiling_arch35.h"
#include "base/err_mgr.h"

using namespace ut_util;
using namespace std;
using namespace ge;

struct AdaLayerNormGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t blockSize = 0;
    int64_t vlFp32 = 0;
    bool isRegBase = false;
};

class AdaLayerNormGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdaLayerNormGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdaLayerNormGradTiling TearDown" << std::endl; }
};

// ErrorManager raw message helpers (replaces weak-symbol capture)
static std::vector<std::string> g_ezCodes;
static bool g_ezCodesLoaded = false;

static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    g_ezCodes.clear();
    g_ezCodesLoaded = false;
}

static void LoadEZCodes()
{
    if (g_ezCodesLoaded) {
        return;
    }
    g_ezCodes.clear();
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& e : errors) {
        g_ezCodes.push_back(e.error_id == nullptr ? std::string() : std::string(e.error_id.get()));
    }
    g_ezCodesLoaded = true;
}

static bool HasEZCode(const std::string& code)
{
    LoadEZCodes();
    for (const auto& id : g_ezCodes) {
        if (id == code) {
            return true;
        }
    }
    return false;
}

static int GetEZCodeCount()
{
    LoadEZCodes();
    return static_cast<int>(g_ezCodes.size());
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_000)
{
    gert::StorageShape input0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input1_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input2_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input3_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input4_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape output1_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output2_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 48}
                         })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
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
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 411);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 48);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_001)
{
    gert::StorageShape input0_shape = {{4, 16, 128}, {4, 16, 128}};
    gert::StorageShape input1_shape = {{4, 16, 128}, {4, 16, 128}};
    gert::StorageShape input2_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input3_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input4_shape = {{4, 128}, {4, 128}};
    gert::StorageShape input5_shape = {{128}, {128}};
    gert::StorageShape input6_shape = {{128}, {128}};
    gert::StorageShape output0_shape = {{4, 16, 128}, {4, 16, 128}};
    gert::StorageShape output1_shape = {{4, 128}, {4, 128}};
    gert::StorageShape output2_shape = {{4, 128}, {4, 128}};
    gert::StorageShape output3_shape = {{128}, {128}};
    gert::StorageShape output4_shape = {{128}, {128}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 48}
                         })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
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
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 211);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 48);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_002)
{
    gert::StorageShape input0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input1_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input2_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input3_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input4_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape output1_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output2_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 48}
                         })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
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
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 412);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 48);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_003)
{
    gert::StorageShape input0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input1_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape input2_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input3_shape = {{4, 16}, {4, 16}};
    gert::StorageShape input4_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{4, 16, 4096}, {4, 16, 4096}};
    gert::StorageShape output1_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output2_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 48}
                         })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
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
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 414);
    auto block_dim = tiling_context->GetBlockDim();
    ASSERT_EQ(block_dim, 48);
}

static constexpr uint64_t ASCEND_950_UB_SIZE = 245760;
static constexpr uint64_t ASCEND_950_CORE_NUM = 64;

static string Build950CompileInfoString(uint64_t ubSize = ASCEND_950_UB_SIZE)
{
    return R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
           std::to_string(ubSize) +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": )" +
           std::to_string(ASCEND_950_CORE_NUM) + R"(, "socVersion": "Ascend950"}
                          })";
}

static void SetAdaLayerNormGradPlatformResource(const string& compileInfoString, fe::PlatFormInfos& platformInfo)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, version);

    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo.SetPlatformRes("version", version);
}

// 950 (regbase / arch35) tiling runner: isRegBase=true selects AdaLayerNormGradArch35Tiling.
// Returns the tiling status, tiling key, block dim and workspace size of the selected template.
static void RunAdaLayerNormGrad950Tiling(gert::StorageShape& input0_shape, gert::StorageShape& input1_shape,
                                         gert::StorageShape& input2_shape, gert::StorageShape& input3_shape,
                                         gert::StorageShape& input4_shape, gert::StorageShape& input5_shape,
                                         gert::StorageShape& input6_shape, gert::StorageShape& output0_shape,
                                         gert::StorageShape& output1_shape, gert::StorageShape& output2_shape,
                                         gert::StorageShape& output3_shape, gert::StorageShape& output4_shape,
                                         ge::DataType dataType, ge::DataType gammaType, uint32_t tilingKeyExpect,
                                         uint32_t blockDimExpect, uint64_t workspaceExpect, uint64_t ubSize,
                                         ge::graphStatus expectStatus = ge::GRAPH_SUCCESS)
{
    auto compile_info_string = std::make_shared<string>(Build950CompileInfoString(ubSize));
    std::vector<char> compile_info_buf(compile_info_string->begin(), compile_info_string->end());
    compile_info_buf.push_back('\0');

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({compile_info_buf.data(), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    SetAdaLayerNormGradPlatformResource(*compile_info_string,
                                        *kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo());

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, gammaType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, gammaType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, dataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, gammaType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, gammaType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetAdaLayerNormGradPlatformResource(*compile_info_string, *tiling_context->GetPlatformInfo());

    ASSERT_EQ(tiling_func(tiling_context), expectStatus);
    if (expectStatus != ge::GRAPH_SUCCESS) {
        return;
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, tilingKeyExpect);
    ASSERT_EQ(tiling_context->GetBlockDim(), blockDimExpect);
    ASSERT_EQ(ws_size->GetSize(), 1U);
    const size_t* wsData = reinterpret_cast<const size_t*>(ws_size->GetData());
    // The expected total includes both the library workspace and the template-specific user workspace.
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tiling_context->GetPlatformInfo());
    ASSERT_EQ(wsData[0], static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) + workspaceExpect);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_cutn_batch_split)
{
    gert::StorageShape input0_shape = {{64, 1, 133}, {64, 1, 133}};
    gert::StorageShape input1_shape = {{64, 1, 133}, {64, 1, 133}};
    gert::StorageShape input2_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input3_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input4_shape = {{64, 133}, {64, 133}};
    gert::StorageShape input5_shape = {{133}, {133}};
    gert::StorageShape input6_shape = {{133}, {133}};
    gert::StorageShape output0_shape = {{64, 1, 133}, {64, 1, 133}};
    gert::StorageShape output1_shape = {{64, 133}, {64, 133}};
    gert::StorageShape output2_shape = {{64, 133}, {64, 133}};
    gert::StorageShape output3_shape = {{133}, {133}};
    gert::StorageShape output4_shape = {{133}, {133}};

    // batch-split (batch 64 >= coreNum 64) + cutN => tier1, fp32 => key 110, workspace = blockNum*colAlignV*2*4
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 110, 64, 64 * 136 * 2 * 4,
                                 ASCEND_950_UB_SIZE);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_cutn_row_split)
{
    gert::StorageShape input0_shape = {{40, 1, 133}, {40, 1, 133}};
    gert::StorageShape input1_shape = {{40, 1, 133}, {40, 1, 133}};
    gert::StorageShape input2_shape = {{40, 1, 1}, {40, 1, 1}};
    gert::StorageShape input3_shape = {{40, 1, 1}, {40, 1, 1}};
    gert::StorageShape input4_shape = {{40, 133}, {40, 133}};
    gert::StorageShape input5_shape = {{133}, {133}};
    gert::StorageShape input6_shape = {{133}, {133}};
    gert::StorageShape output0_shape = {{40, 1, 133}, {40, 1, 133}};
    gert::StorageShape output1_shape = {{40, 133}, {40, 133}};
    gert::StorageShape output2_shape = {{40, 133}, {40, 133}};
    gert::StorageShape output3_shape = {{133}, {133}};
    gert::StorageShape output4_shape = {{133}, {133}};

    // batch 40 < coreNum 64, row 40 < coreNum 64 => blockNum=row=40, cutN row-split => tier2 => key 210,
    // workspace = blockNum*colAlignV*(2+2*batch)*4
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 210, 40, 40 * 136 * (2 + 2 * 40) * 4,
                                 ASCEND_950_UB_SIZE);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_cutd_batch_split)
{
    gert::StorageShape input0_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape input1_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape input2_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input3_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input4_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape output1_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape output2_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    // CutD batch split uses 64 cores and writes column gradients directly to the outputs.
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 310, 64, 0, ASCEND_950_UB_SIZE);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_cutd_row_split)
{
    gert::StorageShape input0_shape = {{1, 1, 4096}, {1, 1, 4096}};
    gert::StorageShape input1_shape = {{1, 1, 4096}, {1, 1, 4096}};
    gert::StorageShape input2_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input3_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input4_shape = {{1, 4096}, {1, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{1, 1, 4096}, {1, 1, 4096}};
    gert::StorageShape output1_shape = {{1, 4096}, {1, 4096}};
    gert::StorageShape output2_shape = {{1, 4096}, {1, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    // One row computes the input gradient while 64 cores share the 4096 columns without user workspace.
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 410, 64, 0, ASCEND_950_UB_SIZE);
}

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_cutd_dinner_length_reject)
{
    gert::StorageShape input0_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape input1_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape input2_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input3_shape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape input4_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape input5_shape = {{4096}, {4096}};
    gert::StorageShape input6_shape = {{4096}, {4096}};
    gert::StorageShape output0_shape = {{64, 1, 4096}, {64, 1, 4096}};
    gert::StorageShape output1_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape output2_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape output3_shape = {{4096}, {4096}};
    gert::StorageShape output4_shape = {{4096}, {4096}};

    // UB too small for even a single cutD chunk => dInnerLength < B32_ALIGN_FACTOR => reject
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 0, 0, 0, 1024, ge::GRAPH_FAILED);
    EXPECT_TRUE(HasEZCode("EZ9999"));
    EXPECT_EQ(GetEZCodeCount(), 1);

    InitErrMgr();
    RunAdaLayerNormGrad950Tiling(input0_shape, input1_shape, input2_shape, input3_shape, input4_shape, input5_shape,
                                 input6_shape, output0_shape, output1_shape, output2_shape, output3_shape,
                                 output4_shape, ge::DT_FLOAT, ge::DT_FLOAT, 0, 0, 0, 2180, ge::GRAPH_FAILED);
    EXPECT_TRUE(HasEZCode("EZ0026"));
    EXPECT_EQ(GetEZCodeCount(), 1);
}

// Direct construction of the arch35 tiling class so the defensive rejection branches
// (row<1 / col<1 / blockNum<1) can be exercised without the base shape-attribute gate.
class TestAdaLayerNormGradArch35Tiling : public optiling::AdaLayerNormGradArch35Tiling {
public:
    using optiling::AdaLayerNormGradArch35Tiling::AdaLayerNormGradArch35Tiling;
    ge::graphStatus RunDoOpTiling() { return DoOpTiling(); }
    optiling::ParamsAdaLayerNormGrad& Params() { return commonParams; }
};

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_arch35_reject_row_col_blocknum)
{
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    auto compile_info_string = std::make_shared<string>(Build950CompileInfoString());
    SetAdaLayerNormGradPlatformResource(*compile_info_string, platform_info);
    AdaLayerNormGradCompileInfo compile_info;

    // Valid arch35 input contract so DoOpTiling's scale / rstd / mean shape checks pass and the
    // row<1 / col<1 defensive branches are actually reached (the faker still needs real input tensors
    // or GetInputShape(index) dereferences a null input pointer).
    gert::StorageShape input0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input1_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input2_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input3_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input4_shape = {{1, 133}, {1, 133}};
    gert::StorageShape input5_shape = {{133}, {133}};
    gert::StorageShape input6_shape = {{133}, {133}};
    gert::StorageShape output0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape output1_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output2_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output3_shape = {{133}, {133}};
    gert::StorageShape output4_shape = {{133}, {133}};

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    SetAdaLayerNormGradPlatformResource(*compile_info_string, *tiling_context->GetPlatformInfo());

    TestAdaLayerNormGradArch35Tiling tiling(tiling_context);
    auto& params = tiling.Params();
    params.isRegBase = true;
    params.dyDtype = ge::DataType::DT_FLOAT;
    params.coreNum = ASCEND_950_CORE_NUM;
    params.ubSizePlatForm = ASCEND_950_UB_SIZE;
    params.batchSize = 1;
    params.seqSize = 1;

    params.rowSize = 1;
    params.colSize = 133;
    ASSERT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_SUCCESS);
    for (size_t index : {2U, 3U, 4U}) { // rstd, mean, scale
        SCOPED_TRACE(index);
        auto slot = holder.GetContext<gert::KernelContext>()->MutableInput(index);
        auto& shape = slot->GetValue<void*>();
        auto savedShape = shape;
        shape = nullptr;
        EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);
        shape = savedShape;
    }

    // row < 1 rejection
    params.rowSize = 0;
    params.colSize = 133;
    EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);

    // col < 1 rejection
    params.rowSize = 1;
    params.colSize = 0;
    EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);

    // blockNum < 1 guard: with row>=1/col>=1 the core-split always yields blockNum>=1 (batch-split or
    // row-split both keep blockNum>=CeilDiv(1,..)), so the only shape that can drive blockNum to 0 is
    // row=0, which is already rejected by the row<1 guard above; exercising the same guard path here.
    params.rowSize = 0;
    params.colSize = 133;
    EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);
}

// namespace error_message

// Verify internal error reporting only for the test that injects an invalid platform UB size.
class ADA_LAYER_NORM_GRADNoEz9999Check : public testing::EmptyTestEventListener {
public:
    void OnTestStart(const testing::TestInfo& test_info) override
    {
        InitErrMgr();
        (void)error_message::GetErrMgrErrorMessage(); // 清除上一用例残留捕获, 避免多算子联合UT下跨套件级联误判
    }
    void OnTestEnd(const testing::TestInfo& test_info) override
    {
        // 只守护本文件的测试套件, 框架层或其他算子用例的EZ9999不跨套件追责
        static const char* const guardedSuites[] = {"AdaLayerNormGradTiling"};
        bool guarded = false;
        for (const char* s : guardedSuites) {
            if (std::string(test_info.test_suite_name()) == s) {
                guarded = true;
                break;
            }
        }
        if (!guarded) {
            return;
        }
        if (HasEZCode("EZ9999")) {
            ADD_FAILURE() << "EZ9999 captured during test [" << test_info.name() << "] in " << test_info.file();
        }
    }
};
static const auto _inst_ADA_LAYER_NORM_GRAD = []() {
    testing::UnitTest::GetInstance()->listeners().Append(new ADA_LAYER_NORM_GRADNoEz9999Check());
    return 0;
}();

TEST_F(AdaLayerNormGradTiling, ada_layer_norm_grad_tiling_950_rank_upper_bound)
{
    gert::StorageShape gamma = {{133}, {133}};
    for (size_t rank : {8U, 9U}) {
        gert::StorageShape dy;
        gert::StorageShape stats;
        for (size_t axis = 0; axis < rank; ++axis) {
            int64_t statDim = axis == 0 ? 64 : 1;
            int64_t dyDim = axis == rank - 1 ? 133 : statDim;
            dy.MutableOriginShape().AppendDim(dyDim);
            dy.MutableStorageShape().AppendDim(dyDim);
            stats.MutableOriginShape().AppendDim(statDim);
            stats.MutableStorageShape().AppendDim(statDim);
        }
        // The singleton sequence axis allows scale to use the full dy shape.
        RunAdaLayerNormGrad950Tiling(dy, dy, stats, stats, dy, gamma, gamma, dy, dy, dy, gamma, gamma, ge::DT_FLOAT,
                                     ge::DT_FLOAT, 110, 64, 64 * 136 * 2 * 4, ASCEND_950_UB_SIZE,
                                     rank == 8 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    }
}

TEST_F(AdaLayerNormGradTiling, reject_mismatched_dy_and_x)
{
    gert::StorageShape dy = {{2, 3, 8}, {2, 3, 8}};
    gert::StorageShape x = {{3, 2, 8}, {3, 2, 8}};
    gert::StorageShape stats = {{2, 3, 1}, {2, 3, 1}};
    gert::StorageShape scale = {{2, 8}, {2, 8}};
    gert::StorageShape gamma = {{8}, {8}};

    RunAdaLayerNormGrad950Tiling(dy, x, stats, stats, scale, gamma, gamma, dy, scale, scale, gamma, gamma, ge::DT_FLOAT,
                                 ge::DT_FLOAT, 0, 0, 0, ASCEND_950_UB_SIZE, ge::GRAPH_FAILED);
}

// 直接子类化 Common/MergeBS 模板以驱动 DoOpTiling 的行长超限分支(上报 EZ0012)
class TestAdaLayerNormGradCommonTiling : public optiling::AdaLayerNormGradCommonTiling {
public:
    using optiling::AdaLayerNormGradCommonTiling::AdaLayerNormGradCommonTiling;
    ge::graphStatus RunDoOpTiling() { return DoOpTiling(); }
    optiling::ParamsAdaLayerNormGrad& Params() { return commonParams; }
};

class TestAdaLayerNormGradMergeBSCommonTiling : public optiling::AdaLayerNormGradMergeBSCommonTiling {
public:
    using optiling::AdaLayerNormGradMergeBSCommonTiling::AdaLayerNormGradMergeBSCommonTiling;
    ge::graphStatus RunDoOpTiling() { return DoOpTiling(); }
    optiling::ParamsAdaLayerNormGrad& Params() { return commonParams; }
};

TEST_F(AdaLayerNormGradTiling, err_tiling_prepare_core_num_zero)
{
    // TilingPrepare 阶段 CORE_NUM=0 -> 内部状态类失败 -> OP_LOGE 自带 EZ9999 内部错误码
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaLayerNormGradCompileInfo compile_info;

    std::string op_type("AdaLayerNormGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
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

    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
    // 用例结束前清除 EZ9999 捕获, 避免触发文件级 NoEz9999 监听器(与本文件既有用例的处理方式一致)
    InitErrMgr();
}

TEST_F(AdaLayerNormGradTiling, err_do_op_tiling_row_too_large_common)
{
    // 可用 UB 放不下一行数据: 用户可感知的输入校验失败, 上报 EZ0012(注册项含完整 Solution)
    gert::StorageShape input0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input1_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input2_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input3_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input4_shape = {{1, 133}, {1, 133}};
    gert::StorageShape input5_shape = {{133}, {133}};
    gert::StorageShape input6_shape = {{133}, {133}};
    gert::StorageShape output0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape output1_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output2_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output3_shape = {{133}, {133}};
    gert::StorageShape output4_shape = {{133}, {133}};
    AdaLayerNormGradCompileInfo compile_info;
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    TestAdaLayerNormGradCommonTiling tiling(holder.GetContext<gert::TilingContext>());
    auto& params = tiling.Params();
    params.dyDtype = ge::DataType::DT_FLOAT;
    params.coreNum = 8;
    params.ubSizePlatForm = 512; // 远小于一行数据所需, 驱动 ubFormer<=0 分支
    params.batchSize = 1;
    params.seqSize = 1;
    params.rowSize = 1;
    params.colSize = 133;
    EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);
}

TEST_F(AdaLayerNormGradTiling, err_do_op_tiling_row_too_large_merge_bs)
{
    // 同上, 覆盖 MergeBS Common 模板的行长超限分支(EZ0012)
    gert::StorageShape input0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input1_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape input2_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input3_shape = {{1, 1, 1}, {1, 1, 1}};
    gert::StorageShape input4_shape = {{1, 133}, {1, 133}};
    gert::StorageShape input5_shape = {{133}, {133}};
    gert::StorageShape input6_shape = {{133}, {133}};
    gert::StorageShape output0_shape = {{1, 1, 133}, {1, 1, 133}};
    gert::StorageShape output1_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output2_shape = {{1, 133}, {1, 133}};
    gert::StorageShape output3_shape = {{133}, {133}};
    gert::StorageShape output4_shape = {{133}, {133}};
    AdaLayerNormGradCompileInfo compile_info;
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaLayerNormGrad")
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&input0_shape, &input1_shape, &input2_shape, &input3_shape, &input4_shape,
                                    &input5_shape, &input6_shape})
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape, &output3_shape, &output4_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    TestAdaLayerNormGradMergeBSCommonTiling tiling(holder.GetContext<gert::TilingContext>());
    auto& params = tiling.Params();
    params.dyDtype = ge::DataType::DT_FLOAT;
    params.coreNum = 8;
    params.ubSizePlatForm = 512;
    params.batchSize = 1;
    params.seqSize = 1;
    params.rowSize = 1;
    params.colSize = 133;
    EXPECT_EQ(tiling.RunDoOpTiling(), ge::GRAPH_FAILED);
}
