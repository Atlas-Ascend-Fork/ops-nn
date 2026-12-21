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
#include <gtest/gtest.h>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "base/err_mgr.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class RmsNormGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormGradTiling TearDown" << std::endl; }
};
struct RmsNormCompileInfo {};

// 对应 RmsNormGradRegbaseDxTilingData 的序列化前缀，用于校验原始 tiling 数据。
struct RmsNormGradRegbaseDxTilingDataForUt {
    int64_t rows;
    int64_t cols;
    int64_t blockFactorDx;
    int64_t bodyPart;
    int64_t usedCoreNumDx;
};

// RmsNormGradRegbaseTilingData（int64 加宽后）的布局镜像，用于读回断言。
struct RmsNormGradRegbaseTilingDataForUt {
    RmsNormGradRegbaseDxTilingDataForUt dxTilingData;
    int64_t tailCoreNumDG;
    int64_t colsPerCoreDG;
    int64_t colsLastCoreDG;
    int64_t colsPerTailCoreDG;
    int64_t rowsPerUBDG;
    int32_t powerofTwoValueDG;
    int64_t rowsTailDG;
    int64_t totalBlockCountDG;
    int64_t mainBlockCountDG;
    int64_t tailBlockCountwithPadDG;
    int64_t powerOfTwoBlockCountDG;
    int64_t tailBlockCountWithoutPadDG;
    int32_t binaryAddKDG;
    uint32_t usedCoreNumDG;
    uint32_t blockSize;
    uint32_t vlFp32;
    uint32_t isFullLoad;
    uint32_t isMultiColset;
};

struct RmsNormGradEmptyTilingDataForUt {
    uint32_t usedCoreNumDG;
    uint64_t colsPerCoreDG;
    uint64_t cols;
    uint32_t ubSize;
    uint64_t colsPerUBDG;
    uint64_t coreUbBlockCount;
    uint64_t tailUbCols;
    uint64_t lastCoreBlockCount;
    uint64_t lastCoreTailUbCols;
    uint64_t colsLastCoreDG;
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

// 在错误原始消息中检索锚定文本，用于区分同一 EZ 码下的不同检查分支（GetErrMgrRawErrorMessages
// 一次性读取，每用例仅可消费一次）。
static bool RawErrorTextContains(const std::string& needle)
{
    for (const auto& e : error_message::GetErrMgrRawErrorMessages()) {
        std::string combined;
        if (e.error_message != nullptr) {
            combined += e.error_message.get();
        }
        if (e.possible_cause != nullptr) {
            combined += e.possible_cause.get();
        }
        for (const auto& v : e.args_value) {
            if (v != nullptr) {
                combined += v.get();
            }
        }
        if (combined.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input1_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{16}, {16}};
    gert::StorageShape out_shape = {{16, 16}, {16, 16}};
    gert::StorageShape out1_shape = {{16}, {16}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape input1_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{12288}, {12288}};
    gert::StorageShape out_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape out1_shape = {{12288}, {12288}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_error_core_num)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape input1_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{12288}, {12288}};
    gert::StorageShape out_shape = {{16, 12288}, {16, 12288}};
    gert::StorageShape out1_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // auto tiling_key = tiling_context->GetTilingKey();
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_003_bf16)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{130, 16}, {130, 16}};
    gert::StorageShape input1_shape = {{130, 16}, {130, 16}};
    gert::StorageShape input2_shape = {{130}, {130}};
    gert::StorageShape input3_shape = {{16}, {16}};
    gert::StorageShape out_shape = {{130, 16}, {130, 16}};
    gert::StorageShape out1_shape = {{16}, {16}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_004_bf16)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 12290}, {16, 12290}};
    gert::StorageShape input1_shape = {{16, 12290}, {16, 12290}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{12290}, {12290}};
    gert::StorageShape out_shape = {{16, 12290}, {16, 12290}};
    gert::StorageShape out1_shape = {{12290}, {12290}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_error_core_num_1)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape input1_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{3000}, {3000}};
    gert::StorageShape out_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape out1_shape = {{3000}, {3000}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // auto tiling_key = tiling_context->GetTilingKey();
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_err_shape_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input1_shape = {{14, 14}, {14, 14}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{16}, {16}};
    gert::StorageShape out_shape = {{16, 16}, {16, 16}};
    gert::StorageShape out1_shape = {{16}, {16}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_err_shape_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input1_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input2_shape = {{10}, {10}};
    gert::StorageShape input3_shape = {{16}, {16}};
    gert::StorageShape out_shape = {{16, 16}, {16, 16}};
    gert::StorageShape out1_shape = {{16}, {16}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_err_shape_003)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input1_shape = {{16, 16}, {16, 16}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{10}, {10}};
    gert::StorageShape out_shape = {{16, 16}, {16, 16}};
    gert::StorageShape out1_shape = {{16}, {16}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_small_rstd)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 1, 12288}, {16, 1, 12288}};
    gert::StorageShape input1_shape = {{16, 1, 12288}, {16, 1, 12288}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{12288}, {12288}};
    gert::StorageShape out_shape = {{16, 1, 12288}, {16, 1, 12288}};
    gert::StorageShape out1_shape = {{12288}, {12288}};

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

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_regbase_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape input1_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape input2_shape = {{16}, {16}};
    gert::StorageShape input3_shape = {{3000}, {3000}};
    gert::StorageShape out_shape = {{16, 3000}, {16, 3000}};
    gert::StorageShape out1_shape = {{3000}, {3000}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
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

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_regbase_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{512, 8192}, {512, 8192}};
    gert::StorageShape input1_shape = {{512, 8192}, {512, 8192}};
    gert::StorageShape input2_shape = {{512}, {512}};
    gert::StorageShape input3_shape = {{8192}, {8192}};
    gert::StorageShape out_shape = {{512, 8192}, {512, 8192}};
    gert::StorageShape out1_shape = {{8192}, {8192}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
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

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_empty_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input1_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{710}, {710}};
    gert::StorageShape out_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape out1_shape = {{710}, {710}};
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
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_empty_tiling_002)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{630, 0, 9000}, {630, 0, 9000}};
    gert::StorageShape input1_shape = {{630, 0, 9000}, {630, 0, 9000}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{9000}, {9000}};
    gert::StorageShape out_shape = {{630, 0, 9000}, {630, 0, 9000}};
    gert::StorageShape out1_shape = {{9000}, {9000}};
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
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_empty_tiling_003)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{630, 0, 20000000}, {630, 0, 20000000}};
    gert::StorageShape input1_shape = {{630, 0, 20000000}, {630, 0, 20000000}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{20000000}, {20000000}};
    gert::StorageShape out_shape = {{630, 0, 20000000}, {630, 0, 20000000}};
    gert::StorageShape out1_shape = {{20000000}, {20000000}};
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
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_regbase_bigm_001)
{
    // dlog_setlevel(0, 0, 1);
    gert::StorageShape input_shape = {{4096, 30}, {4096, 30}};
    gert::StorageShape input1_shape = {{4096, 30}, {4096, 30}};
    gert::StorageShape input2_shape = {{4096}, {4096}};
    gert::StorageShape input3_shape = {{30}, {30}};
    gert::StorageShape out_shape = {{4096, 30}, {4096, 30}};
    gert::StorageShape out1_shape = {{30}, {30}};

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "socVersion": "Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info

    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel(0, 3, 0);
}

static std::string regbase_compile_info_950 = R"({
  "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                    "Intrinsic_fix_pipe_l0c2out": false,
                    "Intrinsic_data_move_l12ub": true,
                    "Intrinsic_data_move_l0c2ub": true,
                    "Intrinsic_data_move_out2l1_nd2nz": false,
                    "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                    "CORE_NUM": 64, "socVersion": "Ascend950"}
                    })";

static void SetupRegbasePlatformInfo(fe::PlatFormInfos& platform_info, map<string, string>& soc_infos,
                                     map<string, string>& aicore_spec, map<string, string>& intrinsics,
                                     map<string, string>& soc_version)
{
    GetPlatFormInfos(regbase_compile_info_950.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    platform_info.Init();
}

static void SetupRegbaseTilingParseContext(gert::KernelRunContextHolder& kernel_holder,
                                           fe::PlatFormInfos& platform_info, map<string, string>& soc_infos,
                                           map<string, string>& aicore_spec, map<string, string>& intrinsics,
                                           map<string, string>& soc_version, map<string, string>& npuarchs)
{
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
}

static void SetupRegbaseTilingContext(gert::KernelRunContextHolder& holder, map<string, string>& soc_infos,
                                      map<string, string>& aicore_spec, map<string, string>& intrinsics,
                                      map<string, string>& npuarchs)
{
    auto* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
}

static void CheckLargeRowTiling(const std::string& soc, const std::string& arch, int64_t rows, int64_t cols,
                                bool expectSuccess, int coreNum = 64)
{
    SCOPED_TRACE(soc + " rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
    gert::StorageShape x = {{rows, cols}, {rows, cols}};
    gert::StorageShape rstd = {{rows, 1}, {rows, 1}};
    gert::StorageShape gamma = {{cols}, {cols}};
    std::string compileInfoString = regbase_compile_info_950;
    compileInfoString.replace(compileInfoString.find("Ascend950"), std::string("Ascend950").size(), soc);
    if (coreNum != 64) {
        compileInfoString.replace(compileInfoString.find("\"CORE_NUM\": 64"), std::string("\"CORE_NUM\": 64").size(),
                                  "\"CORE_NUM\": " + std::to_string(coreNum));
    }
    map<string, string> socInfos, aicoreSpec, intrinsics, socVersion;
    map<string, string> npuarchs = {{"NpuArch", arch}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    fe::PlatFormInfos platform;
    platform.Init();
    RmsNormCompileInfo compileInfo;
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad");
    ASSERT_NE(impl, nullptr);
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platform)})
                           .Outputs({&compileInfo})
                           .Build();
    SetupRegbaseTilingParseContext(parseHolder, platform, socInfos, aicoreSpec, intrinsics, socVersion, npuarchs);
    ASSERT_EQ(impl->tiling_parse(parseHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto data = gert::TilingData::CreateCap(8192);
    auto workspace = gert::ContinuousVector::Create<size_t>(8);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RmsNormGrad")
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&x, &x, &rstd, &gamma})
                      .OutputShapes({&x, &gamma})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(data.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    SetupRegbaseTilingContext(holder, socInfos, aicoreSpec, intrinsics, npuarchs);
    auto* context = holder.GetContext<gert::TilingContext>();
    const auto status = impl->tiling(context);
    if (!expectSuccess) {
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    if (arch != "3510") {
        return;
    }
    if (rows == 0) {
        EXPECT_EQ(context->GetTilingKey(), 8000UL);
        const auto* emptyRaw = reinterpret_cast<const RmsNormGradEmptyTilingDataForUt*>(
            context->GetRawTilingData()->GetData());
        EXPECT_EQ(emptyRaw->cols, static_cast<uint64_t>(cols));
        EXPECT_LE(emptyRaw->colsPerUBDG, static_cast<uint64_t>(emptyRaw->ubSize) / 8U);
        return;
    }
    // 模板路由断言：cols 超过 bigM 接管门限（vlFp32(64)*cores/2）时由 regbase(7000 族)
    // 处理；否则 bigM(9000 族)接走。两族 tilingData 结构不同，仅对 regbase 用例镜像读
    // 序列化字段。
    const uint64_t key = context->GetTilingKey();
    if (cols > 32LL * coreNum) {
        ASSERT_TRUE(key >= 7000 && key <= 7011) << "expected the regbase template, key=" << key;
        const auto* raw = reinterpret_cast<const RmsNormGradRegbaseDxTilingDataForUt*>(
            context->GetRawTilingData()->GetData());
        EXPECT_EQ(raw->rows, rows);
        EXPECT_EQ(raw->cols, cols);
    } else {
        ASSERT_TRUE(key == 9000 || key == 9010) << "expected the bigM template, key=" << key;
    }
}

TEST_F(RmsNormGradTiling, regbase_large_rows_uint32_boundaries)
{
    for (const int64_t rows : {4294967295LL, 4294967296LL, 4294967297LL, 8589934592LL}) {
        CheckLargeRowTiling("Ascend950", "3510", rows, 1, true);
        CheckLargeRowTiling("Ascend950", "3510", rows, 2304, true);
    }
    CheckLargeRowTiling("Ascend950", "3510", 9223372036854775807LL, 1, true, 1);
    CheckLargeRowTiling("Ascend950", "3510", 0, 1, true);
}

TEST_F(RmsNormGradTiling, regbase_rejects_total_element_overflow)
{
    // Rows and columns fit their counters individually, but their product exceeds int64.
    CheckLargeRowTiling("Ascend950", "3510", 4611686018427387904LL, 4, false);
    EXPECT_TRUE(RawErrorTextContains("The element count of dy must not exceed INT64_MAX"));
}

TEST_F(RmsNormGradTiling, regbase_rejects_dgamma_ub_budget_overflow)
{
    // rows * (24*vlFp32_+8) bytes per row overflows the int64 dgamma UB budget arithmetic
    // long before any UB could hold the input; must reject cleanly instead of wrapping
    // into a bogus full-load decision. The bigM template (priority 100) only takes
    // cols <= vlFp32_*cores/2, so CORE_NUM=16 lowers its gate to 512 and forces these
    // wide-column cases onto the regbase template where the budget guard lives.
    CheckLargeRowTiling("Ascend950", "3510", 7000000000000000LL, 1025, false, 16);
    CheckLargeRowTiling("Ascend950", "3510", 6000000000000000LL, 1536, false, 16);
    EXPECT_TRUE(RawErrorTextContains("dgamma UB budget limit"));
    // Just below the budget bound the tiling still succeeds and serializes 64-bit rows.
    CheckLargeRowTiling("Ascend950", "3510", 5900000000000000LL, 1025, true, 16);
}

TEST_F(RmsNormGradTiling, regbase_large_cols_beyond_uint32)
{
    // Column counts beyond UINT32_MAX ride the 64-element chunk machinery (isMultiColset
    // route) with int64 GM offsets; the empty path writes dgamma across the full column
    // span, so rows=0 with huge cols exercises the int64 empty-kernel offsets (key 8000).
    CheckLargeRowTiling("Ascend950", "3510", 1, 4294967296LL, true);
    CheckLargeRowTiling("Ascend950", "3510", 1, 4294967297LL, true);
    CheckLargeRowTiling("Ascend950", "3510", 1, 8589934592LL, true);
    CheckLargeRowTiling("Ascend950", "3510", 0, 4294967296LL, true);
    // A2/A3 keep the shared uint32 column cap via UpdateShapeInfo.
    CheckLargeRowTiling("Ascend910B", "2201", 1, 4294967296LL, false);
}

TEST_F(RmsNormGradTiling, regbase_rejects_cols_at_int64_ceiling)
{
    // Column counts near INT64_MAX overflow the downstream ceil-by-small-b arithmetic
    // (cols_sets_ (cols_+vl-1), shared CeilDiv(a+b-1) forms in the dx bodyPart loop and
    // the empty tiling); the entry caps gamma at INT64_MAX/2 to keep every downstream
    // addition clear of int64 wrap, mirroring the dgamma UB budget guard for rows.
    CheckLargeRowTiling("Ascend950", "3510", 1, 9223372036854775807LL, false);
    CheckLargeRowTiling("Ascend950", "3510", 1, 4611686018427387904LL, false);
    EXPECT_TRUE(RawErrorTextContains("must not exceed INT64_MAX/2"));
    // Empty-tensor path bypasses the non-empty entry product check and enforces the same
    // INT64_MAX/2 cap in RmsNormGradEmptyTiling::CalcRowsAndCols; also check low-core
    // (CORE_NUM=2) to ensure full-load UB comparison does not wrap uint64.
    CheckLargeRowTiling("Ascend950", "3510", 0, 4611686018427387904LL, false);
    EXPECT_TRUE(RawErrorTextContains("must not exceed INT64_MAX/2"));
    CheckLargeRowTiling("Ascend950", "3510", 0, 4611686018427387903LL, true);
    CheckLargeRowTiling("Ascend950", "3510", 0, 4611686018427387903LL, true, 2);
    // A count below every layer's cap (entry ceiling and the dx Split-D tree
    // capacity below) still computes and serializes the 64-bit column count.
    CheckLargeRowTiling("Ascend950", "3510", 1, 68719476736LL, true);
}

TEST_F(RmsNormGradTiling, regbase_rejects_split_d_reduction_tree_overflow)
{
    // The dx Split-D kernel folds column sums through a fixed three-level
    // accumulator (256 entries per level, no fold-out at the top): one chunk is
    // UB_FACTOR_DX_SPLIT_D=4096 columns, so the tree saturates at 256^3*4096 =
    // 2^36 bodyPart_ columns. cols=2^37 keeps bodyPart_ at exactly 2^36
    // (boundary-safe); cols=2^37+1 already pushes bodyPart_ to 2^37 and must be
    // rejected instead of silently overflowing the top level into tmpSumBuf_.
    CheckLargeRowTiling("Ascend950", "3510", 1, 137438953472LL, true);
    CheckLargeRowTiling("Ascend950", "3510", 1, 137438953473LL, false);
    CheckLargeRowTiling("Ascend950", "3510", 1, 137438953474LL, false);
    EXPECT_TRUE(RawErrorTextContains("Split-D reduction tree"));
}

TEST_F(RmsNormGradTiling, regbase_large_rows_preserves_a2_a3_limits)
{
    for (const std::string soc : {"Ascend910B", "Ascend910_93"}) {
        CheckLargeRowTiling(soc, "2201", 64, 16, true);
        CheckLargeRowTiling(soc, "2201", 4294967296LL, 16, false);
        CheckLargeRowTiling(soc, "2201", 4294967297LL, 16, false);
    }
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_fullload_nosplit_fp16)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_ub_bisection_nosplit_fp16)
{
    gert::StorageShape dy_shape = {{256, 128}, {256, 128}};
    gert::StorageShape x_shape = {{256, 128}, {256, 128}};
    gert::StorageShape rstd_shape = {{256}, {256}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{256, 128}, {256, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_fullload_splitd_fp16)
{
    gert::StorageShape dy_shape = {{8, 8192}, {8, 8192}};
    gert::StorageShape x_shape = {{8, 8192}, {8, 8192}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{8192}, {8192}};
    gert::StorageShape dx_shape = {{8, 8192}, {8, 8192}};
    gert::StorageShape dgamma_shape = {{8192}, {8192}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_fullload_splitd_body_part_fp16)
{
    gert::StorageShape dy_shape = {{8, 8193}, {8, 8193}};
    gert::StorageShape x_shape = {{8, 8193}, {8, 8193}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{8193}, {8193}};
    gert::StorageShape dx_shape = {{8, 8193}, {8, 8193}};
    gert::StorageShape dgamma_shape = {{8193}, {8193}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto rawTilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    RmsNormGradRegbaseDxTilingDataForUt dxTilingData{};
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(dxTilingData));
    ASSERT_EQ(memcpy_s(&dxTilingData, sizeof(dxTilingData), rawTilingData->GetData(), sizeof(dxTilingData)), EOK);
    EXPECT_EQ(dxTilingData.bodyPart, 8192);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_ub_bisection_splitd_fp16)
{
    gert::StorageShape dy_shape = {{256, 8192}, {256, 8192}};
    gert::StorageShape x_shape = {{256, 8192}, {256, 8192}};
    gert::StorageShape rstd_shape = {{256}, {256}};
    gert::StorageShape gamma_shape = {{8192}, {8192}};
    gert::StorageShape dx_shape = {{256, 8192}, {256, 8192}};
    gert::StorageShape dgamma_shape = {{8192}, {8192}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_fullload_nosplit_bf16)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_fullload_nosplit_fp32)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_multi_colset_fp16)
{
    gert::StorageShape dy_shape = {{8, 4096}, {8, 4096}};
    gert::StorageShape x_shape = {{8, 4096}, {8, 4096}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{4096}, {4096}};
    gert::StorageShape dx_shape = {{8, 4096}, {8, 4096}};
    gert::StorageShape dgamma_shape = {{4096}, {4096}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_dy_x_mismatch)
{
    gert::StorageShape dy_shape = {{16, 128}, {16, 128}};
    gert::StorageShape x_shape = {{16, 64}, {16, 64}};
    gert::StorageShape rstd_shape = {{16}, {16}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{16, 128}, {16, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_dtype_mismatch)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_invalid_dtype_int32)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_invalid_format)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_rstd_dtype_not_float)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_dx_dy_dtype_mismatch)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_gamma_dtype_invalid)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_dgamma_dtype_not_float)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// regbase 路径校验 rstd 元素数必须等于 x 的行数 M；
// 缺失该检查时 8 维 rstd 等元素数不符的形状会通过 tiling 并上板执行。
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_rstd_numel_mismatch)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{5}, {5}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// Regbase rejects products exceeding int64 before multiplication.
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_rows_product_overflow)
{
    gert::StorageShape dy_shape = {{4611686018427387908, 4, 128}, {4611686018427387908, 4, 128}};
    gert::StorageShape x_shape = {{4611686018427387908, 4, 128}, {4611686018427387908, 4, 128}};
    gert::StorageShape rstd_shape = {{4611686018427387908, 4}, {4611686018427387908, 4}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{4611686018427387908, 4, 128}, {4611686018427387908, 4, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    EXPECT_TRUE(RawErrorTextContains("leading dims of dy"));
}

// Regbase rejects rstd element counts exceeding int64 before multiplication.
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_rstd_numel_product_overflow)
{
    gert::StorageShape dy_shape = {{8, 128}, {8, 128}};
    gert::StorageShape x_shape = {{8, 128}, {8, 128}};
    gert::StorageShape rstd_shape = {{8, 4611686018427387908}, {8, 4611686018427387908}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape dx_shape = {{8, 128}, {8, 128}};
    gert::StorageShape dgamma_shape = {{128}, {128}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    EXPECT_TRUE(RawErrorTextContains("element count of rstd"));
}

// gamma 列数乘积超 UINT32_MAX：共享入口预检显式拒绝，锚定 reason 确认命中预检分支。
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_gamma_cols_product_overflow)
{
    gert::StorageShape dy_shape = {{8, 4611686018427387908, 4}, {8, 4611686018427387908, 4}};
    gert::StorageShape x_shape = {{8, 4611686018427387908, 4}, {8, 4611686018427387908, 4}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    gert::StorageShape gamma_shape = {{4611686018427387908, 4}, {4611686018427387908, 4}};
    gert::StorageShape dx_shape = {{8, 4611686018427387908, 4}, {8, 4611686018427387908, 4}};
    gert::StorageShape dgamma_shape = {{4611686018427387908, 4}, {4611686018427387908, 4}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    EXPECT_TRUE(RawErrorTextContains("element count of gamma"));
}

// 空张量路径此前不校验输出 dtype，非 FP32 dgammaOut 放行后按
// 4 字节元素写入存在越界写风险；补充 dgammaOut==FLOAT、dxOut==dy 校验。
TEST_F(RmsNormGradTiling, rms_norm_grad_empty_err_dgamma_dtype_not_float)
{
    gert::StorageShape input_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input1_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{710}, {710}};
    gert::StorageShape out_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape out1_shape = {{710}, {710}};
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
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_deterministic)
{
    gert::StorageShape dy_shape = {{16, 16}, {16, 16}};
    gert::StorageShape x_shape = {{16, 16}, {16, 16}};
    gert::StorageShape rstd_shape = {{16}, {16}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{16, 16}, {16, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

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

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(1)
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
}

TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_large_d_tail_core)
{
    gert::StorageShape dy_shape = {{41, 8192}, {41, 8192}};
    gert::StorageShape x_shape = {{41, 8192}, {41, 8192}};
    gert::StorageShape rstd_shape = {{41}, {41}};
    gert::StorageShape gamma_shape = {{8192}, {8192}};
    gert::StorageShape dx_shape = {{41, 8192}, {41, 8192}};
    gert::StorageShape dgamma_shape = {{8192}, {8192}};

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

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
}

// Regbase must preserve 2^32 rows and select a computing kernel, not the empty kernel.
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_accepts_uint32_row_overflow)
{
    gert::StorageShape dy_shape = {{65536, 65536, 16}, {65536, 65536, 16}};
    gert::StorageShape x_shape = {{65536, 65536, 16}, {65536, 65536, 16}};
    gert::StorageShape rstd_shape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{65536, 65536, 16}, {65536, 65536, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

    // Ascend950 regbase platform; the serialized row count must remain 64-bit.
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_NE(tiling_context->GetTilingKey(), 8000UL);
    auto raw = tiling_context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    const auto* data = reinterpret_cast<const RmsNormGradRegbaseDxTilingDataForUt*>(raw->GetData());
    EXPECT_EQ(data->rows, 4294967296LL);
    EXPECT_EQ(data->cols, 16);
}

// gamma 元素乘积 ≥2^32 时 uint32 累乘回绕，显式判错。
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_rejects_gamma_col_overflow)
{
    gert::StorageShape dy_shape = {{2, 65536, 65536}, {2, 65536, 65536}};
    gert::StorageShape x_shape = {{2, 65536, 65536}, {2, 65536, 65536}};
    gert::StorageShape rstd_shape = {{2}, {2}};
    gert::StorageShape gamma_shape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape dx_shape = {{2, 65536, 65536}, {2, 65536, 65536}};
    gert::StorageShape dgamma_shape = {{65536, 65536}, {65536, 65536}};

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

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    // Anchor the failure to the new uint32 overflow check: it reports EZ0009 (invalid
    // shape), while the pre-existing numel-mismatch path reports EZ0010 and the
    // empty-tensor path uses another code, so a regression that reroutes this input
    // to an earlier branch fails this assertion.
    bool overflowErrFound = false;
    for (const auto& e : error_message::GetErrMgrRawErrorMessages()) {
        if (e.error_id != nullptr && std::string(e.error_id.get()) == "EZ0009") {
            overflowErrFound = true;
        }
    }
    EXPECT_TRUE(overflowErrFound);
}

// rstd 借未校验的尾部多余维使元素数 ≥2^32，显式判错。
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_rejects_rstd_numel_mismatch_over_uint32)
{
    gert::StorageShape dy_shape = {{65536, 16}, {65536, 16}};
    gert::StorageShape x_shape = {{65536, 16}, {65536, 16}};
    gert::StorageShape rstd_shape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{65536, 16}, {65536, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

    // Ascend950 regbase platform: before the overflow fix, the wrapped row/col values
    // dispatched these shapes to the regbase/empty tiling (the silent
    // corruption scenario), so the GRAPH_FAILED assertion below discriminates the fix.
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    EXPECT_TRUE(RawErrorTextContains("element count of input rstd must equal"));
}

// 空张量路径 rstd 仅支持 FLOAT（与 regbase 路径及 OpDef 一致）。
TEST_F(RmsNormGradTiling, rms_norm_grad_empty_err_rstd_dtype_not_float)
{
    gert::StorageShape input_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input1_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{710}, {710}};
    gert::StorageShape out_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape out1_shape = {{710}, {710}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// 空张量路径校验 dxOut 与 dy dtype 一致。
TEST_F(RmsNormGradTiling, rms_norm_grad_empty_err_dx_dy_dtype_mismatch)
{
    gert::StorageShape input_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input1_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape input2_shape = {{630, 0}, {630, 0}};
    gert::StorageShape input3_shape = {{710}, {710}};
    gert::StorageShape out_shape = {{630, 0, 710}, {630, 0, 710}};
    gert::StorageShape out1_shape = {{710}, {710}};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// 合法空张量（前导维乘积恰为 2^32、后置 0 维）应走空分支成功，不得被溢出预检误拒。
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_empty_zero_dim_after_large_leading)
{
    gert::StorageShape dy_shape = {{65536, 65536, 0, 16}, {65536, 65536, 0, 16}};
    gert::StorageShape x_shape = {{65536, 65536, 0, 16}, {65536, 65536, 0, 16}};
    gert::StorageShape rstd_shape = {{65536, 65536, 0}, {65536, 65536, 0}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{65536, 65536, 0, 16}, {65536, 65536, 0, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

// 乘法式预检在乘积恰为 2^64 时回绕放行；除法式无回绕路径，应显式拒绝。
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_err_mul_precheck_wrap_guard)
{
    gert::StorageShape dy_shape = {{4, 4611686018427387904, 16}, {4, 4611686018427387904, 16}};
    gert::StorageShape x_shape = {{4, 4611686018427387904, 16}, {4, 4611686018427387904, 16}};
    gert::StorageShape rstd_shape = {{4, 4611686018427387904}, {4, 4611686018427387904}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{4, 4611686018427387904, 16}, {4, 4611686018427387904, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    EXPECT_TRUE(RawErrorTextContains("leading dims of dy"));
}

// 乘积恰为 UINT32_MAX 时预检不得拒绝（守护比较符 > 回归为 >=），空分支整体成功。
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_accepts_uint32_exact_max_product)
{
    gert::StorageShape dy_shape = {{0, 65535, 65537}, {0, 65535, 65537}};
    gert::StorageShape x_shape = {{0, 65535, 65537}, {0, 65535, 65537}};
    gert::StorageShape rstd_shape = {{0}, {0}};
    gert::StorageShape gamma_shape = {{65535, 65537}, {65535, 65537}};
    gert::StorageShape dx_shape = {{0, 65535, 65537}, {0, 65535, 65537}};
    gert::StorageShape dgamma_shape = {{65535, 65537}, {65535, 65537}};

    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64,"socVersion":"Ascend950"}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_Version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_Version);
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    RmsNormCompileInfo compile_info;

    std::string op_type("RmsNormGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_Version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

// namespace error_message

// The empty path accepts 0-size outer dims but the normalization dims (gamma axes) must
// all be positive: gamma=(0,7) with empty dy must be rejected; gamma=(7) must succeed.
TEST_F(RmsNormGradTiling, rms_norm_grad_empty_rejects_gamma_zero_dim)
{
    // Case 1: gamma contains a 0-size normalization dim -> reject
    {
        gert::StorageShape dyShape = {{0, 0, 7}, {0, 0, 7}};
        gert::StorageShape xShape = {{0, 0, 7}, {0, 0, 7}};
        gert::StorageShape rstdShape = {{0, 0}, {0, 0}};
        gert::StorageShape gammaShape = {{0, 7}, {0, 7}};
        gert::StorageShape dxShape = {{0, 0, 7}, {0, 0, 7}};
        gert::StorageShape dgammaShape = {{0, 7}, {0, 7}};

        map<string, string> socInfos;
        map<string, string> aicoreSpec;
        map<string, string> intrinsics;
        map<string, string> socVersion;
        map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
        fe::PlatFormInfos platformInfo;
        SetupRegbasePlatformInfo(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

        RmsNormCompileInfo compileInfo;
        std::string opType("RmsNormGrad");
        auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

        constexpr uint32_t tilingDataCapacity = 8192;
        constexpr size_t workspaceSlotCapacity = 8;
        auto param = gert::TilingData::CreateCap(tilingDataCapacity);
        auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(workspaceSlotCapacity);
        auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
        ASSERT_NE(param, nullptr);

        auto holder = gert::TilingContextFaker()
                          .SetOpType(opType)
                          .NodeIoNum(4, 2)
                          .IrInstanceNum({4})
                          .InputShapes({&dyShape, &xShape, &rstdShape, &gammaShape})
                          .OutputShapes({&dxShape, &dgammaShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(param.get())
                          .Workspace(wsSize)
                          .Build();
        SetupRegbaseTilingContext(holder, socInfos, aicoreSpec, intrinsics, npuarchs);

        gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
    }

    // Case 2: gamma positive, outer dims 0 -> empty path succeeds
    {
        gert::StorageShape dyShape = {{0, 7}, {0, 7}};
        gert::StorageShape xShape = {{0, 7}, {0, 7}};
        gert::StorageShape rstdShape = {{0}, {0}};
        gert::StorageShape gammaShape = {{7}, {7}};
        gert::StorageShape dxShape = {{0, 7}, {0, 7}};
        gert::StorageShape dgammaShape = {{7}, {7}};

        map<string, string> socInfos;
        map<string, string> aicoreSpec;
        map<string, string> intrinsics;
        map<string, string> socVersion;
        map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
        fe::PlatFormInfos platformInfo;
        SetupRegbasePlatformInfo(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

        RmsNormCompileInfo compileInfo;
        std::string opType("RmsNormGrad");
        auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

        constexpr uint32_t tilingDataCapacity = 8192;
        constexpr size_t workspaceSlotCapacity = 8;
        auto param = gert::TilingData::CreateCap(tilingDataCapacity);
        auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(workspaceSlotCapacity);
        auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
        ASSERT_NE(param, nullptr);

        auto holder = gert::TilingContextFaker()
                          .SetOpType(opType)
                          .NodeIoNum(4, 2)
                          .IrInstanceNum({4})
                          .InputShapes({&dyShape, &xShape, &rstdShape, &gammaShape})
                          .OutputShapes({&dxShape, &dgammaShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(param.get())
                          .Workspace(wsSize)
                          .Build();
        SetupRegbaseTilingContext(holder, socInfos, aicoreSpec, intrinsics, npuarchs);

        gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    }
}

// 行数 ≥2^31 走普通 regbase 路径（cols=2304 使 BigM 让路）：分块字段加宽 int64 后 tiling 成功，
// 读回锚定 rows 与 2^31 的幂分解尾数（字段回退 int32 或分解回绕则断言失败）。
TEST_F(RmsNormGradTiling, rms_norm_grad_regbase_accepts_rows_over_int32)
{
    gert::StorageShape dy_shape = {{2147483648LL, 2304}, {2147483648LL, 2304}};
    gert::StorageShape x_shape = {{2147483648LL, 2304}, {2147483648LL, 2304}};
    gert::StorageShape rstd_shape = {{2147483648LL}, {2147483648LL}};
    gert::StorageShape gamma_shape = {{2304}, {2304}};
    gert::StorageShape dx_shape = {{2147483648LL, 2304}, {2147483648LL, 2304}};
    gert::StorageShape dgamma_shape = {{2304}, {2304}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto rawTilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    RmsNormGradRegbaseTilingDataForUt regbaseTilingData{};
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(regbaseTilingData));
    ASSERT_EQ(
        memcpy_s(&regbaseTilingData, sizeof(regbaseTilingData), rawTilingData->GetData(), sizeof(regbaseTilingData)),
        EOK);
    EXPECT_EQ(regbaseTilingData.dxTilingData.rows, 2147483648LL);
    EXPECT_EQ(regbaseTilingData.rowsTailDG, 0); // 2^31 恰为 2 的幂，分解尾数为 0
    EXPECT_GT(regbaseTilingData.totalBlockCountDG, 0);
    // 路径锚定：普通 regbase 分块路径（7000+DG_SPLIT=1），非 BigM(9000)/全载(7000)。
    EXPECT_EQ(tiling_context->GetTilingKey(), 7001U);
}

// 大行数+小 cols 由 BigM（int64 字段）承接；普通路径分块字段加宽后同样支持大行数，BigM 承接关系不变。
TEST_F(RmsNormGradTiling, rms_norm_grad_big_m_accepts_rows_over_int32)
{
    gert::StorageShape dy_shape = {{2147483648LL, 16}, {2147483648LL, 16}};
    gert::StorageShape x_shape = {{2147483648LL, 16}, {2147483648LL, 16}};
    gert::StorageShape rstd_shape = {{2147483648LL}, {2147483648LL}};
    gert::StorageShape gamma_shape = {{16}, {16}};
    gert::StorageShape dx_shape = {{2147483648LL, 16}, {2147483648LL, 16}};
    gert::StorageShape dgamma_shape = {{16}, {16}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 9000U); // 路径锚定：BigM 模板承接
}

// 行数恰为 INT32_MAX（非 2 的幂）走普通 regbase 路径（cols=2304 使 BigM 模板让路）成功，
// 读回锚定幂分解尾数（2^31-1 - 2^30 = 2^30-1）。
TEST_F(RmsNormGradTiling, rms_norm_grad_tiling_accepts_rows_int32_max)
{
    gert::StorageShape dy_shape = {{2147483647LL, 2304}, {2147483647LL, 2304}};
    gert::StorageShape x_shape = {{2147483647LL, 2304}, {2147483647LL, 2304}};
    gert::StorageShape rstd_shape = {{2147483647LL}, {2147483647LL}};
    gert::StorageShape gamma_shape = {{2304}, {2304}};
    gert::StorageShape dx_shape = {{2147483647LL, 2304}, {2147483647LL, 2304}};
    gert::StorageShape dgamma_shape = {{2304}, {2304}};

    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    map<string, string> npuarchs = {{{"NpuArch", "3510"}}};
    fe::PlatFormInfos platform_info;
    SetupRegbasePlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics, soc_version);

    RmsNormCompileInfo compile_info;
    std::string op_type("RmsNormGrad");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(regbase_compile_info_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    SetupRegbaseTilingParseContext(kernel_holder, platform_info, soc_infos, aicore_spec, intrinsics, soc_version,
                                   npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4})
                      .InputShapes({&dy_shape, &x_shape, &rstd_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    SetupRegbaseTilingContext(holder, soc_infos, aicore_spec, intrinsics, npuarchs);

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto rawTilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_NE(rawTilingData->GetData(), nullptr);
    RmsNormGradRegbaseTilingDataForUt regbaseTilingData{};
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(regbaseTilingData));
    ASSERT_EQ(
        memcpy_s(&regbaseTilingData, sizeof(regbaseTilingData), rawTilingData->GetData(), sizeof(regbaseTilingData)),
        EOK);
    EXPECT_EQ(regbaseTilingData.dxTilingData.rows, 2147483647LL);
    EXPECT_EQ(regbaseTilingData.rowsTailDG, 1073741823LL); // 2^31-1 - 2^30 = 2^30-1
    EXPECT_EQ(tiling_context->GetTilingKey(), 7001U);
}

// Global listener: after each test, verify no EZ9999 was captured
class RMS_NORM_GRADNoEz9999Check : public testing::EmptyTestEventListener {
public:
    void OnTestStart(const testing::TestInfo& test_info) override
    {
        InitErrMgr();
        (void)error_message::GetErrMgrErrorMessage(); // 清除上一用例残留捕获, 避免多算子联合UT下跨套件级联误判
    }
    void OnTestEnd(const testing::TestInfo& test_info) override
    {
        // 只守护本文件的测试套件, 框架层或其他算子用例的EZ9999不跨套件追责
        static const char* const guardedSuites[] = {"RmsNormGradTiling"};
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
static const auto _inst_RMS_NORM_GRAD = []() {
    testing::UnitTest::GetInstance()->listeners().Append(new RMS_NORM_GRADNoEz9999Check());
    return 0;
}();
