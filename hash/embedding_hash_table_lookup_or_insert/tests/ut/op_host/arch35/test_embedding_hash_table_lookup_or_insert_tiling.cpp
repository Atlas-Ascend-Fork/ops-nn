/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_embedding_hash_table_lookup_or_insert_tiling.cpp
 * \brief test_embedding_hash_table_lookup_or_insert_tiling
 *
 * tiling 用例覆盖 SIMT 访存合并公式 threadXNum = next_pow2(ceil(dim/merge)) ≤ 32：
 *   merge = dim%4==0 ? 4 : (dim%2==0 ? 2 : 1)，threadYNum = 512 / threadXNum
 * OPT_DIM(tilingKey=1002)：dim=2(merge=2→1/512)、dim=8(merge=4→2/256)
 * GENERAL(tilingKey=1001)：dim=6(merge=2→4/128)、dim=7(merge=1→8/64)、
 *   dim=48(merge=4→16/32)、dim=33(merge=1→cap 32/16)、dim=512(merge=4→cap 32/16)
 */

#include <algorithm>
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/embedding_hash_table_lookup_or_insert_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }
    return result;
}

class HashTableLookupOrInsertTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HashTableLookupOrInsertTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "HashTableLookupOrInsertTiling TearDown" << std::endl; }

    void RunTilingCase(int64_t embedding_dim, uint64_t expect_tiling_key, const std::string& expect_tiling,
                       int64_t bucket_size = 6, ge::graphStatus expect_status = ge::GRAPH_SUCCESS,
                       int64_t key_count = 1, uint32_t expected_groups = 1,
                       const std::string& filter_mode = "no_filter", int64_t filter_freq = 0);

    bool provideTilingData_ = true;
    bool provideWorkspace_ = true;
    size_t workspaceCapacity_ = 4096;
};

void HashTableLookupOrInsertTiling::RunTilingCase(int64_t embedding_dim, uint64_t expect_tiling_key,
                                                  const std::string& expect_tiling, int64_t bucket_size,
                                                  ge::graphStatus expect_status, int64_t key_count,
                                                  uint32_t expected_groups, const std::string& filter_mode,
                                                  int64_t filter_freq)
{
    gert::StorageShape hash_shape = {{
                                         5,
                                     },
                                     {
                                         5,
                                     }};
    gert::StorageShape keys_shape = {{key_count}, {key_count}};
    gert::StorageShape values_shape = {{1, 2}, {1, 2}};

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
    struct LookupOrInsertCompileInfo {
        uint32_t maxThread = 1024;
        uint32_t coreNum = 64;
    };
    LookupOrInsertCompileInfo compile_info;

    std::string op_type("EmbeddingHashTableLookupOrInsert");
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
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(workspaceCapacity_);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("EmbeddingHashTableLookupOrInsert")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&hash_shape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(bucket_size)},
                          {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(embedding_dim)},
                          {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>(filter_mode)},
                          {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(filter_freq)},
                          {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                          {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                      })
                      .TilingData(provideTilingData_ ? param.get() : nullptr)
                      .Workspace(provideWorkspace_ ? wsSize : nullptr)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), expect_status);
    if (expect_status != ge::GRAPH_SUCCESS) {
        return;
    }
    ASSERT_EQ(tiling_context->GetTilingKey(), expect_tiling_key);
    ASSERT_EQ(tiling_context->GetWorkspaceNum(), 1U);
    const auto* workspace = tiling_context->GetWorkspaceSizes(1);
    ASSERT_NE(workspace, nullptr);
    EXPECT_EQ(workspace[0], 0U);
    ASSERT_GT(compile_info.coreNum, 0U);
    EXPECT_EQ(tiling_context->GetBlockDim(), std::min(expected_groups, compile_info.coreNum));
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    ASSERT_EQ(expect_tiling, tiling_data_result);
}

TEST_F(HashTableLookupOrInsertTiling, rejects_missing_tiling_data)
{
    provideTilingData_ = false;
    RunTilingCase(2, 0, "", 6, ge::GRAPH_FAILED);
}

TEST_F(HashTableLookupOrInsertTiling, rejects_missing_workspace)
{
    provideWorkspace_ = false;
    RunTilingCase(2, 0, "", 6, ge::GRAPH_FAILED);
}

TEST_F(HashTableLookupOrInsertTiling, rejects_insufficient_workspace_capacity)
{
    workspaceCapacity_ = 0;
    RunTilingCase(2, 0, "", 6, ge::GRAPH_FAILED);
}

// filter_mode 取值域与 filter_freq 约束
TEST_F(HashTableLookupOrInsertTiling, filter_mode_counter_sets_filter_mode_and_freq)
{
    // filterFreq=3、filterMode=1 写入 tilingData
    RunTilingCase(2, 1002, "6 0 2 0 3 0 1 0 1 0 0 0 0 0 -1 -1 1 512 ", 6, ge::GRAPH_SUCCESS, 1, 1, "counter", 3);
}

TEST_F(HashTableLookupOrInsertTiling, filter_mode_invalid_rejected)
{
    RunTilingCase(2, 1002, "", 6, ge::GRAPH_FAILED, 1, 1, "counters", 3);
    RunTilingCase(2, 1002, "", 6, ge::GRAPH_FAILED, 1, 1, "", 0);
}

TEST_F(HashTableLookupOrInsertTiling, filter_mode_counter_default_freq_accepted)
{
    // filter_freq 省略（默认 0）时 counter 模式合法，不设阈值
    RunTilingCase(2, 1002, "6 0 2 0 0 0 1 0 1 0 0 0 0 0 -1 -1 1 512 ", 6, ge::GRAPH_SUCCESS, 1, 1, "counter", 0);
    RunTilingCase(2, 1002, "", 6, ge::GRAPH_FAILED, 1, 1, "counter", -1);
    // no_filter 不读取 filter_freq，负值保持基线行为不拒绝
    RunTilingCase(2, 1002, "6 0 2 0 -1 -1 1 0 0 0 0 0 0 0 -1 -1 1 512 ", 6, ge::GRAPH_SUCCESS, 1, 1, "no_filter", -1);
}

TEST_F(HashTableLookupOrInsertTiling, rejects_zero_bucket_size) { RunTilingCase(2, 0, "", 0, ge::GRAPH_FAILED); }

TEST_F(HashTableLookupOrInsertTiling, rejects_negative_bucket_size) { RunTilingCase(2, 0, "", -1, ge::GRAPH_FAILED); }

TEST_F(HashTableLookupOrInsertTiling, rejects_keys_count_beyond_uint32_loop_range)
{
    RunTilingCase(6, 0, "", 6, ge::GRAPH_FAILED, int64_t{1} << 32);
    RunTilingCase(6, 0, "", 6, ge::GRAPH_FAILED, (int64_t{1} << 32) - 1);
    // 距 2^32 不少于 coreNumAiv×threadYNum 时可通过（GENERAL 路径 dim=6：threadX=4，threadY=128，组数 = ceil(keys 数 /
    // 128)）
    const int64_t keyNum = (int64_t{1} << 32) - 65536;
    RunTilingCase(6, 1001, "6 0 6 0 0 0 -65536 0 0 0 0 0 0 0 -1 -1 4 128 ", 6, ge::GRAPH_SUCCESS, keyNum,
                  static_cast<uint32_t>((keyNum + 127) / 128));
}

TEST_F(HashTableLookupOrInsertTiling, accepts_one_bucket)
{
    RunTilingCase(2, 1002, "1 0 2 0 0 0 1 0 0 0 0 0 0 0 -1 -1 1 512 ", 1);
}

TEST_F(HashTableLookupOrInsertTiling, empty_keys_zero_buckets)
{
    RunTilingCase(2, 1002, "0 0 2 0 0 0 0 0 0 0 0 0 0 0 -1 -1 1 512 ", 0, ge::GRAPH_SUCCESS, 0, 0U);
}

TEST_F(HashTableLookupOrInsertTiling, empty_keys_one_bucket)
{
    RunTilingCase(2, 1002, "1 0 2 0 0 0 0 0 0 0 0 0 0 0 -1 -1 1 512 ", 1, ge::GRAPH_SUCCESS, 0, 0U);
}

// OPT_DIM(tilingKey=1002)
TEST_F(HashTableLookupOrInsertTiling, dim2_opt_merge2)
{
    // merge=2 → threadXNum=1, threadYNum=512
    RunTilingCase(2, 1002, "6 0 2 0 0 0 1 0 0 0 0 0 0 0 -1 -1 1 512 ");
}

TEST_F(HashTableLookupOrInsertTiling, dim8_opt_merge4)
{
    // merge=4 → threadXNum=2, threadYNum=256
    RunTilingCase(8, 1002, "6 0 8 0 0 0 1 0 0 0 0 0 0 0 -1 -1 2 256 ");
}

// GENERAL(tilingKey=1001)
TEST_F(HashTableLookupOrInsertTiling, dim6_general_merge2)
{
    // merge=2, ceil(6/2)=3 → next_pow2=4 → threadXNum=4, threadYNum=128
    RunTilingCase(6, 1001, "6 0 6 0 0 0 1 0 0 0 0 0 0 0 -1 -1 4 128 ");
}

TEST_F(HashTableLookupOrInsertTiling, dim7_general_merge1)
{
    // merge=1, next_pow2(7)=8 → threadXNum=8, threadYNum=64
    RunTilingCase(7, 1001, "6 0 7 0 0 0 1 0 0 0 0 0 0 0 -1 -1 8 64 ");
}

TEST_F(HashTableLookupOrInsertTiling, dim48_general_merge4)
{
    // merge=4, ceil(48/4)=12 → next_pow2=16 → threadXNum=16, threadYNum=32
    RunTilingCase(48, 1001, "6 0 48 0 0 0 1 0 0 0 0 0 0 0 -1 -1 16 32 ");
}

TEST_F(HashTableLookupOrInsertTiling, dim33_general_cap32)
{
    // merge=1, next_pow2(33)=64 → 截断 WARP_SIZE=32 → threadYNum=16
    RunTilingCase(33, 1001, "6 0 33 0 0 0 1 0 0 0 0 0 0 0 -1 -1 32 16 ");
}

TEST_F(HashTableLookupOrInsertTiling, dim512_general_cap32)
{
    // merge=4, ceil(512/4)=128 → 截断 WARP_SIZE=32 → threadYNum=16
    RunTilingCase(512, 1001, "6 0 512 0 0 0 1 0 0 0 0 0 0 0 -1 -1 32 16 ");
}
