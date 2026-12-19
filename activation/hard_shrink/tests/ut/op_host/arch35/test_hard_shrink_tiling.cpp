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
 * \file test_hard_shrink_tiling.cpp
 * \brief HardShrink tiling UT (arch35, Ascend950)
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "../../../../op_kernel/arch35/hard_shrink_tiling_data.h"

using namespace std;
using namespace ge;

class HardShrinkTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HardShrinkTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "HardShrinkTilingTest TearDown" << std::endl; }
};

static const char* kHardShrinkUtPlatformJson = R"({
    "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
    }
})";

static const char* kHardShrinkUtTinyUbPlatformJson = R"({
    "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 64, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
    }
})";

static void DoHardShrinkTilingTest(gert::StorageShape& shape, ge::DataType dtype, ge::graphStatus expectStatus,
                                   int64_t expectTotalNum, int64_t expectBlockFactor, int64_t expectUbFactor,
                                   uint32_t expectBlockDim, float lambd = 0.5f, bool expectLambdWritten = true,
                                   bool withAttrs = true, const char* platformJson = kHardShrinkUtPlatformJson,
                                   gert::StorageShape* outShape = nullptr)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(platformJson, soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    string op_type("HardShrink");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_func, nullptr);

    int64_t dummy_compile_info = 0;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(1, 1)
                             .Inputs({const_cast<char*>(platformJson), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&dummy_compile_info})
                             .Build();
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::TilingContextFaker faker;
    faker.SetOpType(op_type)
        .NodeIoNum(1, 1)
        .IrInstanceNum({1})
        .InputShapes({&shape})
        .OutputShapes({outShape != nullptr ? outShape : &shape})
        .CompileInfo(&dummy_compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withAttrs) {
        faker.NodeAttrs({{"lambd", Ops::NN::AnyValue::CreateFrom<float>(lambd)}});
    }
    auto holder = faker.TilingData(param.get()).Workspace(ws_size).Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    EXPECT_EQ(tiling_func(tiling_context), expectStatus);
    if (expectStatus != ge::GRAPH_SUCCESS) {
        return;
    }

    EXPECT_EQ(tiling_context->GetBlockDim(), expectBlockDim);

    auto* workspace_sizes = tiling_context->GetWorkspaceSizes(1);
    ASSERT_NE(workspace_sizes, nullptr);
    EXPECT_EQ(workspace_sizes[0], 0UL);

    auto* raw_tiling = reinterpret_cast<const HardShrinkTilingData*>(tiling_context->GetRawTilingData()->GetData());
    EXPECT_EQ(raw_tiling->totalNum, expectTotalNum);
    EXPECT_EQ(raw_tiling->blockFactor, expectBlockFactor);
    EXPECT_EQ(raw_tiling->ubFactor, expectUbFactor);
    float expectLambd = expectLambdWritten ? lambd : 0.0f;
    EXPECT_EQ(raw_tiling->lambd, expectLambd);
}

// fp32 {1,1024}: bytesPerElem=4*2*1+4*3=20, ubFactor=((245760-1024)*8)/(20*8+1)=12160
// blockFactor=CeilDiv(1024,64)=16, blockDim=CeilDiv(1024,16)=64
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_fp32_001)
{
    gert::StorageShape shape = {{1, 1024}, {1, 1024}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, 1024, 16, 12160, 64);
}

// fp16 {4,3,4}: bytesPerElem=2*2*1+4*4=20, ubFactor=((245760-1024)*8)/(20*8+1)=12160
// blockFactor=CeilDiv(48,64)=1, blockDim=CeilDiv(48,1)=48
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_fp16_002)
{
    gert::StorageShape shape = {{4, 3, 4}, {4, 3, 4}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT16, ge::GRAPH_SUCCESS, 48, 1, 12160, 48);
}

// bf16 {2,5}: bytesPerElem=2*2*1+4*4=20, ubFactor=((245760-1024)*8)/(20*8+1)=12160
// blockFactor=CeilDiv(10,64)=1, blockDim=CeilDiv(10,1)=10
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_bf16_003)
{
    gert::StorageShape shape = {{2, 5}, {2, 5}};
    DoHardShrinkTilingTest(shape, ge::DT_BF16, ge::GRAPH_SUCCESS, 10, 1, 12160, 10);
}

// 非默认 lambd 透传
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_fp32_lambd_004)
{
    gert::StorageShape shape = {{2, 128}, {2, 128}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, 256, 4, 12160, 64, 10.0f);
}

// 空 tensor {0}: totalNum=0 走空分支, blockDim=1
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_empty_005)
{
    gert::StorageShape shape = {{0}, {0}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, 0, 0, 0, 1, 0.5f, false);
}

// GetShapeSize 溢出哨兵 INT64_MIN: totalNum<0 统一拒绝
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_shapesize_overflow_006)
{
    gert::StorageShape shape = {{INT64_MIN}, {INT64_MIN}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_FAILED, 0, 0, 0, 0);
}

// rank-9 (9 维 shape, totalNum=362880): BM=2, mainBuf=4*2*2+4*3=28, ubFactor=8640
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_rank9_007)
{
    gert::StorageShape shape = {{1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, 362880, 5670, 8640, 64);
}

// 微型 UB(64B): fp32 bytesPerElem=20, ubFactor=((64-1024)*8)/(20*8+1)=0, Tiling 失败
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_ub_factor_zero_008)
{
    gert::StorageShape shape = {{64}, {64}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_FAILED, 0, 0, 0, 0, 0.5f, true, true,
                           kHardShrinkUtTinyUbPlatformJson);
}

// rank-0 标量形态: EnsureNotScalar 归一为 {1}
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_scalar_009)
{
    gert::StorageShape shape = {{}, {}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, 1, 1, 12160, 1);
}

// dtype 越界(int32): 注册面外 dtype 在 tiling 层被拒
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_dtype_rejected_010)
{
    gert::StorageShape shape = {{64}, {64}};
    DoHardShrinkTilingTest(shape, ge::DT_INT32, ge::GRAPH_FAILED, 0, 0, 0, 0);
}

// 输入输出 shape size 失配(6 != 4): tiling 层拒绝
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_shape_mismatch_011)
{
    gert::StorageShape inShape = {{2, 3}, {2, 3}};
    gert::StorageShape outShape = {{4}, {4}};
    DoHardShrinkTilingTest(inShape, ge::DT_FLOAT, ge::GRAPH_FAILED, 0, 0, 0, 0, 0.5f, true, true,
                           kHardShrinkUtPlatformJson, &outShape);
}

// corner: 单维 INT64_MAX, 乘积不溢出 -> totalNum=INT64_MAX 合法放行
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_max_dim_no_overflow_012)
{
    gert::StorageShape shape = {{INT64_MAX}, {INT64_MAX}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_SUCCESS, INT64_MAX, 144115188075855872LL, 8640, 64);
}

// corner: 正维乘积溢出 (INT64_MAX*2) -> GetShapeSize 返回溢出哨兵 INT64_MIN -> 拒绝
TEST_F(HardShrinkTilingTest, ascend950_test_tiling_dims_product_overflow_013)
{
    gert::StorageShape shape = {{INT64_MAX, 2}, {INT64_MAX, 2}};
    DoHardShrinkTilingTest(shape, ge::DT_FLOAT, ge::GRAPH_FAILED, 0, 0, 0, 0);
}
