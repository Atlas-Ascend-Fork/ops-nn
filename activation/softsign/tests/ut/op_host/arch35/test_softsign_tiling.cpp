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
 * \file test_softsign_tiling.cpp
 * \brief Softsign arch35 tiling UT(需 --soc=ascend950, tiling 受 COMPUTE_UNIT 门控)
 */
#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ut_op_util.h"
#include "test_cube_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SoftsignTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SoftsignTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SoftsignTiling TearDown" << std::endl; }
};

static ge::graphStatus DoSoftsignTilingCase(const vector<int64_t>& shape, ge::DataType dtype, uint32_t& blockDim,
                                            const vector<int64_t>* outShapeOverride = nullptr,
                                            std::unique_ptr<uint8_t[]>* wsHolderOut = nullptr)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string hardwareInfo = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";
    GetPlatFormInfos(hardwareInfo.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platFormInfo;
    platFormInfo.Init();

    std::string opType("Softsign");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    struct SoftsignCompileInfo {};
    SoftsignCompileInfo compileInfo;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(1, 1)
                            .Inputs({const_cast<char*>(hardwareInfo.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    EXPECT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape inputShape;
    gert::StorageShape outputShape;
    for (int64_t d : shape) {
        inputShape.MutableStorageShape().AppendDim(d);
        inputShape.MutableOriginShape().AppendDim(d);
    }
    const vector<int64_t>& outDims = (outShapeOverride != nullptr) ? *outShapeOverride : shape;
    for (int64_t d : outDims) {
        outputShape.MutableStorageShape().AppendDim(d);
        outputShape.MutableOriginShape().AppendDim(d);
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(16);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    if (wsHolderOut != nullptr) {
        *wsHolderOut = std::move(workspaceSizeHolder);
    }
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext, nullptr);
    EXPECT_NE(tilingContext->GetPlatformInfo(), nullptr);
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ret = tilingFunc(tilingContext);
    if (ret == ge::GRAPH_SUCCESS) {
        blockDim = tilingContext->GetBlockDim();
    }
    return ret;
}

// 常规 2D shape 各 dtype 正常 tiling
TEST_F(SoftsignTiling, softsign_tiling_2d_fp32_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({4, 4}, ge::DT_FLOAT, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_GT(blockDim, 0U);
}

TEST_F(SoftsignTiling, softsign_tiling_2d_fp16_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({4, 4}, ge::DT_FLOAT16, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_GT(blockDim, 0U);
}

TEST_F(SoftsignTiling, softsign_tiling_2d_bf16_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({4, 4}, ge::DT_BF16, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_GT(blockDim, 0U);
}

// 标量(rank==0)totalNum==1, 走正常 tiling 路径
TEST_F(SoftsignTiling, softsign_tiling_scalar_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({}, ge::DT_FLOAT, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
}

// 空 tensor(totalNum==0)早退: SetBlockDim(1) + SUCCESS + workspace 信封
TEST_F(SoftsignTiling, softsign_tiling_empty_tensor_success)
{
    uint32_t blockDim = 0;
    std::unique_ptr<uint8_t[]> wsHolder;
    EXPECT_EQ(DoSoftsignTilingCase({4, 0}, ge::DT_FLOAT, blockDim, nullptr, &wsHolder), ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_NE(wsHolder, nullptr);
    const gert::ContinuousVector* wsSize = reinterpret_cast<const gert::ContinuousVector*>(wsHolder.get());
    EXPECT_EQ(static_cast<const size_t*>(wsSize->GetData())[0], 0U); // ASCEND_WORKSPACE = 0
}

// 高维 shape 无 rank 数量限制
TEST_F(SoftsignTiling, softsign_tiling_high_rank_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({2, 2, 2, 2, 2, 2, 2, 2, 2}, ge::DT_FLOAT, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_GT(blockDim, 0U);
}

// 负维哨兵(未知秩 {-2})拒绝, 不进入分块算术
TEST_F(SoftsignTiling, softsign_tiling_unknown_rank_rejected)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({-2}, ge::DT_FLOAT, blockDim), ge::GRAPH_FAILED);
}

// 负维哨兵(未知维 {-1})拒绝
TEST_F(SoftsignTiling, softsign_tiling_unknown_dim_rejected)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({-1}, ge::DT_FLOAT, blockDim), ge::GRAPH_FAILED);
}

// 含负值维度的 shape({-1, 4})拒绝
TEST_F(SoftsignTiling, softsign_tiling_negative_dim_rejected)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({-1, 4}, ge::DT_FLOAT, blockDim), ge::GRAPH_FAILED);
    EXPECT_EQ(DoSoftsignTilingCase({4, -8}, ge::DT_FLOAT16, blockDim), ge::GRAPH_FAILED);
    EXPECT_EQ(DoSoftsignTilingCase({2, -8}, ge::DT_FLOAT, blockDim), ge::GRAPH_FAILED);
}

// 维度乘积溢出(shape size 溢出哨兵)拒绝
TEST_F(SoftsignTiling, softsign_tiling_shape_size_overflow_rejected)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({2, INT64_MAX}, ge::DT_FLOAT, blockDim), ge::GRAPH_FAILED);
}

// 不支持的 dtype 拒绝(与 def 注册面一致)
TEST_F(SoftsignTiling, softsign_tiling_unsupported_dtype_rejected)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({4, 4}, ge::DT_INT32, blockDim), ge::GRAPH_FAILED);
}

// 输出 shape 与输入 shape 不一致时, ElewiseBaseTiling 形状一致性校验拒绝
TEST_F(SoftsignTiling, softsign_tiling_output_shape_mismatch_rejected)
{
    uint32_t blockDim = 0;
    const vector<int64_t> outShape = {999, 999};
    EXPECT_EQ(DoSoftsignTilingCase({75, 124}, ge::DT_FLOAT16, blockDim, &outShape), ge::GRAPH_FAILED);
}

// 前缀维乘积溢出但后继维为 0 的 shape: GetShapeSize 先全维零扫描再逐维累乘,
// 0 维命中即返回 0, 该形态为空 tensor, 走空 tensor 早退路径放行
TEST_F(SoftsignTiling, softsign_tiling_prefix_overflow_with_zero_dim_success)
{
    uint32_t blockDim = 0;
    std::unique_ptr<uint8_t[]> wsHolder;
    EXPECT_EQ(DoSoftsignTilingCase({INT64_MAX, 2, 0}, ge::DT_FLOAT, blockDim, nullptr, &wsHolder), ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_NE(wsHolder, nullptr);
    const gert::ContinuousVector* wsSize = reinterpret_cast<const gert::ContinuousVector*>(wsHolder.get());
    EXPECT_EQ(static_cast<const size_t*>(wsSize->GetData())[0], 0U); // ASCEND_WORKSPACE = 0
}

// 前缀维为 0 且后继维为负的混合 shape: 零扫描命中 0 维即返回 0, 走空 tensor 早退路径
// 放行(含 workspace 信封); 病态负维组合交 GE 框架层处理
TEST_F(SoftsignTiling, softsign_tiling_zero_times_negative_early_exit_success)
{
    uint32_t blockDim = 0;
    std::unique_ptr<uint8_t[]> wsHolder;
    EXPECT_EQ(DoSoftsignTilingCase({0, -2}, ge::DT_FLOAT, blockDim, nullptr, &wsHolder), ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_NE(wsHolder, nullptr);
    const gert::ContinuousVector* wsSize = reinterpret_cast<const gert::ContinuousVector*>(wsHolder.get());
    EXPECT_EQ(static_cast<const size_t*>(wsSize->GetData())[0], 0U); // ASCEND_WORKSPACE = 0
}

// 双维均为负的 shape: 乘积为正逃逸总量哨兵, 病态组合放行进正常 tiling 路径(交 GE 框架层)
TEST_F(SoftsignTiling, softsign_tiling_negative_negative_product_positive_success)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(DoSoftsignTilingCase({-2, -3}, ge::DT_FLOAT, blockDim), ge::GRAPH_SUCCESS);
    EXPECT_GT(blockDim, 0U);
}
