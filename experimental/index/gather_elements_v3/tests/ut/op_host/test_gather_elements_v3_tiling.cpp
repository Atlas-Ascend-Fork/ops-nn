/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../op_kernel/gather_elements_v3_tiling_data.h"

using namespace ge;
using namespace std;
using namespace ut_util;

class GatherElementsV3Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherElementsV3Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherElementsV3Tiling TearDown" << std::endl; }
};

namespace {
const char* kCompileInfo = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                    "CORE_NUM": 40}
                    })";

struct GatherElementsV3CompileInfo {};

struct GatherElementsV3TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    GatherElementsV3TilingData tiling{};
};

GatherElementsV3TilingResult RunGatherElementsV3Tiling(gert::StorageShape& xShape, gert::StorageShape& idxShape,
                                                       gert::StorageShape& yShape, int64_t dim)
{
    GatherElementsV3TilingResult result;
    const std::string opType("GatherElementsV3");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return result;
    }

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    GatherElementsV3CompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    if (param == nullptr || workspaceSize == nullptr) {
        return result;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &idxShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)}})
                      .TilingData(param.get())
                      .Workspace(workspaceSize)
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = opImpl->tiling(tilingContext);
    auto rawTilingData = tilingContext->GetRawTilingData();
    if (result.status == ge::GRAPH_SUCCESS && rawTilingData != nullptr && rawTilingData->GetData() != nullptr) {
        result.tiling = *reinterpret_cast<const GatherElementsV3TilingData*>(rawTilingData->GetData());
    }
    return result;
}
} // namespace

TEST_F(GatherElementsV3Tiling, gather_elements_v3_smaller_index_pre_dim_strides)
{
    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape idxShape = {{2, 1, 2}, {2, 1, 2}};
    gert::StorageShape yShape = {{2, 1, 2}, {2, 1, 2}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 2);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.xPreDim, 6U);
    EXPECT_EQ(result.tiling.xGatherDim, 4U);
    EXPECT_EQ(result.tiling.xPostDim, 1U);
    EXPECT_EQ(result.tiling.idxPreDim, 2U);
    EXPECT_EQ(result.tiling.idxGatherDim, 2U);
    EXPECT_EQ(result.tiling.idxPostDim, 1U);
    EXPECT_EQ(result.tiling.preDimNum, 2U);
    EXPECT_EQ(result.tiling.postDimNum, 0U);
    EXPECT_EQ(result.tiling.idxPreDims[0], 2U);
    EXPECT_EQ(result.tiling.idxPreDims[1], 1U);
    EXPECT_EQ(result.tiling.xPreStrides[0], 12U);
    EXPECT_EQ(result.tiling.xPreStrides[1], 4U);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_readme_example_strides)
{
    gert::StorageShape xShape = {{3, 3}, {3, 3}};
    gert::StorageShape idxShape = {{2, 2}, {2, 2}};
    gert::StorageShape yShape = {{2, 2}, {2, 2}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 0);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.xGatherDim, 3U);
    EXPECT_EQ(result.tiling.xPostDim, 3U);
    EXPECT_EQ(result.tiling.preDimNum, 0U);
    EXPECT_EQ(result.tiling.postDimNum, 1U);
    EXPECT_EQ(result.tiling.idxPostDims[0], 2U);
    EXPECT_EQ(result.tiling.xPostStrides[0], 1U);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_rejects_index_shape_gt_input)
{
    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape idxShape = {{2, 4}, {2, 4}};
    gert::StorageShape yShape = {{2, 4}, {2, 4}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 0);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_rejects_rank_mismatch)
{
    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape idxShape = {{2, 1, 1}, {2, 1, 1}};
    gert::StorageShape yShape = {{2, 1, 1}, {2, 1, 1}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 0);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_64bit_input_strides)
{
    gert::StorageShape xShape = {{1, 2, 65536, 65536}, {1, 2, 65536, 65536}};
    gert::StorageShape idxShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    gert::StorageShape yShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 2);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.xPostDim, 65536U);
    EXPECT_EQ(result.tiling.xPreStrides[1], 1ULL << 32);
    EXPECT_EQ(result.tiling.xPreStrides[0], 1ULL << 33);
    EXPECT_EQ(result.tiling.xPostStrides[0], 1U);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_rejects_total_index_elements_overflow)
{
    // idxPre=1024, idxGather=1024, idxPost=4096: total elements 2^32 > UINT32_MAX.
    gert::StorageShape xShape = {{1024, 1024, 4096}, {1024, 1024, 4096}};
    gert::StorageShape idxShape = {{1024, 1024, 4096}, {1024, 1024, 4096}};
    gert::StorageShape yShape = {{1024, 1024, 4096}, {1024, 1024, 4096}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 1);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(GatherElementsV3Tiling, gather_elements_v3_rejects_index_byte_offset_overflow)
{
    // total elements 2^30 fits uint32_t, but 2^30 * sizeof(float) = 2^32 exceeds uint32_t bytes.
    gert::StorageShape xShape = {{1, 32768, 32768}, {1, 32768, 32768}};
    gert::StorageShape idxShape = {{1, 32768, 32768}, {1, 32768, 32768}};
    gert::StorageShape yShape = {{1, 32768, 32768}, {1, 32768, 32768}};
    auto result = RunGatherElementsV3Tiling(xShape, idxShape, yShape, 1);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}
