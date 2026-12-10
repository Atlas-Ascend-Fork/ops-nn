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
#include <algorithm>
#include <cstring>
#include <map>
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/rotate_dual_level_quant_tiling.h"
#include "infershape_test_util.h"
#include "tiling_context_faker.h"
#include "ut_op_common.h"

namespace {
namespace RDLQ = RotateDualLevelQuantNS;
struct TilingCase {
    const char* name;
    uint32_t m = 4, n = 544, k = 32;
    ge::DataType target = ge::DT_FLOAT4_E2M1;
    bool grouped = false, perBlock = false;
    int64_t groupType = 0, block0 = 512, block1 = 32, alg = 0;
    float dstMax = 0;
    bool a5 = true;
    uint32_t aiv = 64;
    uint64_t ub = 253952;
    uint32_t expectedRows = 0, expectedUbDB = 0;
    ge::graphStatus expected = ge::GRAPH_SUCCESS;
    int32_t expectedRqPanels = -1;
    uint32_t groupCount = 3;
};

class RotateDualLevelQuantTiling : public testing::TestWithParam<TilingCase> {};
TEST_P(RotateDualLevelQuantTiling, HostContract)
{
    const auto c = GetParam();
    optiling::RotateDualLevelQuantCompileInfo compile;
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> version = {{"SoC_version", c.a5 ? "Ascend950PR_9589" : "Ascend910B1"},
                                                  {"Short_SoC_version", c.a5 ? "Ascend950" : "Ascend910B"},
                                                  {"NpuArch", c.a5 ? "3510" : "2201"}};
    std::map<std::string, std::string> soc = {{"core_type_list", "CubeCore,VectorCore"},
                                              {"ai_core_cnt", "32"},
                                              {"cube_core_cnt", "32"},
                                              {"vector_core_cnt", std::to_string(c.aiv)}};
    std::map<std::string, std::string> core = {{"l1_size", "524288"},
                                               {"l0_a_size", "65536"},
                                               {"l0_b_size", "65536"},
                                               {"l0_c_size", "262144"},
                                               {"ub_size", std::to_string(c.ub)}};
    platform.SetPlatformRes("version", version);
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", core);
    platform.SetCoreNumByCoreType("AICore");
    auto x = CreateStorageShape({c.m, c.n});
    std::vector<int64_t> rotDims = c.grouped ? std::vector<int64_t>{c.groupCount, c.k, c.k} :
                                               std::vector<int64_t>{c.k, c.k};
    if (c.perBlock) {
        rotDims.insert(rotDims.end() - 2, c.n / c.k);
    }
    auto rot = CreateStorageShape(rotDims);
    auto groups = CreateStorageShape({c.groupCount});
    auto y = CreateStorageShape({c.m, c.n});
    auto s0 = CreateStorageShape({c.m, (c.n + 511) / 512});
    auto s1 = CreateStorageShape({c.m, (c.n + 63) / 64, 2});
    auto raw = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto faker = gert::TilingContextFaker();
    faker.IrInstanceNum({1, 1, 0, c.grouped ? 1U : 0U}, {1, 1, 1});
    if (c.grouped) {
        faker.InputShapes({&x, &rot, &groups});
        faker.NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    } else {
        faker.InputShapes({&x, &rot});
    }
    auto holder = faker.SetOpType("RotateDualLevelQuant")
                      .OutputShapes({&y, &s0, &s1})
                      .CompileInfo(&compile)
                      .PlatformInfo(&platform)
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, c.target, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(c.target)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(c.alg)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(c.dstMax)},
                                  {"trans", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.groupType)},
                                  {"level0_block_size", Ops::NN::AnyValue::CreateFrom<int64_t>(c.block0)},
                                  {"level1_block_size", Ops::NN::AnyValue::CreateFrom<int64_t>(c.block1)}})
                      .TilingData(raw.get())
                      .Workspace(workspace)
                      .Build();
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("RotateDualLevelQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(impl->tiling(context), c.expected);
    if (c.expected != ge::GRAPH_SUCCESS) {
        return;
    }
    RDLQ::RotateDualLevelQuantTilingData data;
    ASSERT_EQ(context->GetRawTilingData()->GetDataSize(), sizeof(data));
    std::memcpy(&data, context->GetRawTilingData()->GetData(), sizeof(data));
    EXPECT_EQ(context->GetTilingKey(), c.grouped ? 1UL : 0UL);
    EXPECT_EQ(data.M, c.m);
    EXPECT_EQ(data.N, c.n);
    EXPECT_EQ(data.rotK, c.k);
    EXPECT_EQ(data.groupNum, c.grouped ? c.groupCount : 0);
    EXPECT_EQ(data.rotationMatricesPerGroup, c.perBlock ? c.n / c.k : 1);
    EXPECT_EQ(data.level0ScalesPerRow, (c.n + 511) / 512);
    EXPECT_EQ(data.level1ScalePairsPerRow, (c.n + 63) / 64);
    EXPECT_EQ(data.lastLevel0BlockSize, c.n == 0 ? 0 : (c.n - 1) % 512 + 1);
    const float maxValue = c.target == ge::DT_FLOAT4_E2M1 ? 6.0f :
                                                            (c.target == ge::DT_FLOAT8_E4M3FN ? 448.0f : 57344.0f);
    EXPECT_FLOAT_EQ(data.level0MaxValue, maxValue);
    EXPECT_FLOAT_EQ(data.level0InvMaxValue, 1.0f / maxValue);
    if (c.m == 0 || c.n == 0) {
        EXPECT_EQ(data.userWorkspaceSize, 0);
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0);
        return;
    }
    EXPECT_EQ(data.userWorkspaceSize, 0);
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0], RDLQ::SYSTEM_WORKSPACE_BYTES);
    EXPECT_EQ(data.aivNumRatio, 2);
    EXPECT_EQ(data.splitM, 1);
    EXPECT_EQ(data.nL1, c.k);
    EXPECT_EQ(data.baseN, c.k);
    EXPECT_EQ(data.kL1, c.k);
    EXPECT_LE(2UL * data.baseK * data.baseN * sizeof(uint16_t), 65536UL);
    EXPECT_LE(data.mL1, data.baseM);
    EXPECT_EQ(data.mL1 % RDLQ::CUBE_ALIGNMENT, 0);
    ASSERT_GT(data.mL1, 0U);
    const uint64_t scheduledRows = data.rqPanels ? static_cast<uint64_t>(c.m) * (c.n / c.k) : c.m;
    const uint64_t rowTiles = (scheduledRows + data.mL1 - 1) / data.mL1;
    const uint64_t tasks = data.rqPanels ? rowTiles : rowTiles * data.level0ScalesPerRow;
    EXPECT_EQ(data.taskCount, c.grouped ? 0 : tasks);
    EXPECT_EQ(data.usedCoreNum, c.grouped ? 32U : std::min<uint64_t>(tasks, 32));
    EXPECT_EQ(context->GetBlockDim(), data.usedCoreNum);
    EXPECT_EQ(data.tailML1, c.grouped ? data.mL1 : scheduledRows - (rowTiles - 1) * data.mL1);
    EXPECT_LE(data.totalUbBytes, c.ub);
    EXPECT_EQ(data.quantWorkspaceBytes, data.level0ScaleUbOffset + data.level0ScaleUbBytes);
    EXPECT_LE(data.fixpipeReceiveBytes + data.quantWorkspaceBytes, data.workspaceStride ? data.workspaceStride : c.ub);
    if (c.expectedRqPanels >= 0) {
        EXPECT_EQ(data.rqPanels, c.expectedRqPanels);
    }
    if (c.expectedRows != 0) {
        EXPECT_EQ(data.mL1, c.expectedRows);
    }
    if (c.expectedUbDB != 0) {
        EXPECT_EQ(data.ubDB, c.expectedUbDB);
    }
}

std::vector<TilingCase> Cases()
{
    std::vector<TilingCase> cases;
    for (auto target : {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2}) {
        for (uint32_t k : {32, 64, 128, 256}) {
            TilingCase c{"normal"};
            c.target = target;
            c.k = k;
            c.n = 3 * k;
            cases.push_back(c);
        }
    }
    TilingCase c{"grouped_per_column"};
    c.grouped = true;
    c.perBlock = true;
    c.groupType = 1;
    cases.push_back(c);
    c = TilingCase{"many_rounds"};
    c.m = 4097;
    c.n = 1024;
    cases.push_back(c);
    c = TilingCase{"single_fixpipe"};
    c.m = 1;
    c.n = 32;
    c.expectedUbDB = 1;
    cases.push_back(c);
    c = TilingCase{"grouped_folded_aiv_boundary_splits_level0"};
    c.grouped = true;
    c.groupCount = 1;
    c.m = 1;
    c.n = 512;
    c.expectedRows = 16;
    c.expectedUbDB = 2;
    c.expectedRqPanels = 0;
    cases.push_back(c);
    c = TilingCase{"normal_shared_folded_panels"};
    c.m = 32;
    c.n = 2048;
    c.k = 128;
    c.expectedRows = 16;
    c.expectedRqPanels = 1;
    c.expectedUbDB = 1;
    cases.push_back(c);
    c.name = "normal_shared_aligned_tail";
    c.m = 33;
    c.expectedRows = 32;
    cases.push_back(c);
    c.name = "normal_folded_nine_level0_blocks_per_aiv";
    c.m = 192;
    c.n = 1536;
    c.k = 64;
    c.expectedRows = 144;
    cases.push_back(c);
    c.name = "normal_folded_multiple_rounds";
    c.m = 128;
    c.n = 5120;
    c.expectedRows = 256;
    c.expectedUbDB = 2;
    cases.push_back(c);
    c = TilingCase{"grouped_folded_panel_exceeds_level0_workspace"};
    c.grouped = true;
    c.groupCount = 4;
    c.m = 8192;
    c.n = 32;
    c.k = 32;
    // The aligned folded panel needs 128 Level0 blocks per AIV, but two banks hold only 64.
    c.expectedRqPanels = 0;
    c.expectedRows = 128;
    c.expectedUbDB = 2;
    cases.push_back(c);
    c.name = "normal_folded_panel_exceeds_level0_workspace";
    c.grouped = false;
    cases.push_back(c);
    c = TilingCase{"per_column_cross_core"};
    c.m = 32;
    c.n = 2048;
    c.k = 32;
    c.perBlock = true;
    c.expectedRows = 16;
    c.expectedRqPanels = 0;
    cases.push_back(c);
    c = TilingCase{"per_column_two_banks"};
    c.m = 640;
    c.n = 5120;
    c.k = 128;
    c.perBlock = true;
    c.target = ge::DT_FLOAT8_E5M2;
    c.expectedRows = 128;
    c.expectedUbDB = 2;
    c.expectedRqPanels = 0;
    cases.push_back(c);
    c.name = "per_column_single_receive_slot";
    c.ub = 98304;
    c.expectedRows = 64;
    c.expectedUbDB = 1;
    c.expectedRqPanels = 0;
    cases.push_back(c);
    c = TilingCase{"grouped_local_panels"};
    c.m = 256;
    c.n = 4096;
    c.k = 64;
    c.grouped = true;
    c.groupCount = 4;
    c.groupType = 1;
    c.target = ge::DT_FLOAT8_E4M3FN;
    c.expectedRows = 256;
    c.expectedUbDB = 2;
    c.expectedRqPanels = 1;
    cases.push_back(c);
    c.name = "grouped_local_panels_offsets";
    c.groupType = 0;
    cases.push_back(c);
    c.name = "grouped_uniform_panels";
    c.n = 1536;
    c.expectedRows = 192;
    cases.push_back(c);
    c.name = "grouped_uniform_tail";
    c.m = 448;
    c.k = 32;
    c.target = ge::DT_FLOAT4_E2M1;
    c.expectedRows = 512;
    cases.push_back(c);
    c.name = "grouped_seven_groups";
    c.groupCount = 7;
    cases.push_back(c);
    c.name = "grouped_indivisible_m";
    c.m = 449;
    c.expectedRows = 0;
    c.expectedRqPanels = 0;
    cases.push_back(c);
    c.name = "grouped_short_rows_five_rotation_blocks";
    c.m = 512;
    c.n = 320;
    c.k = 64;
    c.groupCount = 4;
    c.expectedRows = 80;
    c.expectedRqPanels = 1;
    cases.push_back(c);
    c = TilingCase{"normal_shared_row_tail"};
    c.m = 33;
    c.n = 512;
    c.k = 64;
    c.expectedRqPanels = 0;
    c.expectedRows = 16;
    c.expectedUbDB = 2;
    cases.push_back(c);
    c = TilingCase{"empty_m"};
    c.m = 0;
    cases.push_back(c);
    c = TilingCase{"empty_n"};
    c.n = 0;
    cases.push_back(c);
    c = TilingCase{"block0"};
    c.block0 = 256;
    c.expected = ge::GRAPH_FAILED;
    cases.push_back(c);
    c = TilingCase{"block1"};
    c.block1 = 64;
    c.expected = ge::GRAPH_FAILED;
    cases.push_back(c);
    c = TilingCase{"non_a5"};
    c.a5 = false;
    c.expected = ge::GRAPH_FAILED;
    cases.push_back(c);
    c = TilingCase{"bad_ratio"};
    c.aiv = 32;
    c.expected = ge::GRAPH_FAILED;
    cases.push_back(c);
    c = TilingCase{"ub_short"};
    c.ub = 1024;
    c.expected = ge::GRAPH_FAILED;
    cases.push_back(c);
    c = TilingCase{"fp4_alg2"};
    c.alg = 2;
    c.dstMax = 7;
    cases.push_back(c);
    c = TilingCase{"fp8_alg1"};
    c.target = ge::DT_FLOAT8_E4M3FN;
    c.alg = 1;
    cases.push_back(c);
    return cases;
}
INSTANTIATE_TEST_SUITE_P(A5, RotateDualLevelQuantTiling, testing::ValuesIn(Cases()));
} // namespace
