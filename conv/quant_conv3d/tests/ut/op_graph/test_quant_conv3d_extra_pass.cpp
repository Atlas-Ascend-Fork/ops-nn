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
 * \file test_quant_conv3d_extra_pass.cpp
 * \brief Extra branch coverage for Conv3DDequantToQuantConv3DFusionPass:
 *   NDHWC filter groups derivation and post-cube white-list filtering of non-Conv3D/non-Dequant nodes.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv3d_dequant_to_quantconv3d_fusion_pass.h"

namespace {
using namespace ge;
using namespace ge::es;
using namespace test_conv_fusion_framework;
using namespace Ops::NN::Conv;
using namespace Ops::NN::Conv::Conv3DDequantToQuantConv3DFusion;

struct PlatformState {
    std::map<std::string, fe::PlatformInfo> platformInfoMap;
    std::map<std::string, fe::PlatFormInfos> platformInfosMap;
    fe::OptionalInfo optionalInfo;
    std::string optionalInfosSoc;
    std::map<std::string, std::vector<std::string>> optionalInfosFixPipe;
};

PlatformState CapturePlatform()
{
    PlatformState state;
    state.platformInfoMap = fe::PlatformInfoManager::Instance().platform_info_map_;
    state.platformInfosMap = fe::PlatformInfoManager::Instance().platform_infos_map_;
    state.optionalInfo = fe::PlatformInfoManager::Instance().opti_compilation_info_;
    state.optionalInfosSoc = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetSocVersion();
    state.optionalInfosFixPipe = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetFixPipeDtypeMap();
    return state;
}

void RestorePlatform(const PlatformState& state)
{
    fe::PlatformInfoManager::Instance().platform_info_map_ = state.platformInfoMap;
    fe::PlatformInfoManager::Instance().platform_infos_map_ = state.platformInfosMap;
    fe::OptionalInfo optionalInfo = state.optionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    fe::PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(state.optionalInfosSoc);
}

class QuantConv3DExtraTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override { RestorePlatform(platformState_); }

private:
    PlatformState platformState_;
};

// NDHWC filter origin format: filter Cin read from channel axis 4, groups derived from fmap C / filter Cin.
TEST_F(QuantConv3DExtraTest, DeriveGroupsNdhwcFilter)
{
    Conv3DDequantToQuantConv3DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.fmapFormat = FORMAT_NCDHW;
    pass.convDescInfo.fmapShape = {1, 8, 2, 2, 2};
    pass.convDescInfo.filterFormat = FORMAT_NDHWC;
    pass.convDescInfo.filterShape = {1, 1, 1, 1, 4};
    EXPECT_EQ(pass.DeriveGroups(1), 2);

    // NCDHW filter path still derives groups (sanity check for covered branch)
    pass.convDescInfo.filterFormat = FORMAT_NCDHW;
    pass.convDescInfo.filterShape = {4, 2, 1, 1, 1};
    EXPECT_EQ(pass.DeriveGroups(1), 4);
}

// SelectPostCubePassByWhiteList: second entry with wrong conv3d node type and first entry with
// right conv3d but wrong dequant node type are both skipped (continue branches).
TEST_F(QuantConv3DExtraTest, SelectPostCubeSkipsWrongNodeTypes)
{
    TestGraph builder("quant_conv3d_wrong_types");
    auto graph = builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510))
                     .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_INT8, FORMAT_NCDHW, {1, 8, 2, 2, 2}, {3, 8, 1, 1, 1},
                                                    {1, 3, 2, 2, 2}))
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCDHW, {1, 3, 2, 2, 2}))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCDHW, {1, 3, 2, 2, 2}))
                     .Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr conv3d = graph->FindNodeByName(AscendString("Conv3D"));
    GNodePtr dequant = graph->FindNodeByName(AscendString("AscendDequant"));
    GNodePtr relu = graph->FindNodeByName(AscendString("Relu"));
    ASSERT_NE(conv3d, nullptr);
    ASSERT_NE(dequant, nullptr);
    ASSERT_NE(relu, nullptr);

    // Entry 1: second node type != AscendDequant -> continue
    ops::PostCubePassInfo dequantTypeMismatch;
    dequantTypeMismatch.m_opnodes.push_back(ops::PostCubeNodeInfo(conv3d));
    dequantTypeMismatch.m_opnodes.push_back(ops::PostCubeNodeInfo(relu));
    // Entry 2: first node type != Conv3D -> continue
    ops::PostCubePassInfo convTypeMismatch;
    convTypeMismatch.m_opnodes.push_back(ops::PostCubeNodeInfo(relu));
    convTypeMismatch.m_opnodes.push_back(ops::PostCubeNodeInfo(dequant));
    std::vector<ops::PostCubePassInfo> matchVec = {dequantTypeMismatch, convTypeMismatch};

    Conv3DDequantToQuantConv3DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Conv3D";
    pass.SelectPostCubePassByWhiteList(matchVec);
    EXPECT_TRUE(matchVec.empty());
}

} // namespace
