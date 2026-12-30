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
 * \file test_deformable_conv2d_extra_pass.cpp
 * \brief Extra branch coverage for ADeformableConv2dPass: origin format with C but non-4D
 *        (e.g. NC1HWC0) makes FindHwPos reject the H/W lookup.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/a_deformable_conv2d_pass.h"

namespace {
using namespace ge;
using namespace ge::es;
using namespace test_conv_fusion_framework;
using namespace Ops::NN::Conv;
using namespace Ops::NN::Conv::DfmConv2dFusion;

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

class DeformableConv2dExtraTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override { RestorePlatform(platformState_); }

private:
    PlatformState platformState_;
};

TEST_F(DeformableConv2dExtraTest, NonFourDimOriginFormatSkippedByFindHwPos)
{
    const std::string name = "dfm_nc1hwc0_x";
    NodeConfig cfg(name);
    cfg.opType = DFM_CONV2D.GetString();
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"offsets", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1});
    cfg.SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0});
    cfg.SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1});
    cfg.SetAttr("groups", int64_t(1));
    cfg.SetAttr("data_format", std::string("NCHW"));
    cfg.SetAttr(DFM_GROUPS.GetString(), int64_t(1));
    cfg.SetAttr("modulated", true);

    const std::vector<int64_t> xShape = {1, 16, 48, 48};
    const std::vector<int64_t> fShape = {1, 16, 3, 3};
    const std::vector<int64_t> yShape = {1, 1, 48, 48};
    TensorInfo xInfo(DT_FLOAT16, FORMAT_NC1HWC0, xShape, name + "_x");
    xInfo.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_NC1HWC0, xShape, FORMAT_NC1HWC0, xShape));
    TensorInfo fInfo(DT_FLOAT16, FORMAT_NCHW, fShape, name + "_filter");
    fInfo.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_NCHW, fShape, FORMAT_NCHW, fShape));
    TensorInfo yInfo(DT_FLOAT16, FORMAT_NCHW, yShape, "y");
    yInfo.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_NCHW, yShape, FORMAT_NCHW, yShape));
    cfg.AddInput(xInfo).AddInput(fInfo).AddInput(xInfo).AddOutput(yInfo);

    TestGraph builder("dfm_nc1hwc0_origin_fmt");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510)).AddNode(cfg, {0, 1, 2}).SetOutput(name);
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    EXPECT_TRUE(GraphChecker::HasNode(graph, DFM_CONV2D.GetString()));

    CustomPassContext context;
    context.SetPassName("ADeformableConv2dPass");
    ADeformableConv2dPass pass({DFM_CONV2D});
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, DFM_CONV2D.GetString()));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2D"));
}

} // namespace
