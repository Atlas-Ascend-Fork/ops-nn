/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_quant_batch_matmul_v4_to_v3_pergroup_pass.cpp
 * \brief UT for the DAV_RESV pergroup/requant V4 downgrade protection (review C05 fix).
 * The INT8 branch requires pergroup signals (y_scale connected / group_size > 0 /
 * multi-dim x2_scale) before it blocks the V4->V3 downgrade; a plain per-channel
 * INT8 V4 with no V4-only carrier must still downgrade.
 */

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v4_to_v3_fusion_pass.h"

using namespace ge;

namespace {
constexpr int32_t V4_X1 = 0;
constexpr int32_t V4_X2 = 1;
constexpr int32_t V4_X2_SCALE = 4;
constexpr int32_t V4_Y_SCALE = 5;

TensorDesc MakeDesc(DataType type, std::vector<int64_t> shape)
{
    TensorDesc desc(Shape(shape), FORMAT_ND, type);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    return desc;
}

class QuantBatchMatmulV4ToV3PergroupProtectionTest : public testing::Test {
protected:
    std::shared_ptr<Graph> graph;
    ops::QuantBatchMatmulV4ToV3FusionPass pass;
    decltype(fe::PlatformInfoManager::Instance().platform_info_map_) saved;
    fe::OptionalInfo savedOptional;

    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        saved = manager.platform_info_map_;
        fe::PlatformInfo unused;
        (void)manager.GetPlatformInfoWithOutSocVersion(unused, savedOptional);
        fe::OptionalInfo optional;
        optional.soc_version = "v4v3_pergroup_ut";
        fe::PlatformInfo info;
        info.ai_core_intrinsic_dtype_map["Intrinsic_mmad"] = {"s8s4"};
        manager.platform_info_map_.clear();
        manager.platform_info_map_[optional.soc_version] = info;
        manager.SetOptionalCompilationInfo(optional);
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_ = saved;
        manager.SetOptionalCompilationInfo(savedOptional);
    }

    GNode MakeInput(const char* name, DataType type, std::vector<int64_t> shape)
    {
        ge::es::CompliantNodeBuilder builder(graph.get());
        auto desc = MakeDesc(type, shape);
        auto node = builder.Name(name)
                        .OpType("Data")
                        .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .InstanceOutputDataType("y", type)
                        .InstanceOutputFormat("y", FORMAT_ND)
                        .InstanceOutputShape("y", shape)
                        .Build();
        EXPECT_EQ(node.UpdateOutputDesc(0, desc), GRAPH_SUCCESS);
        return node;
    }

    GNode MakeQbmmV4(DataType x2ScaleType, std::vector<int64_t> x2ScaleShape, bool hasYScale, int64_t groupSize,
                     DataType yType)
    {
        auto a = MakeInput("x1", DT_INT8, {4, 128});
        auto b = MakeInput("x2", DT_INT8, {128, 64});
        auto x2Scale = MakeInput("x2_scale", x2ScaleType, x2ScaleShape);
        ge::es::CompliantNodeBuilder builder(graph.get());
        builder.Name("qbmm_v4").OpType("QuantBatchMatmulV4");
        builder.IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"x1_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"x2_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"y_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"x1_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"x2_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"y_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                             {"x2_table", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}});
        auto desc = MakeDesc(yType, {4, 64});
        auto node = builder.IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .InstanceOutputDataType("y", yType)
                        .InstanceOutputFormat("y", FORMAT_ND)
                        .InstanceOutputShape("y", {4, 64})
                        .Build();
        EXPECT_EQ(node.UpdateOutputDesc(0, desc), GRAPH_SUCCESS);
        EXPECT_EQ(graph->AddDataEdge(a, 0, node, V4_X1), GRAPH_SUCCESS);
        EXPECT_EQ(node.UpdateInputDesc(V4_X1, MakeDesc(DT_INT8, {4, 128})), GRAPH_SUCCESS);
        EXPECT_EQ(graph->AddDataEdge(b, 0, node, V4_X2), GRAPH_SUCCESS);
        EXPECT_EQ(node.UpdateInputDesc(V4_X2, MakeDesc(DT_INT8, {128, 64})), GRAPH_SUCCESS);
        EXPECT_EQ(graph->AddDataEdge(x2Scale, 0, node, V4_X2_SCALE), GRAPH_SUCCESS);
        EXPECT_EQ(node.UpdateInputDesc(V4_X2_SCALE, MakeDesc(x2ScaleType, x2ScaleShape)), GRAPH_SUCCESS);
        if (hasYScale) {
            auto yScale = MakeInput("y_scale", DT_FLOAT, {1});
            EXPECT_EQ(graph->AddDataEdge(yScale, 0, node, V4_Y_SCALE), GRAPH_SUCCESS);
            EXPECT_EQ(node.UpdateInputDesc(V4_Y_SCALE, MakeDesc(DT_FLOAT, {1})), GRAPH_SUCCESS);
        }
        int32_t dtypeAttr = static_cast<int32_t>(yType);
        // ge::GNode::SetAttr needs an lvalue for bool values; literals cannot bind.
        bool transX1 = false;
        bool transX2 = false;
        node.SetAttr("dtype", dtypeAttr);
        node.SetAttr("transpose_x1", transX1);
        node.SetAttr("transpose_x2", transX2);
        int64_t gs = groupSize;
        node.SetAttr("group_size", gs);
        return node;
    }

    Status Run()
    {
        CustomPassContext context;
        return pass.Run(graph, context);
    }

    int CountType(const char* type)
    {
        int count = 0;
        for (auto& node : graph->GetAllNodes()) {
            AscendString actual;
            node.GetType(actual);
            if (actual == type) {
                ++count;
            }
        }
        return count;
    }
};

// Plain per-channel INT8 V4 (1-D scale, group_size=0, no y_scale): downgrades to V3.
// The INT8 branch must NOT block the downgrade without pergroup signals (review C05).
TEST_F(QuantBatchMatmulV4ToV3PergroupProtectionTest, PerchannelInt8Downgrades)
{
    graph = std::make_shared<Graph>("v4v3_perchannel_int8");
    MakeQbmmV4(DT_UINT64, {64}, false, 0, DT_INT8);
    ASSERT_EQ(Run(), GRAPH_SUCCESS);
    EXPECT_EQ(CountType("QuantBatchMatmulV4"), 0);
    EXPECT_EQ(CountType("QuantBatchMatmulV3"), 1);
}

// Pergroup INT8 V4 (multi-dim FP32 scale, group_size=64, no y_scale): kept as V4.
TEST_F(QuantBatchMatmulV4ToV3PergroupProtectionTest, PergroupInt8KeptAsV4)
{
    graph = std::make_shared<Graph>("v4v3_pergroup_int8");
    MakeQbmmV4(DT_FLOAT, {2, 64}, false, 64, DT_INT8);
    ASSERT_EQ(Run(), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountType("QuantBatchMatmulV4"), 1);
    EXPECT_EQ(CountType("QuantBatchMatmulV3"), 0);
}

// Requant INT8 V4 (y_scale connected): kept as V4 (y_scale has no V3 mapping).
TEST_F(QuantBatchMatmulV4ToV3PergroupProtectionTest, RequantInt8KeptAsV4)
{
    graph = std::make_shared<Graph>("v4v3_requant_int8");
    MakeQbmmV4(DT_FLOAT, {2, 64}, true, 64, DT_INT8);
    ASSERT_EQ(Run(), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountType("QuantBatchMatmulV4"), 1);
    EXPECT_EQ(CountType("QuantBatchMatmulV3"), 0);
}

// Group_size > 0 with 1-D scale: kept as V4 (group_size is a V4-only signal).
TEST_F(QuantBatchMatmulV4ToV3PergroupProtectionTest, GroupSizePositiveKeptAsV4)
{
    graph = std::make_shared<Graph>("v4v3_groupsize_int8");
    MakeQbmmV4(DT_UINT64, {64}, false, 64, DT_INT8);
    ASSERT_EQ(Run(), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountType("QuantBatchMatmulV4"), 1);
}

// Multi-dim x2_scale alone (group_size=0, no y_scale): kept as V4 (per-group scale has no V3 carrier).
TEST_F(QuantBatchMatmulV4ToV3PergroupProtectionTest, MultiDimX2ScaleKeptAsV4)
{
    graph = std::make_shared<Graph>("v4v3_multidim_x2scale_int8");
    MakeQbmmV4(DT_UINT64, {2, 64}, false, 0, DT_INT8);
    ASSERT_EQ(Run(), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountType("QuantBatchMatmulV4"), 1);
    EXPECT_EQ(CountType("QuantBatchMatmulV3"), 0);
}
} // namespace
