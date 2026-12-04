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
 * \file test_fused_quant_mat_mul_fusion_pass.cpp
 * \brief UT for FusedQuantMatMulFusionPass (review C06): QBMMV3/V4 -> Relu -> [AscendQuant] => FQMM.
 * Covers the per-group (relu + optional requant via y_scale) and per-channel branches, the
 * V4+relu+requant semantic-reorder guard, and the y/y_scale binding.
 */

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "../../../../op_graph/fusion_pass/mc62/fused_quant_mat_mul_fusion_pass.h"

using namespace ge;

namespace {
constexpr int32_t V3_X1 = 0;
constexpr int32_t V3_X2 = 1;
constexpr int32_t V3_BIAS = 4;
constexpr int32_t V3_SCALE = 2;

TensorDesc Desc(DataType type, std::vector<int64_t> shape = {16, 64})
{
    TensorDesc desc(Shape(shape), FORMAT_ND, type);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    return desc;
}

// Matches the platform SetUp in test_matmul_quant_to_fixpipe_fusion_pass.cpp so the s8s4 gate opens.
class FusedQuantMatMulFusionPassTest : public testing::Test {
protected:
    std::shared_ptr<Graph> graph;
    ops::FusedQuantMatMulFusionPass pass;
    decltype(fe::PlatformInfoManager::Instance().platform_info_map_) saved;
    fe::OptionalInfo savedOptional;
    bool platformSaved = false;
    std::map<std::string, GNode> nodes;

    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        saved = manager.platform_info_map_;
        platformSaved = true;
        fe::PlatformInfo unused;
        (void)manager.GetPlatformInfoWithOutSocVersion(unused, savedOptional);
        fe::OptionalInfo optional;
        optional.soc_version = "fqmm_ut";
        fe::PlatformInfo info;
        info.ai_core_intrinsic_dtype_map["Intrinsic_mmad"] = {"s8s4"};
        info.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"s32"};
        manager.platform_info_map_.clear();
        manager.platform_info_map_[optional.soc_version] = info;
        manager.SetOptionalCompilationInfo(optional);
    }

    void TearDown() override
    {
        if (!platformSaved) {
            return;
        }
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_ = saved;
        manager.SetOptionalCompilationInfo(savedOptional);
    }

    GNode Make(const char* name, const char* type, const TensorDesc& output, size_t inputs = 0)
    {
        ge::es::CompliantNodeBuilder builder(graph.get());
        builder.Name(name).OpType(type);
        if (inputs == 5) {
            // QuantBatchMatmulV3 IR ports 0-4: x1, x2, scale, offset, bias (the pass reads 2/4).
            builder.IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                 {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                 {"scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                 {"offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                 {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}});
        } else if (inputs == 6) {
            // QuantBatchMatmulV4 IR ports 0-5: x1, x2, bias, x1_scale, x2_scale, y_scale (the pass reads 4/5).
            builder.IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                 {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                 {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                 {"x1_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                 {"x2_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                 {"y_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}});
        } else {
            builder.IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}});
        }
        auto node = builder.IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .InstanceOutputDataType("y", output.GetDataType())
                        .InstanceOutputFormat("y", output.GetFormat())
                        .InstanceOutputShape("y", output.GetShape().GetDims())
                        .Build();
        EXPECT_EQ(node.UpdateOutputDesc(0, output), GRAPH_SUCCESS);
        nodes[name] = node;
        return node;
    }

    void Link(GNode& from, GNode& to, int port = 0)
    {
        TensorDesc desc;
        ASSERT_EQ(from.GetOutputDesc(0, desc), GRAPH_SUCCESS);
        ASSERT_EQ(graph->AddDataEdge(from, 0, to, port), GRAPH_SUCCESS);
        ASSERT_EQ(to.UpdateInputDesc(port, desc), GRAPH_SUCCESS);
    }

    // Builds a QBMMV3(pergroup) or QBMMV3(perchannel) node with optional bias and y_scale.
    GNode MakeQbmm(DataType scaleType, std::vector<int64_t> scaleShape, int64_t groupSize, bool withBias,
                   DataType yType)
    {
        auto a = Make("a", "Data", Desc(DT_INT8, {4, 128}));
        auto b = Make("b", "Data", Desc(DT_INT8, {128, 64}));
        auto scale = Make("scale", "Data", Desc(scaleType, scaleShape));
        auto qbmm = Make("qbmm", "QuantBatchMatmulV3", Desc(yType, {4, 64}), 5);
        Link(a, qbmm, V3_X1);
        Link(b, qbmm, V3_X2);
        Link(scale, qbmm, V3_SCALE);
        if (withBias) {
            auto bias = Make("bias", "Data", Desc(DT_FLOAT16, {64}));
            Link(bias, qbmm, V3_BIAS);
        }
        int32_t dtypeAttr = static_cast<int32_t>(yType);
        int64_t gs = groupSize;
        // ge::GNode::SetAttr needs an lvalue for bool/float values; literals cannot bind.
        bool transX1 = false;
        bool transX2 = false;
        qbmm.SetAttr("dtype", dtypeAttr);
        qbmm.SetAttr("transpose_x1", transX1);
        qbmm.SetAttr("transpose_x2", transX2);
        qbmm.SetAttr("group_size", gs);
        return qbmm;
    }

    GNode MakeRelu(GNode& input)
    {
        auto relu = Make("relu", "Relu", Desc(DT_FLOAT16, {4, 64}));
        Link(input, relu, 0);
        return relu;
    }

    GNode MakeQuant(GNode& input, float scale)
    {
        auto quant = Make("quant", "AscendQuant", Desc(DT_INT8, {4, 64}));
        Link(input, quant, 0);
        float offsetAttr = 0.0f;
        quant.SetAttr("scale", scale);
        quant.SetAttr("offset", offsetAttr);
        return quant;
    }

    GNode* FindType(const char* type)
    {
        for (auto& node : graph->GetDirectNode()) {
            AscendString actual;
            node.GetType(actual);
            if (actual == type) {
                return &node;
            }
        }
        return nullptr;
    }

    Status Run()
    {
        CustomPassContext context;
        return pass.Fuse(graph, context);
    }
};

// Pergroup 2-node (relu only): QBMMV3(pergroup, FP16 y) -> Relu -> FQMM(pergroup, relu, no y_scale)
TEST_F(FusedQuantMatMulFusionPassTest, PergroupReluOnlyFusesToFqmm)
{
    graph = std::make_shared<Graph>("fqmm_pergroup_relu");
    nodes.clear();
    auto qbmm = MakeQbmm(DT_FLOAT, {2, 64}, 64, true, DT_FLOAT16);
    auto relu = MakeRelu(qbmm);
    auto consumer = Make("consumer", "Identity", Desc(DT_FLOAT16, {4, 64}));
    Link(relu, consumer);
    ASSERT_EQ(Run(), GRAPH_SUCCESS);
    auto fqmm = FindType("FusedQuantMatMul");
    ASSERT_NE(fqmm, nullptr);
    // Pergroup: fused_op_type = relu, group_size preserved.
    AscendString fusedOpType;
    int64_t groupSize = 0;
    ASSERT_EQ(fqmm->GetAttr("fused_op_type", fusedOpType), GRAPH_SUCCESS);
    ASSERT_EQ(fqmm->GetAttr("group_size", groupSize), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(fusedOpType.GetString()), "relu");
    EXPECT_EQ(groupSize, 64);
    EXPECT_EQ(graph->FindNodeByName("qbmm"), nullptr);
    EXPECT_EQ(graph->FindNodeByName("relu"), nullptr);
}

// Pergroup 3-node (relu + requant): y_scale const carries the AscendQuant scale.
TEST_F(FusedQuantMatMulFusionPassTest, PergroupReluRequantFusesWithYScale)
{
    graph = std::make_shared<Graph>("fqmm_pergroup_requant");
    nodes.clear();
    auto qbmm = MakeQbmm(DT_FLOAT, {2, 64}, 64, false, DT_FLOAT16);
    auto relu = MakeRelu(qbmm);
    auto quant = MakeQuant(relu, 1.5f);
    auto consumer = Make("consumer", "Identity", Desc(DT_INT8, {4, 64}));
    Link(quant, consumer);
    ASSERT_EQ(Run(), GRAPH_SUCCESS);
    auto fqmm = FindType("FusedQuantMatMul");
    ASSERT_NE(fqmm, nullptr);
    AscendString type;
    TensorDesc yDesc;
    ASSERT_EQ(fqmm->GetOutputDesc(0, yDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_INT8);
    // The y_scale input (port 5) is connected via a generated Const.
    int32_t yScalePort = -1;
    ASSERT_EQ(fqmm->GetInputIndexByName("y_scale", yScalePort), GRAPH_SUCCESS);
    auto yScale = fqmm->GetInDataNodesAndPortIndexs(yScalePort).first;
    ASSERT_NE(yScale, nullptr);
    ASSERT_EQ(yScale->GetType(type), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(type.GetString()), "Const");
}

// Perchannel 2-node: QBMMV3(perchannel, UINT64 scale) -> Relu -> FQMM(perchannel, relu).
TEST_F(FusedQuantMatMulFusionPassTest, PerchannelReluFusesToFqmm)
{
    graph = std::make_shared<Graph>("fqmm_perchannel_relu");
    nodes.clear();
    auto qbmm = MakeQbmm(DT_UINT64, {64}, 0, false, DT_FLOAT16);
    auto relu = MakeRelu(qbmm);
    auto consumer = Make("consumer", "Identity", Desc(DT_FLOAT16, {4, 64}));
    Link(relu, consumer);
    ASSERT_EQ(Run(), GRAPH_SUCCESS);
    auto fqmm = FindType("FusedQuantMatMul");
    ASSERT_NE(fqmm, nullptr);
    int64_t groupSize = -1;
    ASSERT_EQ(fqmm->GetAttr("group_size", groupSize), GRAPH_SUCCESS);
    EXPECT_EQ(groupSize, 0);
}

// QBMMV4 with y_scale + Relu: rejected (requant already inside V4, relu-after is a semantic reorder).
TEST_F(FusedQuantMatMulFusionPassTest, V4WithYScaleAndReluIsRejected)
{
    graph = std::make_shared<Graph>("fqmm_v4_y_scale_relu");
    nodes.clear();
    auto a = Make("a", "Data", Desc(DT_INT8, {4, 128}));
    auto b = Make("b", "Data", Desc(DT_INT8, {128, 64}));
    auto scale = Make("scale", "Data", Desc(DT_FLOAT, {2, 64}));
    auto yScale = Make("y_scale", "Data", Desc(DT_FLOAT, {1}));
    auto qbmm4 = Make("qbmm4", "QuantBatchMatmulV4", Desc(DT_INT8, {4, 64}), 6);
    Link(a, qbmm4, 0);
    Link(b, qbmm4, 1);
    Link(scale, qbmm4, 4);  // x2_scale
    Link(yScale, qbmm4, 5); // y_scale connected
    int32_t dtypeAttr = static_cast<int32_t>(DT_INT8);
    int64_t gs = 64;
    bool transX1 = false;
    bool transX2 = false;
    qbmm4.SetAttr("dtype", dtypeAttr);
    qbmm4.SetAttr("transpose_x1", transX1);
    qbmm4.SetAttr("transpose_x2", transX2);
    qbmm4.SetAttr("group_size", gs);
    auto relu = MakeRelu(qbmm4);
    auto consumer = Make("consumer", "Identity", Desc(DT_INT8, {4, 64}));
    Link(relu, consumer);
    // The v4+relu+y_scale pattern is rejected; graph stays unchanged.
    ASSERT_EQ(Run(), GRAPH_NOT_CHANGED);
    EXPECT_NE(graph->FindNodeByName("qbmm4"), nullptr);
    EXPECT_NE(graph->FindNodeByName("relu"), nullptr);
}
} // namespace
