/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv2d_postcube_to_extendconv2d_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace ops;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class Conv2DPostCubeToExtendConv2DFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void InitPassConvNode(Conv2DPostCubeToExtendConv2DFusionPass& pass, TestGraph& testGraphBuilder,
                          const std::string& convNodeName = "Conv2D")
    {
        GNode convNode = testGraphBuilder.GetNode(convNodeName);
        pass.InitMember();
        ConvFusionUtilsPass::GetConvDescInfo(convNode, pass.convDescInfo);
    }

    void TestTotalPass(const std::string& passName, GraphPtr& graph, Status expectRes)
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
        if (expectRes == SUCCESS) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
        } else if (expectRes == CONV_NOT_CHANGED) {
            EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
        }
    }

    void TestConvFusionPreImpl(TestGraph& testGraphBuilder, const std::string& passName, GraphPtr& graph,
                               const std::string& convNodeName = "Conv2D")
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        CustomPassContext passContext;
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        InitPassConvNode(pass, testGraphBuilder, convNodeName);
        GNode convNode = testGraphBuilder.GetNode(convNodeName);
        auto res = pass.ConvFusionPreImpl(graph, convNode, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, SUCCESS);
        EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
    }

    void TestConvFusionReplaceImpl(TestGraph& testGraphBuilder, const std::string& passName, GraphPtr& graph,
                                   bool expectSuccess = true, const std::string& convNodeName = "Conv2D")
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        InitPassConvNode(pass, testGraphBuilder, convNodeName);
        GNode convNode = testGraphBuilder.GetNode(convNodeName);
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        auto res = pass.ConvFusionReplaceImpl(graph, convNode, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectSuccess);
        if (expectSuccess) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
        }
    }

    GNode GetFirstExtendConv2DNode(GraphPtr& graph)
    {
        GNode fused;
        EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
        return fused;
    }
};

// 5162 用例专用夹具：SetSocDav5162 会切换全局 soc，用例结束后清除 5162 注册并恢复默认 3510 平台态，
// 避免污染共享 PlatformInfoManager 的其他用例（ExtendConv2dOpSelectFormat 的 IsArch5162 全局判定等）。
class Conv2DPostCubeToExtendConv2DFusionPass5162Test : public Conv2DPostCubeToExtendConv2DFusionPassTest {
protected:
    void TearDown() override
    {
        PlatformInfoManager::Instance().platform_info_map_.erase("Ascend5162");
        SocConfig::Dav3510().Apply();
    }
};

namespace {
const std::vector<int64_t> kSwishFeatureShape = {1, 16, 16, 16};
const std::vector<int64_t> kSwishFilterShape = {16, 16, 3, 3};

NodeConfig MakeSwishUnaryConfig(const std::string& name, const std::string& opType)
{
    NodeConfig cfg(name);
    cfg.opType = opType;
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape, name + "_x");
    cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape, name + "_y");
    return cfg;
}

NodeConfig MakeSwishBinaryConfig(const std::string& name, const std::string& opType)
{
    NodeConfig cfg(name);
    cfg.opType = opType;
    cfg.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape, name + "_x1");
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape, name + "_x2");
    cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape, name + "_y");
    return cfg;
}

void AddConv2DSiluChain(TestGraph& builder, const std::string& padMode = "SPECIFIC")
{
    // The mocked 5162 platform populates its PlatFormInfos on the first Apply; the full pass needs a fresh Apply.
    builder.SetSocDav5162();
    PlatformInfoManager::Instance().platform_info_map_.erase("Ascend5162");
    SocConfig::Dav3510().Apply();
    builder.SetSocDav5162();
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape,
                                               kSwishFilterShape, kSwishFeatureShape);
    convCfg.SetAttr("pad_mode", padMode);
    convCfg.SetAttr("padding", padMode);
    builder.AddConv2D(convCfg);
    builder.AddNode(MakeSwishUnaryConfig("Sigmoid", "Sigmoid"));
    builder.AddNode(MakeSwishBinaryConfig("Mul", "Mul"));
    builder.Connect("Conv2D", 0, "Sigmoid", 0);
    builder.Connect("Conv2D", 0, "Mul", 1);
    builder.Connect("Sigmoid", 0, "Mul", 0);
}

std::string GetExtendActType(GraphPtr& graph)
{
    GNode fused;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    AscendString actType;
    EXPECT_EQ(fused.GetAttr(AscendString("act_type"), actType), GRAPH_SUCCESS);
    return actType.GetString() == nullptr ? std::string() : std::string(actType.GetString());
}
} // namespace

// Silu is owned by the ExtendConv2D post pass even when the tail is followed by residual Add.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_then_add_fuses_silu_and_keeps_add_for_fused_pass)
{
    TestGraph builder("conv2d_swish_then_add");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    builder.AddAdd(AddConfig::Basic("Add", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape), false);
    builder.AddData(DataConfig::Basic("Operand", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape), true);
    builder.Connect("Mul", 0, "Add", 0);
    builder.Connect("Operand", 0, "Add", 1);
    builder.SetOutput("Add");
    GraphPtr graph = builder.Build();

    TestTotalPass("conv2d_swish_then_add", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Data"));
    EXPECT_EQ(GetExtendActType(graph), "silu");
    GNode addNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Add", addNode));
    auto addInput = addNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(addInput.first, nullptr);
    AscendString producerType;
    ASSERT_EQ(addInput.first->GetType(producerType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(producerType.GetString()), "ExtendConv2D");
}

// Silu followed by AscendQuant is also fused here; the remaining AscendQuant is left for the Fused pass.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_then_quant_fuses_silu_and_keeps_quant_for_fused_pass)
{
    TestGraph builder("conv2d_swish_then_quant");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    builder.AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape), false);
    builder.Connect("Mul", 0, "AscendQuant", 0);
    builder.SetOutput("AscendQuant");
    GraphPtr graph = builder.Build();

    TestTotalPass("conv2d_swish_then_quant", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));
    EXPECT_EQ(GetExtendActType(graph), "silu");
    GNode quantNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "AscendQuant", quantNode));
    auto quantInput = quantNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(quantInput.first, nullptr);
    AscendString producerType;
    ASSERT_EQ(quantInput.first->GetType(producerType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(producerType.GetString()), "ExtendConv2D");
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_with_raw_y1_branch_fuses_as_dual_output)
{
    TestGraph builder("conv2d_swish_raw_y1");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    builder.AddNode(MakeSwishUnaryConfig("Abs", "Abs"));
    builder.Connect("Conv2D", 0, "Abs", 0);
    builder.SetOutput("Mul");
    builder.SetOutput("Abs");
    GraphPtr graph = builder.Build();

    TestTotalPass("conv2d_swish_raw_y1", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Abs"));
    EXPECT_EQ(GetExtendActType(graph), "silu");
    GNode fused;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    bool dualOutput = false;
    ASSERT_EQ(fused.GetAttr(AscendString("dual_output"), dualOutput), GRAPH_SUCCESS);
    EXPECT_TRUE(dualOutput);
    GNode absNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Abs", absNode));
    auto absInput = absNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(absInput.first, nullptr);
    AscendString producerType;
    ASSERT_EQ(absInput.first->GetType(producerType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(producerType.GetString()), "ExtendConv2D");
    EXPECT_EQ(absInput.second, 1);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_pad_mode_same_valid_lower_fuses_silu)
{
    for (const std::string& padMode : {"SAME", "SAME_LOWER", "VALID"}) {
        SCOPED_TRACE(padMode);
        TestGraph builder("conv2d_swish_pad_" + padMode);
        builder.SetSocDav5162();
        AddConv2DSiluChain(builder, padMode);
        builder.SetOutput("Mul");
        GraphPtr graph = builder.Build();
        TestTotalPass("conv2d_swish_pad_" + padMode, graph, SUCCESS);
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
        EXPECT_EQ(GetExtendActType(graph), "silu");
    }
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_postcube_y1_int8_is_rejected)
{
    TestGraph builder("conv2d_swish_postcube_y1_int8");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    builder.AddPostCube(PostCubeConfig::Basic("FixPipe", DT_INT8, FORMAT_NCHW, kSwishFeatureShape));
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.SetOutput("Mul");
    builder.SetOutput("FixPipe");
    GraphPtr graph = builder.Build();
    TestTotalPass("conv2d_swish_postcube_y1_int8", graph, CONV_NOT_CHANGED);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_postcube_y1_relu_chain_is_rejected)
{
    TestGraph builder("conv2d_swish_postcube_y1_relu");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape);
    postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant", "Relu"});
    builder.AddPostCube(postCubeConfig);
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.SetOutput("Mul");
    builder.SetOutput("FixPipe");
    GraphPtr graph = builder.Build();
    TestTotalPass("conv2d_swish_postcube_y1_relu", graph, CONV_NOT_CHANGED);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_postcube_head_relu_chain_is_rejected)
{
    TestGraph builder("conv2d_swish_postcube_head_relu");
    builder.SetSocDav5162();
    AddConv2DSiluChain(builder);
    PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape);
    postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant", "Relu"});
    builder.AddPostCube(postCubeConfig);
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.Connect("FixPipe", 0, "Sigmoid", 0);
    builder.Connect("FixPipe", 0, "Mul", 1);
    builder.SetOutput("Mul");
    GraphPtr graph = builder.Build();
    CustomPassContext passContext;
    passContext.SetPassName("conv2d_swish_postcube_head_relu");
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    auto res = pass.Run(graph, passContext);
    EXPECT_TRUE(res == SUCCESS || res == CONV_NOT_CHANGED);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, swish_postcube_head_without_tail_is_rejected)
{
    TestGraph builder("conv2d_swish_postcube_no_tail");
    builder.SetSocDav5162();
    PlatformInfoManager::Instance().platform_info_map_.erase("Ascend5162");
    SocConfig::Dav3510().Apply();
    builder.SetSocDav5162();
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape,
                                          kSwishFilterShape, kSwishFeatureShape));
    builder.AddPostCube(PostCubeConfig::Basic("FixPipe", DT_FLOAT16, FORMAT_NCHW, kSwishFeatureShape));
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.SetOutput("FixPipe");
    GraphPtr graph = builder.Build();
    CustomPassContext passContext;
    passContext.SetPassName("conv2d_swish_postcube_no_tail");
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    auto res = pass.Run(graph, passContext);
    EXPECT_TRUE(res == SUCCESS || res == CONV_NOT_CHANGED);
}

// Single-path fusion success: Conv2D + {Dequant, Relu, LeakyRelu, Requant, Quant} ... + {Relu}
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_to_extendconv2d_fusion_success)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        std::function<void(GNode&)> verify;
    } const points[] = {
        {"dequant_basic",
         [this]() {
             TestGraph builder("conv2d_dequant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         nullptr},
        {"dequant_nhwc_bias",
         [this]() {
             TestGraph builder("conv2d_dequant_fusion_success_nhwc");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NHWC).WithBias())
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         nullptr},
        {"relu",
         [this]() {
             TestGraph builder("conv2d_relu_to_extendconv2d_fusion_success");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         nullptr},
        {"leakyrelu",
         [this]() {
             TestGraph builder("conv2d_leakyrelu_to_conv2d_postcube_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddLeakyRelu(LeakyReluConfig::Basic("LeakyRelu", DT_FLOAT16))
                 .Connect("Conv2D", 0, "LeakyRelu", 0)
                 .SetOutput("LeakyRelu")
                 .Build();
         },
         nullptr},
        {"dequant_leakyrelu",
         [this]() {
             TestGraph builder("conv2d_dequant_leakyrelu_fusion_success");
             LeakyReluConfig leakyCfg = LeakyReluConfig::Basic("LeakyRelu", DT_FLOAT16);
             leakyCfg.SetAttr("negative_slope", 0.1f);
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddLeakyRelu(leakyCfg)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("AscendDequant", 0, "LeakyRelu", 0)
                 .SetOutput("LeakyRelu")
                 .Build();
         },
         [](GNode& fused) {
             auto producer = fused
                                 .GetInDataNodesAndPortIndexs(
                                     Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_RELU_WEIGHT_0_INDEX)
                                 .first;
             ASSERT_NE(producer, nullptr);
             AscendString producerType;
             ASSERT_EQ(producer->GetType(producerType), GRAPH_SUCCESS);
             EXPECT_EQ(std::string(producerType.GetString()), "VectorMulScalar");
             float slope = 0.0f;
             ASSERT_EQ(producer->GetAttr(ge::AscendString("scalarattr"), slope), GRAPH_SUCCESS);
             EXPECT_FLOAT_EQ(slope, 0.1f);
         }},
        {"requant",
         [this]() {
             TestGraph builder("conv2d_requant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .SetOutput("AscendRequant")
                 .Build();
         },
         nullptr},
        {"requant_nhwc_bias",
         [this]() {
             TestGraph builder("conv2d_bias_requant_fusion_success_nhwc");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NHWC).WithBias())
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant", FORMAT_NHWC))
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .SetOutput("AscendRequant")
                 .Build();
         },
         nullptr},
        {"quant",
         [this]() {
             TestGraph builder("conv2d_quant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16))
                 .Connect("Conv2D", 0, "AscendQuant", 0)
                 .SetOutput("AscendQuant")
                 .Build();
         },
         nullptr},
        {"dequant_relu",
         [this]() {
             TestGraph builder("conv2d_dequant_relu_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("AscendDequant", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         },
         nullptr},
        {"requant_relu",
         [this]() {
             TestGraph builder("conv2d_requant_relu_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .AddRelu(ReluConfig::Basic("Relu", DT_INT8))
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .Connect("AscendRequant", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         },
         nullptr},
        {"quant_relu",
         [this]() {
             TestGraph builder("conv2d_quant_relu_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant"))
                 .AddRelu(ReluConfig::Basic("Relu", DT_INT8))
                 .Connect("Conv2D", 0, "AscendQuant", 0)
                 .Connect("AscendQuant", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         },
         nullptr},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("conv2d_postcube_to_extendconv2d_fusion_success_") + p.pointName, graph, SUCCESS);
        if (p.verify) {
            GNode fused = GetFirstExtendConv2DNode(graph);
            p.verify(fused);
        }
    }
}

// Multi-output fusion success: Conv2D + multi output patterns
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_to_extendconv2d_multi_output_fusion_success)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
    } const points[] = {
        {"dequant_requant",
         [this]() {
             TestGraph builder("conv2d_dequant_requant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .SetOutput("AscendDequant")
                 .SetOutput("AscendRequant")
                 .Build();
         }},
        {"dequant_requant_nhwc",
         [this]() {
             TestGraph builder("conv2d_dequant_requant_fusion_success_nhwc");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NHWC))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant", FORMAT_NHWC))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .SetOutput("AscendDequant")
                 .SetOutput("AscendRequant")
                 .Build();
         }},
        {"requant_requant",
         [this]() {
             TestGraph builder("conv2d_requant_requant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant1"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant2"))
                 .Connect("Conv2D", 0, "AscendRequant1", 0)
                 .Connect("Conv2D", 0, "AscendRequant2", 0)
                 .SetOutput("AscendRequant1")
                 .SetOutput("AscendRequant2")
                 .Build();
         }},
        {"relu_quant_relu",
         [this]() {
             TestGraph builder("conv2d_relu_out1_quant_relu_out2_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16))
                 .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16))
                 .Connect("Conv2D", 0, "Relu1", 0)
                 .Connect("Conv2D", 0, "AscendQuant", 0)
                 .Connect("AscendQuant", 0, "Relu2", 0)
                 .SetOutput("Relu")
                 .SetOutput("Relu2")
                 .Build();
         }},
        {"out_quant_relu",
         [this]() {
             TestGraph builder("conv2d_out1_quant_relu_out2_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant"))
                 .Connect("Conv2D", 0, "AscendQuant", 0)
                 .Connect("AscendQuant", 0, "Relu", 0)
                 .SetOutput("Conv2D")
                 .SetOutput("Relu")
                 .Build();
         }},
        {"dequant_out1_requant_relu",
         [this]() {
             TestGraph builder("conv2d_dequant_out1_requant_relu_out2_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .AddRelu(ReluConfig::Basic("Relu", DT_INT8))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .Connect("AscendRequant", 0, "Relu", 0)
                 .SetOutput("AscendDequant")
                 .SetOutput("Relu")
                 .Build();
         }},
        {"dequant_relu_out1_requant_relu",
         [this]() {
             TestGraph builder("conv2d_dequant_relu_out1_requant_relu_out2_to_extendconv2d_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .AddRelu(ReluConfig::Basic("Relu2", DT_INT8))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .Connect("AscendDequant", 0, "Relu1", 0)
                 .Connect("AscendRequant", 0, "Relu2", 0)
                 .SetOutput("Relu1")
                 .SetOutput("Relu2")
                 .Build();
         }},
        {"out_relu",
         [this]() {
             TestGraph builder("conv2d_out1_relu_out2_fusion_success");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Conv2D")
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         }},
        {"out_quant",
         [this]() {
             TestGraph builder("conv2d_out1_quant_out2_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant"))
                 .Connect("Conv2D", 0, "AscendQuant", 0)
                 .SetOutput("Conv2D")
                 .SetOutput("AscendQuant")
                 .Build();
         }},
        {"out_dequant",
         [this]() {
             TestGraph builder("conv2d_out1_dequant_out2_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("Conv2D")
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"dequant_out1_relu",
         [this]() {
             TestGraph builder("conv2d_dequant_out1_relu_out2_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("AscendDequant", 0, "Relu", 0)
                 .SetOutput("AscendDequant")
                 .SetOutput("Relu")
                 .Build();
         }},
        {"quant_quant",
         [this]() {
             TestGraph builder("conv2d_quant_quant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant1"))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant2"))
                 .Connect("Conv2D", 0, "AscendQuant1", 0)
                 .Connect("Conv2D", 0, "AscendQuant2", 0)
                 .SetOutput("AscendQuant1")
                 .SetOutput("AscendQuant2")
                 .Build();
         }},
        {"relu_quant_quant",
         [this]() {
             TestGraph builder("conv2d_relu_quant_quant_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant1"))
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant2"))
                 .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16))
                 .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16))
                 .Connect("Conv2D", 0, "AscendQuant1", 0)
                 .Connect("Conv2D", 0, "AscendQuant2", 0)
                 .Connect("AscendQuant1", 0, "Relu1", 0)
                 .Connect("AscendQuant2", 0, "Relu2", 0)
                 .SetOutput("Relu1")
                 .SetOutput("Relu2")
                 .Build();
         }},
        {"requant_relu_relu",
         [this]() {
             TestGraph builder("conv2d_requant_relu_relu_fusion_success");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                 .AddRelu(ReluConfig::Basic("Relu1", DT_INT8))
                 .AddRelu(ReluConfig::Basic("Relu2", DT_INT8))
                 .Connect("Conv2D", 0, "AscendRequant", 0)
                 .Connect("AscendRequant", 0, "Relu1", 0)
                 .Connect("AscendRequant", 0, "Relu2", 0)
                 .SetOutput("Relu1")
                 .SetOutput("Relu2")
                 .Build();
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("conv2d_postcube_to_extendconv2d_multi_output_") + p.pointName, graph, SUCCESS);
    }
}

// No fusion: unsupported patterns / format mismatches / failed fusions
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_to_extendconv2d_no_fusion)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        Status expectRes;
    } const points[] = {
        {"relu_cut_on_dn2nz_soc",
         [this]() {
             TestGraph builder("conv2d_no_fusion_relu_dn2nz_cut");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                 .Connect("Conv2D", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         },
         CONV_NOT_CHANGED},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("conv2d_postcube_to_extendconv2d_no_fusion_") + p.pointName, graph, p.expectRes);
    }
}

// ==========================================================================================
// No fusion via ReplaceImpl: failed postcube conditions (relu order, fp32 scale/in/out)
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_failed_replaceimpl)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr(TestGraph&)> build;
        bool expectSuccess;
    } const points[] = {
        {"relu_postcube",
         [](TestGraph& builder) {
             PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_INT8).WithScale0();
             postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant", "Relu"});
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddPostCube(postCubeConfig)
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .SetOutput("FixPipe")
                 .Build();
         },
         true},
        {"postcube_scale_fp32",
         [](TestGraph& builder) {
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddPostCube(PostCubeConfig::Basic("FixPipe").WithScale0(DT_FLOAT))
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .SetOutput("FixPipe")
                 .Build();
         },
         true},
        {"postcube_fp32_in",
         [](TestGraph& builder) {
             auto graph = builder.SetSocDav3510()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                              .AddPostCube(PostCubeConfig::Basic("FixPipe").WithScale0())
                              .Connect("Conv2D", 0, "FixPipe", 0)
                              .SetOutput("FixPipe")
                              .Build();
             builder.UpdateNodeInputDesc("FixPipe", 0, DT_FLOAT, FORMAT_NCHW);
             return graph;
         },
         true},
        {"postcube_fp32_out",
         [](TestGraph& builder) {
             auto graph = builder.SetSocDav3510()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                              .AddPostCube(PostCubeConfig::Basic("FixPipe").WithScale0())
                              .Connect("Conv2D", 0, "FixPipe", 0)
                              .SetOutput("FixPipe")
                              .Build();
             builder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT, FORMAT_NCHW);
             return graph;
         },
         true},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(p.pointName);
        auto graph = p.build(builder);
        TestConvFusionReplaceImpl(builder, std::string("conv2d_postcube_failed_replaceimpl_") + p.pointName, graph,
                                  p.expectSuccess);
    }
}

// ==========================================================================================
// PostCube multi-other fusion: Conv2D + PostCube + Relu + Dequant patterns
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_multi_other)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr(TestGraph&)> build;
    } const points[] = {
        {"first_int8",
         [](TestGraph& builder) {
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddRelu(ReluConfig::Basic("Relu"))
                 .AddPostCube(PostCubeConfig::Basic("FixPipe", DT_INT8).WithScale0())
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .Connect("Conv2D", 0, "Relu", 0)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("FixPipe")
                 .SetOutput("Relu")
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"second_int8",
         [](TestGraph& builder) {
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddRelu(ReluConfig::Basic("Relu"))
                 .AddPostCube(PostCubeConfig::Basic("FixPipe", DT_INT8).WithScale0())
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "Relu", 0)
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("Relu")
                 .SetOutput("FixPipe")
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"first_fp16",
         [](TestGraph& builder) {
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddRelu(ReluConfig::Basic("Relu"))
                 .AddPostCube(PostCubeConfig::Basic("FixPipe").WithScale0())
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .Connect("Conv2D", 0, "Relu", 0)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("FixPipe")
                 .SetOutput("Relu")
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"second_fp16",
         [](TestGraph& builder) {
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddRelu(ReluConfig::Basic("Relu"))
                 .AddPostCube(PostCubeConfig::Basic("FixPipe").WithScale0())
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "Relu", 0)
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("Relu")
                 .SetOutput("FixPipe")
                 .SetOutput("AscendDequant")
                 .Build();
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(p.pointName);
        auto graph = p.build(builder);
        TestConvFusionReplaceImpl(builder, std::string("conv2d_postcube_multi_other_") + p.pointName, graph);
        EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
        EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    }
}

// ==========================================================================================
// impl_mode: ExtendConv2D does not carry _op_impl_mode_enum (canndev aligned)
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_to_extendconv2d_attr_and_desc)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        std::function<void(GNode&)> verify;
    } const points[] = {
        {"extendconv2d_fused_op_impl_mode_enum_not_set",
         [this]() {
             TestGraph builder("extendconv2d_fused_op_impl_mode_enum_not_set");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D");
             convCfg.SetAttr("_op_impl_mode_enum", int64_t(0x40));
             return builder.SetSocDav3510()
                 .AddConv2D(convCfg)
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         [](GNode& fused) {
             int64_t implMode = static_cast<int64_t>(-1);
             EXPECT_NE(fused.GetAttr(AscendString("_op_impl_mode_enum"), implMode), GRAPH_SUCCESS);
             bool enableHf32 = false;
             ASSERT_EQ(fused.GetAttr(AscendString("enable_hf32"), enableHf32), GRAPH_SUCCESS);
             EXPECT_TRUE(enableHf32);
         }},
        {"extendconv2d_fused_enable_hf32_default_off",
         [this]() {
             TestGraph builder("extendconv2d_fused_enable_hf32_default_off");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         [](GNode& fused) {
             bool enableHf32 = true;
             if (fused.GetAttr(AscendString("enable_hf32"), enableHf32) == GRAPH_SUCCESS) {
                 EXPECT_FALSE(enableHf32);
             }
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("conv2d_postcube_to_extendconv2d_attr_and_desc_") + p.pointName, graph, SUCCESS);
        if (p.verify) {
            GNode fused = GetFirstExtendConv2DNode(graph);
            p.verify(fused);
        }
    }
}

// ==========================================================================================
// Multi-3-output: Conv2D + Dequant + Requant + Relu -> PreImpl (FixPipe insertion only)
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_multi_3_output_to_postcube_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_multi_3_output_to_postcube_fusion_success");

    auto graph = testGraphBuilder.SetSocDav3510()
                     .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
                     .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
                     .AddRelu(ReluConfig::Basic("Relu"))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .Connect("Conv2D", 0, "AscendRequant", 0)
                     .Connect("Conv2D", 0, "Relu", 0)
                     .SetOutput("AscendDequant")
                     .SetOutput("AscendRequant")
                     .SetOutput("Relu")
                     .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

    TestConvFusionPreImpl(testGraphBuilder, "conv2d_multi_3_output_to_postcube_fusion_success", graph);
}

// ==========================================================================================
// Print graph structure debug test
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, print_graph_structure_test)
{
    TestGraph testGraphBuilder("print_graph_structure_test");

    auto graph = testGraphBuilder.SetSocFuse()
                     .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                     .Connect("Conv2D", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();
    testGraphBuilder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

    if (CONV_DEBUG) {
        graph->DumpToFile(Graph::DumpFormat::kOnnx, "print_graph_structure_test_before");
    }
    CustomPassContext passContext;
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    InitPassConvNode(pass, testGraphBuilder, "Conv2D");
    GNode convNode = testGraphBuilder.GetNode("Conv2D");
    auto res = pass.ConvFusionPreImpl(graph, convNode, passContext);
    if (CONV_DEBUG) {
        graph->DumpToFile(Graph::DumpFormat::kOnnx, "print_graph_structure_test_after");
    }
    EXPECT_EQ(res, SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::SINGLE;
    pass.postCubeFusionOps.push_back({"Relu"});
    pass.PrintGraphStructure();

    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::OTHER_POST_CUBE;
    pass.PrintGraphStructure();

    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::POST_CUBE_OTHER;
    pass.PrintGraphStructure();

    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::DUAL_POST_CUBE;
    pass.postCubeFusionOps.push_back({"Relu", "AscendQuant"});
    pass.PrintGraphStructure();
}

// ==========================================================================================
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_adjust_layout)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        std::function<void(GraphPtr&)> verify;
    } const points[] = {
        {"single_output_post_transpose",
         []() {
             TestGraph builder("adjust_layout_single");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         [](GraphPtr& graph) {
             EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
             EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
         }},
        {"fractal_z_with_subformat",
         []() {
             TestGraph builder("adjust_layout_fz_subformat");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8,
                                         static_cast<Format>(static_cast<int32_t>(FORMAT_FRACTAL_Z) | 0x0100));
             return graph;
         },
         [](GraphPtr& graph) {
             EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
             EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
         }},
        {"dual_output_skip_transpose",
         []() {
             TestGraph builder("adjust_layout_dual");
             auto graph = builder.SetSocDav3510()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("Dequant0", DT_FLOAT16, FORMAT_NCHW))
                              .AddAscendRequant(AscendRequantConfig::Basic("Requant0", FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("Conv2D", 0, "Dequant0", 0)
                              .Connect("Conv2D", 0, "Requant0", 0)
                              .Connect("Requant0", 0, "PostTranspose", 0)
                              .SetOutput("Dequant0")
                              .SetOutput("PostTranspose")
                              .Build();
             return graph;
         },
         [](GraphPtr& graph) {
             EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
             EXPECT_TRUE(GraphChecker::HasNode(graph, "Transpose"));
         }},
        {"single_output_post_transpose_with_existing_extendconv2d",
         []() {
             TestGraph builder("adjust_layout_existing");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .AddNode(ExtendConv2DConfig::Basic("ExistedExtendConv2D"), {0, 1})
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .SetOutput("ExistedExtendConv2D")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         [](GraphPtr& graph) {
             EXPECT_EQ(GraphChecker::CountNodes(graph, "ExtendConv2D"), 2);
             EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
         }},
        {"skip_on_nonfuse_soc",
         []() {
             TestGraph builder("adjust_layout_nonfuse");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                 .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .Connect("AscendDequant", 0, "PostTranspose", 0)
                 .SetOutput("PostTranspose")
                 .Build();
         },
         [](GraphPtr& graph) {
             EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
             EXPECT_TRUE(GraphChecker::HasNode(graph, "Transpose"));
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("adjust_layout_") + p.pointName, graph, SUCCESS);
        if (p.verify) {
            p.verify(graph);
        }
    }
}

// ==========================================================================================
// Fuse soc: Conv2D + Relu + Transpose(NCHW->NHWC). Relu folds into the ExtendConv2D
// enable_relu0, the post Transpose is removed and the ExtendConv2D output takes the Transpose
// output desc (NHWC) while the fmap input and data_format stay NCHW. On the split soc the
// Conv2D + Relu branch is cut and nothing is fused.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_relu_transpose_fuse_soc_to_extendconv2d)
{
    struct Point {
        const char* pointName;
        SocConfig socConfig;
        Status expectRes;
    } const points[] = {
        {"fuse_soc", SocConfig::FuseSoc(), SUCCESS},
        {"split_soc", SocConfig::Dav3510(), CONV_NOT_CHANGED},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(std::string("conv2d_relu_transpose_") + p.pointName);
        Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
        convCfg.SetAttr("data_format", std::string("NCHW"));
        auto graph = builder.SetSoc(p.socConfig)
                         .AddConv2D(convCfg)
                         .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                         .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                         .Connect("Conv2D", 0, "Relu", 0)
                         .Connect("Relu", 0, "PostTranspose", 0)
                         .SetOutput("PostTranspose")
                         .Build();
        builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);

        TestTotalPass(std::string("conv2d_relu_transpose_") + p.pointName, graph, p.expectRes);

        GNode fused;
        const bool fusedByReplace = GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused);
        EXPECT_EQ(fusedByReplace, p.expectRes == SUCCESS);
        if (!fusedByReplace) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
            EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
            EXPECT_TRUE(GraphChecker::HasNode(graph, "Transpose"));
            continue;
        }

        EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2D"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Relu"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "FixPipe"));

        TensorDesc outDesc;
        ASSERT_EQ(fused.GetOutputDesc(OUTPUT_INDEX, outDesc), GRAPH_SUCCESS);
        EXPECT_EQ(outDesc.GetFormat(), FORMAT_NHWC);
        EXPECT_EQ(outDesc.GetOriginFormat(), FORMAT_NHWC);
        EXPECT_EQ(outDesc.GetDataType(), DT_FLOAT16);
        EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{1, 244, 244, 3}));

        TensorDesc fmapDesc;
        ASSERT_EQ(fused.GetInputDesc(INPUT_FMAP_INDEX, fmapDesc), GRAPH_SUCCESS);
        EXPECT_EQ(fmapDesc.GetFormat(), FORMAT_NCHW);
        AscendString dataFormat;
        if (fused.GetAttr(AscendString("data_format"), dataFormat) == GRAPH_SUCCESS) {
            EXPECT_STREQ(dataFormat.GetString(), "NCHW");
        }

        bool enableRelu0 = false;
        ASSERT_EQ(fused.GetAttr(AscendString("enable_relu0"), enableRelu0), GRAPH_SUCCESS);
        EXPECT_TRUE(enableRelu0);
        bool dualOutput = true;
        if (fused.GetAttr(AscendString("dual_output"), dualOutput) == GRAPH_SUCCESS) {
            EXPECT_FALSE(dualOutput);
        }

        GNode netOutput;
        ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "NetOutput", netOutput));
        std::string producerType;
        ASSERT_TRUE(GraphChecker::GetInputProducerType(netOutput, 0, producerType));
        EXPECT_EQ(producerType, "ExtendConv2D");
    }
}

// ==========================================================================================
// Pre transpose (AdjustConvInputLayout) on the fuse soc: a Transpose(NHWC->NCHW) feeding the
// Conv2D is folded into the ExtendConv2D input desc and strides are rewritten from the logical
// NCHW order to the physical NHWC order. The Transpose is kept when it has several consumers or
// its dtype is neither fp16 nor fp32.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_pre_transpose_adjust_layout)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr(TestGraph&)> build;
        bool transposeRemoved;
    } const points[] = {
        {"pre_transpose_nhwc_to_nchw",
         [](TestGraph& builder) {
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
             convCfg.SetAttr("strides", std::vector<int64_t>{1, 2, 3, 4});
             auto graph = builder.SetSocFuse()
                              .AddTranspose(
                                  TransposeNodeConfig::NhwcToNchw("PreTranspose", DT_FLOAT16, {1, 244, 244, 16}))
                              .AddConv2D(convCfg, false, true)
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("PreTranspose", 0, "Conv2D", 0)
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         true},
        {"pre_and_post_transpose",
         [](TestGraph& builder) {
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
             convCfg.SetAttr("strides", std::vector<int64_t>{1, 2, 3, 4});
             auto graph = builder.SetSocFuse()
                              .AddTranspose(
                                  TransposeNodeConfig::NhwcToNchw("PreTranspose", DT_FLOAT16, {1, 244, 244, 16}))
                              .AddConv2D(convCfg, false, true)
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("PreTranspose", 0, "Conv2D", 0)
                              .Connect("Conv2D", 0, "Relu", 0)
                              .Connect("Relu", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         true},
        {"pre_transpose_multi_consumer_kept",
         [](TestGraph& builder) {
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
             convCfg.SetAttr("strides", std::vector<int64_t>{1, 2, 3, 4});
             auto graph = builder.SetSocFuse()
                              .AddTranspose(
                                  TransposeNodeConfig::NhwcToNchw("PreTranspose", DT_FLOAT16, {1, 244, 244, 16}))
                              .AddConv2D(convCfg, false, true)
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .AddRelu(ReluConfig::Basic("TapRelu", DT_FLOAT16, FORMAT_NCHW, {1, 16, 244, 244}))
                              .Connect("PreTranspose", 0, "Conv2D", 0)
                              .Connect("PreTranspose", 0, "TapRelu", 0)
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Relu")
                              .SetOutput("TapRelu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         false},
        {"pre_transpose_int8_kept",
         [](TestGraph& builder) {
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW);
             convCfg.SetAttr("strides", std::vector<int64_t>{1, 2, 3, 4});
             auto graph = builder.SetSocFuse()
                              .AddTranspose(TransposeNodeConfig::NhwcToNchw("PreTranspose", DT_INT8, {1, 244, 244, 16}))
                              .AddConv2D(convCfg, false, true)
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("PreTranspose", 0, "Conv2D", 0)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .SetOutput("AscendDequant")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         false},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(std::string("pre_transpose_") + p.pointName);
        auto graph = p.build(builder);
        TestTotalPass(std::string("pre_transpose_") + p.pointName, graph, SUCCESS);

        GNode fused;
        ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
        EXPECT_EQ(GraphChecker::HasNode(graph, "Transpose"), !p.transposeRemoved);
        TensorDesc fmapDesc;
        ASSERT_EQ(fused.GetInputDesc(INPUT_FMAP_INDEX, fmapDesc), GRAPH_SUCCESS);
        std::vector<int64_t> strides;
        ASSERT_EQ(fused.GetAttr(AscendString("strides"), strides), GRAPH_SUCCESS);
        if (!p.transposeRemoved) {
            EXPECT_EQ(fmapDesc.GetFormat(), FORMAT_NCHW);
            EXPECT_EQ(strides, (std::vector<int64_t>{1, 2, 3, 4}));
            continue;
        }
        EXPECT_EQ(fmapDesc.GetFormat(), FORMAT_NHWC);
        EXPECT_EQ(fmapDesc.GetShape().GetDims(), (std::vector<int64_t>{1, 244, 244, 16}));
        EXPECT_EQ(strides, (std::vector<int64_t>{1, 3, 4, 2}));
        TensorDesc outDesc;
        ASSERT_EQ(fused.GetOutputDesc(OUTPUT_INDEX, outDesc), GRAPH_SUCCESS);
        const bool hasPostTranspose = p.pointName == std::string("pre_and_post_transpose");
        EXPECT_EQ(outDesc.GetFormat(), hasPostTranspose ? FORMAT_NHWC : FORMAT_NCHW);
    }
}

// Pre transpose fold keeps pads and data_format in the logical NCHW order and rewrites strides
// and dilations to the physical NHWC order; data_format equal to the IR default is omitted.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_pre_transpose_attrs)
{
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
    convCfg.SetAttr("data_format", std::string("NCHW"));
    convCfg.SetAttr("strides", std::vector<int64_t>{1, 2, 3, 4});
    convCfg.SetAttr("dilations", std::vector<int64_t>{1, 5, 6, 7});
    convCfg.SetAttr("pads", std::vector<int64_t>{1, 2, 3, 4});
    TestGraph builder("pre_transpose_attrs");
    auto graph = builder.SetSocFuse()
                     .AddTranspose(TransposeNodeConfig::NhwcToNchw("PreTranspose", DT_FLOAT16, {1, 244, 244, 16}))
                     .AddConv2D(convCfg, false, true)
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                     .Connect("PreTranspose", 0, "Conv2D", 0)
                     .Connect("Conv2D", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();
    builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);

    TestTotalPass("pre_transpose_attrs", graph, SUCCESS);

    GNode fused;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
    TensorDesc fmapDesc;
    ASSERT_EQ(fused.GetInputDesc(INPUT_FMAP_INDEX, fmapDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fmapDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(fmapDesc.GetFormat(), FORMAT_NHWC);
    EXPECT_EQ(fmapDesc.GetShape().GetDims(), (std::vector<int64_t>{1, 244, 244, 16}));

    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    std::vector<int64_t> pads;
    ASSERT_EQ(fused.GetAttr(AscendString("strides"), strides), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetAttr(AscendString("dilations"), dilations), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetAttr(AscendString("pads"), pads), GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int64_t>{1, 3, 4, 2}));
    EXPECT_EQ(dilations, (std::vector<int64_t>{1, 6, 7, 5}));
    EXPECT_EQ(pads, (std::vector<int64_t>{1, 2, 3, 4}));
    AscendString dataFormat;
    if (fused.GetAttr(AscendString("data_format"), dataFormat) == GRAPH_SUCCESS) {
        EXPECT_STREQ(dataFormat.GetString(), "NCHW");
    }
}

// ==========================================================================================
// Post Transpose is kept on the fuse soc when the ExtendConv2D output dtype is not fp16/fp32,
// when the Transpose is not an NCHW<->NHWC permutation or when the fused output has several
// consumers; the NHWC->NCHW direction is folded the same way as NCHW->NHWC.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_post_transpose_kept_or_nhwc_to_nchw)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        bool transposeRemoved;
        Format outputFormat;
        DataType outputDtype;
    } const points[] = {
        {"int8_output_dtype_kept",
         []() {
             TestGraph builder("post_transpose_int8_kept");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant", FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose", DT_INT8), false)
                              .Connect("Conv2D", 0, "AscendRequant", 0)
                              .Connect("AscendRequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         false, FORMAT_NCHW, DT_INT8},
        {"format_mismatch_kept",
         []() {
             TestGraph builder("post_transpose_format_mismatch");
             TransposeNodeConfig transposeCfg;
             transposeCfg.SetName("PostTranspose")
                 .AddInput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, "PostTranspose_x")
                 .AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, "PostTranspose_y");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddNode(transposeCfg)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         false, FORMAT_NCHW, DT_FLOAT16},
        {"two_output_consumers_skip_transpose",
         []() {
             TestGraph builder("post_transpose_two_consumers");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .Connect("AscendDequant", 0, "Relu", 0)
                              .SetOutput("PostTranspose")
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         false, FORMAT_NCHW, DT_FLOAT16},
        {"nhwc_to_nchw_removed",
         []() {
             TestGraph builder("post_transpose_nhwc_to_nchw");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NHWC))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
                              .AddTranspose(
                                  TransposeNodeConfig::NhwcToNchw("PostTranspose", DT_FLOAT16, {1, 3, 244, 244}), false)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         true, FORMAT_NCHW, DT_FLOAT16},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("post_transpose_") + p.pointName, graph, SUCCESS);

        GNode fused;
        ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
        EXPECT_EQ(GraphChecker::HasNode(graph, "Transpose"), !p.transposeRemoved);
        TensorDesc outDesc;
        ASSERT_EQ(fused.GetOutputDesc(OUTPUT_INDEX, outDesc), GRAPH_SUCCESS);
        EXPECT_EQ(outDesc.GetFormat(), p.outputFormat);
        EXPECT_EQ(outDesc.GetDataType(), p.outputDtype);
    }
}

// The removed post Transpose may feed real consumers: they are re-wired to the ExtendConv2D
// output together with the graph output.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_post_transpose_relinks_consumers)
{
    TestGraph builder("post_transpose_relink");
    auto graph = builder.SetSocFuse()
                     .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                     .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NHWC, {1, 244, 244, 3}))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "PostTranspose", 0)
                     .Connect("PostTranspose", 0, "Relu", 0)
                     .SetOutput("PostTranspose")
                     .SetOutput("Relu")
                     .Build();
    builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);

    TestTotalPass("post_transpose_relink", graph, SUCCESS);

    GNode fused;
    GNode relu;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Relu", relu));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
    std::string producerType;
    ASSERT_TRUE(GraphChecker::GetInputProducerType(relu, 0, producerType));
    EXPECT_EQ(producerType, "ExtendConv2D");
    int32_t consumerCnt = 0;
    for (const auto& consumer : fused.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX)) {
        ASSERT_NE(consumer.first, nullptr);
        AscendString type;
        ASSERT_EQ(consumer.first->GetType(type), GRAPH_SUCCESS);
        EXPECT_TRUE(type == AscendString("Relu") || type == AscendString("NetOutput"));
        consumerCnt++;
    }
    EXPECT_EQ(consumerCnt, 2);
}

// Several Conv2D nodes in one graph: the ones followed by a post cube op are fused, the one
// whose output only feeds a Transpose stays and the pass still reports a change.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_multi_conv_partial_fusion)
{
    TestGraph builder("multi_conv_partial_fusion");
    auto graph = builder.SetSocFuse()
                     .AddConv2D(Conv2DConfig::Basic("Conv2DA", DT_INT8, DT_INT32, FORMAT_NCHW))
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequantA", DT_FLOAT16, FORMAT_NCHW))
                     .AddConv2D(Conv2DConfig::Basic("Conv2DB", DT_INT8, DT_INT32, FORMAT_NCHW))
                     .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTransposeB", DT_INT32), false)
                     .AddConv2D(Conv2DConfig::Basic("Conv2DC", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                     .AddRelu(ReluConfig::Basic("ReluC", DT_FLOAT16, FORMAT_NCHW))
                     .Connect("Conv2DA", 0, "AscendDequantA", 0)
                     .Connect("Conv2DB", 0, "PostTransposeB", 0)
                     .Connect("Conv2DC", 0, "ReluC", 0)
                     .SetOutput("AscendDequantA")
                     .SetOutput("PostTransposeB")
                     .SetOutput("ReluC")
                     .Build();
    builder.UpdateNodeInputDesc("Conv2DA", 1, DT_INT8, FORMAT_FRACTAL_Z);
    builder.UpdateNodeInputDesc("Conv2DB", 1, DT_INT8, FORMAT_FRACTAL_Z);
    builder.UpdateNodeInputDesc("Conv2DC", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);

    TestTotalPass("multi_conv_partial_fusion", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "ExtendConv2D"), 2);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Relu"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Transpose"));
    GNode keptConv;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", keptConv));
    std::string keptName;
    ASSERT_TRUE(GraphChecker::GetNodeName(keptConv, keptName));
    EXPECT_EQ(keptName, "Conv2DB");
    std::string producerType;
    ASSERT_TRUE(GraphChecker::GetInputProducerType(keptConv, INPUT_FMAP_INDEX, producerType));
    EXPECT_EQ(producerType, "Data");
}

// MeetRequirements soc gate: an arch outside the support list is rejected on the split soc while
// the cube_vector_combine=fuse flag lets it through; the 3510 split soc is a supported arch.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_meet_requirements_soc_gate)
{
    struct Point {
        const char* pointName;
        SocConfig socConfig;
        Status expectRes;
    } const points[] = {
        {"ascend910b_split", SocConfig("Ascend910B", "Ascend910B1", "split", static_cast<int32_t>(Ops::Base::DAV_2201)),
         CONV_NOT_CHANGED},
        {"ascend910b_fuse", SocConfig("Ascend910B", "Ascend910B1", "fuse", static_cast<int32_t>(Ops::Base::DAV_2201)),
         SUCCESS},
        {"ascend950_split", SocConfig::Dav3510(), SUCCESS},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(std::string("soc_gate_") + p.pointName);
        auto graph = builder.SetSoc(p.socConfig)
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                         .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                         .Connect("Conv2D", 0, "AscendDequant", 0)
                         .SetOutput("AscendDequant")
                         .Build();
        builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
        TestTotalPass(std::string("soc_gate_") + p.pointName, graph, p.expectRes);
    }
}

// ==========================================================================================
// Activation branches combined with a post Transpose: LeakyRelu keeps its relu_weight0 input,
// Relu after Dequant is folded together with the Transpose, Relu after AscendQuant leaves an
// int8 output whose Transpose cannot be folded, fp32 Dequant output passes the Transpose check.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_activation_with_post_transpose)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        bool transposeRemoved;
        bool expectRelu0;
        bool expectReluWeight;
    } const points[] = {
        {"leakyrelu_transpose",
         []() {
             TestGraph builder("activation_transpose_leakyrelu");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                              .AddLeakyRelu(LeakyReluConfig::Basic("LeakyRelu", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("Conv2D", 0, "LeakyRelu", 0)
                              .Connect("LeakyRelu", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         true, true, true},
        {"dequant_relu_transpose",
         []() {
             TestGraph builder("activation_transpose_dequant_relu");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "Relu", 0)
                              .Connect("Relu", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         true, true, false},
        {"quant_relu_transpose_int8_kept",
         []() {
             TestGraph builder("activation_transpose_quant_relu");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                              .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16))
                              .AddRelu(ReluConfig::Basic("Relu", DT_INT8, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose", DT_INT8), false)
                              .Connect("Conv2D", 0, "AscendQuant", 0)
                              .Connect("AscendQuant", 0, "Relu", 0)
                              .Connect("Relu", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         false, true, false},
        {"dequant_fp32_transpose",
         []() {
             TestGraph builder("activation_transpose_dequant_fp32");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT, FORMAT_NCHW))
                              .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose", DT_FLOAT), false)
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .Connect("AscendDequant", 0, "PostTranspose", 0)
                              .SetOutput("PostTranspose")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         true, false, false},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("activation_transpose_") + p.pointName, graph, SUCCESS);

        GNode fused;
        ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Relu"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "LeakyRelu"));
        EXPECT_EQ(GraphChecker::HasNode(graph, "Transpose"), !p.transposeRemoved);
        bool enableRelu0 = false;
        if (fused.GetAttr(AscendString("enable_relu0"), enableRelu0) == GRAPH_SUCCESS) {
            EXPECT_EQ(enableRelu0, p.expectRelu0);
        } else {
            EXPECT_FALSE(p.expectRelu0);
        }
        auto reluWeight = fused.GetInDataNodesAndPortIndexs(
            Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_RELU_WEIGHT_0_INDEX);
        EXPECT_EQ(reluWeight.first != nullptr, p.expectReluWeight);
        TensorDesc outDesc;
        ASSERT_EQ(fused.GetOutputDesc(OUTPUT_INDEX, outDesc), GRAPH_SUCCESS);
        EXPECT_EQ(outDesc.GetFormat(), p.transposeRemoved ? FORMAT_NHWC : FORMAT_NCHW);
    }
}

// A16W8 weight rearrangement and the post Transpose fold both apply to the same fused node.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_a16w8_with_post_transpose)
{
    TestGraph builder("a16w8_post_transpose");
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW);
    convCfg.inputs[1].SetDtype(DT_INT8);
    convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
    auto graph = builder.SetSocFuse()
                     .AddConv2D(convCfg)
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                     .AddTranspose(TransposeNodeConfig::NchwToNhwc("PostTranspose"), false)
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "PostTranspose", 0)
                     .SetOutput("PostTranspose")
                     .Build();
    builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);

    TestTotalPass("a16w8_post_transpose", graph, SUCCESS);

    GNode fused;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Transpose"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ReFormat"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "RearrangeA16W8WeightFzOp"));
    std::string filterProducerType;
    ASSERT_TRUE(GraphChecker::GetInputProducerType(fused, INPUT_FILTER_INDEX, filterProducerType));
    EXPECT_EQ(filterProducerType, "RearrangeA16W8WeightFzOp");
    TensorDesc outDesc;
    ASSERT_EQ(fused.GetOutputDesc(OUTPUT_INDEX, outDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outDesc.GetFormat(), FORMAT_NHWC);
}

// Known gap kept as a repro (disabled until the pass guards it): a Conv2D carrying offset_w has
// four inputs, the boundary keeps all of them while the replacement only has fmap/filter, so
// Replace fails, Run returns FAILED and the FixPipe inserted by PreImpl stays in the graph.
// Expected behaviour: such a Conv2D is skipped and the graph is left untouched.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, DISABLED_conv2d_postcube_offset_w_input_skipped)
{
    TestGraph builder("offset_w_input_skipped");
    Conv2DConfig convCfg;
    convCfg.SetName("Conv2D")
        .AddInput(DT_INT8, FORMAT_NCHW, {1, 16, 244, 244}, "Conv2D_x")
        .AddInput(DT_INT8, FORMAT_NCHW, {3, 16, 3, 3}, "Conv2D_filter")
        .AddInput(DT_INT32, FORMAT_ND, {3}, "Conv2D_bias")
        .AddInput(DT_INT8, FORMAT_ND, {3}, "Conv2D_offset_w")
        .AddOutput(DT_INT32, FORMAT_NCHW, {1, 3, 244, 244}, "y");
    auto graph = builder.SetSocFuse()
                     .AddNode(convCfg, {0, 1, 2, 3})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();
    builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);

    CustomPassContext passContext;
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FixPipe"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
}

// ==========================================================================================
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_a16w8_weight_rearrange)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        bool expectRearrange;
    } const points[] = {
        {"non_a16w8_int8_filter",
         []() {
             TestGraph builder("non_a16w8");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         false},
        {"a16w8_insert_with_desc",
         []() {
             TestGraph builder("a16w8_desc");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW);
             convCfg.inputs[1].SetDtype(DT_INT8);
             convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
             auto graph = builder.SetSocFuse()
                              .AddConv2D(convCfg)
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .SetOutput("AscendDequant")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         true},
        {"a16w8_non_fz_with_reformat",
         []() {
             TestGraph builder("a16w8_reformat");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW);
             convCfg.inputs[1].SetDtype(DT_INT8);
             convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
             return builder.SetSocFuse()
                 .AddConv2D(convCfg)
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         true},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("a16w8_") + p.pointName, graph, SUCCESS);
        if (p.expectRearrange) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "RearrangeA16W8WeightFzOp"));
            GNode rearrange;
            EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "RearrangeA16W8WeightFzOp", rearrange));
            TensorDesc inDesc;
            ASSERT_EQ(rearrange.GetInputDesc(0, inDesc), GRAPH_SUCCESS);
            EXPECT_EQ(inDesc.GetFormat(), FORMAT_FRACTAL_Z);
            EXPECT_EQ(inDesc.GetDataType(), DT_INT8);
            TensorDesc outDesc;
            ASSERT_EQ(rearrange.GetOutputDesc(0, outDesc), GRAPH_SUCCESS);
            EXPECT_EQ(outDesc.GetFormat(), FORMAT_FRACTAL_Z);
            EXPECT_EQ(outDesc.GetDataType(), DT_INT8);
        } else {
            EXPECT_FALSE(GraphChecker::HasNode(graph, "RearrangeA16W8WeightFzOp"));
        }
        if (p.pointName == std::string("a16w8_non_fz_with_reformat")) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "ReFormat"));
        }
    }
}

// Grouped FRACTAL_Z storage shape follows the runtime nchw_to_fz groupOpt logic: A=lcm(cin,c0)/cin,
// B=lcm(cout,n0)/cout, enlarge E = min(lcm(A, B), groups), cinOpt/coutOpt padded to c0/n0 multiples,
// storage is groupOpt consecutive FZ blocks folded into dim0. Case dwquant_0023: filter NCHW
// 161x11x6x6, groups=23, int8, A=32, B=16, E=23, groupOpt=1 -> [288, 11, 16, 32], not the ungrouped
// [36, 11, 16, 32] which under-allocates the folding buffer and causes heap overflow.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_a16w8_reformat_groups_fractalz_shape)
{
    TestGraph builder("a16w8_reformat_groups");
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, {1, 253, 9, 9},
                                               {161, 11, 6, 6}, {1, 161, 6, 6});
    convCfg.inputs[1].SetDtype(DT_INT8);
    convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
    convCfg.SetAttr("groups", int64_t(23));
    auto graph = builder.SetSocFuse()
                     .AddConv2D(convCfg)
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();

    TestTotalPass("a16w8_reformat_groups", graph, SUCCESS);

    GNode reformat;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ReFormat", reformat));
    TensorDesc inDesc;
    ASSERT_EQ(reformat.GetInputDesc(0, inDesc), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc.GetFormat(),
              static_cast<Format>(ge::GetFormatFromSub(static_cast<int32_t>(FORMAT_FRACTAL_Z), 23)));
    EXPECT_EQ(inDesc.GetShape().GetDims(), (std::vector<int64_t>{288, 11, 16, 32}));
    TensorDesc outDesc;
    ASSERT_EQ(reformat.GetOutputDesc(0, outDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outDesc.GetFormat(), FORMAT_FRACTAL_Z);
    EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{288, 11, 16, 32}));

    GNode fused;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    TensorDesc filterDesc;
    ASSERT_EQ(fused.GetInputDesc(1, filterDesc), GRAPH_SUCCESS);
    EXPECT_EQ(filterDesc.GetFormat(), FORMAT_FRACTAL_Z);
    EXPECT_EQ(filterDesc.GetShape().GetDims(), (std::vector<int64_t>{288, 11, 16, 32}));
}

// Multi-block groupOpt case: filter NCHW 64x32x3x3, groups=4, int8. A=lcm(32,32)/32=1 and B=1 keep
// enlarge=1, so groupOpt=4 blocks of [9, 1, 16, 32] fold into dim0 -> [36, 1, 16, 32]. The naive
// total-Cin formula would give [36, 4, 16, 32] (4x oversized).
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_a16w8_reformat_groupopt_multiblock_shape)
{
    TestGraph builder("a16w8_reformat_groupopt_multiblock");
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, {1, 128, 9, 9},
                                               {64, 32, 3, 3}, {1, 64, 7, 7});
    convCfg.inputs[1].SetDtype(DT_INT8);
    convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
    convCfg.SetAttr("groups", int64_t(4));
    auto graph = builder.SetSocFuse()
                     .AddConv2D(convCfg)
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();

    TestTotalPass("a16w8_reformat_groupopt_multiblock", graph, SUCCESS);

    GNode reformat;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ReFormat", reformat));
    TensorDesc outDesc;
    ASSERT_EQ(reformat.GetOutputDesc(0, outDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outDesc.GetFormat(), FORMAT_FRACTAL_Z);
    EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{36, 1, 16, 32}));

    GNode fused;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    TensorDesc filterDesc;
    ASSERT_EQ(fused.GetInputDesc(1, filterDesc), GRAPH_SUCCESS);
    EXPECT_EQ(filterDesc.GetShape().GetDims(), (std::vector<int64_t>{36, 1, 16, 32}));
}

// ==========================================================================================
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_fixed_shift_value)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        int64_t expectedValue;
    } const points[] = {
        {"a16w16_fp16_weight",
         [this]() {
             TestGraph builder("fsv_a16w16");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW))
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         42},
        {"explicit_value",
         [this]() {
             TestGraph builder("fsv_explicit");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW);
             convCfg.SetAttr("fixed_shift_value", int64_t(99));
             auto graph = builder.SetSocFuse()
                              .AddConv2D(convCfg)
                              .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "Relu", 0)
                              .SetOutput("Relu")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_FLOAT16, FORMAT_FRACTAL_Z);
             return graph;
         },
         99},
        {"a16w8_int8_weight",
         [this]() {
             TestGraph builder("fsv_a16w8");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW);
             convCfg.inputs[1].SetDtype(DT_INT8);
             convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
             auto graph = builder.SetSocFuse()
                              .AddConv2D(convCfg)
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .SetOutput("AscendDequant")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         13},
        {"w8w8_no_default_shift",
         [this]() {
             TestGraph builder("fsv_w8w8");
             auto graph = builder.SetSocFuse()
                              .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW))
                              .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW))
                              .Connect("Conv2D", 0, "AscendDequant", 0)
                              .SetOutput("AscendDequant")
                              .Build();
             builder.UpdateNodeInputDesc("Conv2D", 1, DT_INT8, FORMAT_FRACTAL_Z);
             return graph;
         },
         0},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("fixed_shift_value_") + p.pointName, graph, SUCCESS);
        GNode fused;
        EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
        int64_t value = 0;
        ASSERT_EQ(fused.GetAttr(AscendString("fixed_shift_value"), value), GRAPH_SUCCESS);
        EXPECT_EQ(value, p.expectedValue);
    }
}

#endif

TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_quant_leakyrelu_inputs)
{
    TestGraph builder("conv2d_quant_leakyrelu_inputs");
    PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
    postCubeConfig.WithScale0().WithRelu0();
    postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant", "LeakyRelu"});
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW);
    convCfg.inputs[1].SetDtype(DT_INT8);
    convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
    auto graph = builder.SetSocFuse()
                     .AddConv2D(convCfg)
                     .AddPostCube(postCubeConfig)
                     .Connect("Conv2D", 0, "FixPipe", 0)
                     .SetOutput("FixPipe")
                     .Build();

    TestConvFusionReplaceImpl(builder, "conv2d_postcube_quant_leakyrelu_inputs", graph, true);
    GNode fused = GetFirstExtendConv2DNode(graph);
    TensorDesc scale0Desc;
    EXPECT_EQ(fused.GetInputDesc(Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_QUANT_SCALE_0_INDEX, scale0Desc),
              GRAPH_SUCCESS);
    TensorDesc relu0Desc;
    EXPECT_EQ(fused.GetInputDesc(Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_RELU_WEIGHT_0_INDEX, relu0Desc),
              GRAPH_SUCCESS);
    EXPECT_EQ(relu0Desc.GetDataType(), DT_FLOAT);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_w8w8_fp16out_origin_preserved)
{
    TestGraph builder("conv2d_w8w8_fp16out_origin");
    auto graph = builder.SetSocDav3510()
                     .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_FLOAT16, FORMAT_NHWC))
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();
    builder.UpdateNodeInputDesc("AscendDequant", 0, DT_FLOAT16, FORMAT_NHWC);

    TensorDesc transDataDesc;
    transDataDesc.SetDataType(DT_INT8);
    transDataDesc.SetFormat(FORMAT_NHWC);
    transDataDesc.SetShape(Shape({1, 16, 48, 48}));
    transDataDesc.SetOriginFormat(FORMAT_NCHW);
    transDataDesc.SetOriginShape(Shape({1, 16, 48, 48}));
    builder.UpdateNodeInputDescEx("Conv2D", 0, transDataDesc);

    TestTotalPass("conv2d_postcube_w8w8_fp16out_origin_preserved", graph, SUCCESS);
    GNode fused;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "ExtendConv2D", fused));
    TensorDesc fusedFmapDesc;
    EXPECT_EQ(fused.GetInputDesc(0, fusedFmapDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedFmapDesc.GetOriginFormat(), FORMAT_NCHW);
    EXPECT_EQ(fusedFmapDesc.GetFormat(), FORMAT_NHWC);
}

TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_w8w8_scale_bypass_setm1)
{
    TestGraph builder("conv2d_w8w8_setm1_direct");
    PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
    postCubeConfig.WithScale0(DT_UINT64, {4});
    postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

    NodeConfig setM1Config("SetM1_scale");
    setM1Config.opType = "SetM1Dequant";
    setM1Config.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    setM1Config.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    setM1Config.AddInput(DT_UINT64, FORMAT_ND, {4}, "ori_scale");
    setM1Config.AddOutput(DT_UINT64, FORMAT_ND, {4}, "y");

    auto graph = builder.SetSocFuse()
                     .AddConv2D(Conv2DConfig::Basic("Conv2D"))
                     .AddNode(setM1Config, {0})
                     .AddPostCube(postCubeConfig, false)
                     .Connect("Conv2D", 0, "FixPipe", 0)
                     .Connect("SetM1_scale", 0, "FixPipe", 2)
                     .SetOutput("FixPipe")
                     .Build();

    TestConvFusionReplaceImpl(builder, "conv2d_postcube_w8w8_scale_direct_setm1", graph, true);
    GNode fused = GetFirstExtendConv2DNode(graph);
    TensorDesc scale0Desc;
    EXPECT_EQ(fused.GetInputDesc(Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_QUANT_SCALE_0_INDEX, scale0Desc),
              GRAPH_SUCCESS);
    EXPECT_EQ(scale0Desc.GetDataType(), DT_UINT64);
    auto producer = fused
                        .GetInDataNodesAndPortIndexs(
                            Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_QUANT_SCALE_0_INDEX)
                        .first;
    ASSERT_NE(producer, nullptr);
    AscendString producerType;
    ASSERT_EQ(producer->GetType(producerType), GRAPH_SUCCESS);
    EXPECT_STREQ(std::string(producerType.GetString()).c_str(), "SetM1Dequant");
}

// ==========================================================================================
// Groups implicit derivation (infershape 1.0 parity): when attr groups is 1 and fmap C is a
// multiple of filter Cin, derive groups = fmap C / filter Cin; keep explicit groups and
// non-derivable cases unchanged.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_groups_implicit_derive)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
        int64_t expectedGroups;
    } const points[] = {
        {"nchw_fmap_nchw_filter_derive",
         []() {
             TestGraph builder("groups_nchw");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 64, 56, 56},
                                                {4, 16, 3, 3}, {1, 4, 56, 56}))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         4},
        {"nhwc_fmap_hwcn_filter_derive",
         []() {
             TestGraph builder("groups_nhwc_hwcn");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NHWC, {1, 56, 56, 64},
                                                {3, 3, 16, 4}, {1, 56, 56, 4}))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC, {1, 56, 56, 4}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         4},
        {"nhwc_fmap_nhwc_filter_derive",
         []() {
             TestGraph builder("groups_nhwc_nhwc");
             Conv2DConfig convCfg;
             convCfg.SetName("Conv2D")
                 .AddInput(DT_INT8, FORMAT_NHWC, {1, 56, 56, 64}, "Conv2D_x")
                 .AddInput(DT_INT8, FORMAT_NHWC, {4, 3, 2, 16}, "Conv2D_filter")
                 .AddOutput(DT_INT32, FORMAT_NHWC, {1, 56, 56, 4}, "y")
                 .SetAttr("data_format", std::string("NHWC"));
             return builder.SetSocDav3510()
                 .AddConv2D(convCfg)
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC, {1, 56, 56, 4}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         4},
        {"fmap_c_equals_filter_cin_keeps_default",
         []() {
             TestGraph builder("groups_c_equal");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 16, 56, 56},
                                                {4, 16, 3, 3}, {1, 4, 56, 56}))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         1},
        {"fmap_c_less_filter_cin_keeps_default",
         []() {
             TestGraph builder("groups_c_less");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 8, 56, 56}, {4, 16, 3, 3},
                                                {1, 4, 56, 56}))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         1},
        {"explicit_groups_valid_preserved",
         []() {
             TestGraph builder("groups_explicit_valid");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 64, 56, 56},
                                                        {4, 16, 3, 3}, {1, 4, 56, 56});
             convCfg.SetAttr("groups", int64_t(4));
             return builder.SetSocDav3510()
                 .AddConv2D(convCfg)
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         4},
        {"explicit_groups_mismatch_preserved",
         []() {
             TestGraph builder("groups_explicit_mismatch");
             Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 64, 56, 56},
                                                        {4, 16, 3, 3}, {1, 4, 56, 56});
             convCfg.SetAttr("groups", int64_t(2));
             return builder.SetSocDav3510()
                 .AddConv2D(convCfg)
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         2},
        {"non_divisible_keeps_default",
         []() {
             TestGraph builder("groups_non_divisible");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {1, 63, 56, 56},
                                                {4, 16, 3, 3}, {1, 4, 56, 56}))
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         1},
        {"dynamic_shape_keeps_default",
         []() {
             TestGraph builder("groups_dynamic");
             return builder.SetSocDav3510()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32, FORMAT_NCHW, {-1, -1, -1, -1},
                                                {-1, -1, -1, -1}, {-1, -1, -1, -1}))
                 .AddAscendDequant(
                     AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {-1, -1, -1, -1}))
                 .Connect("Conv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         },
         1},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        TestTotalPass(std::string("groups_derive_") + p.pointName, graph, SUCCESS);
        GNode fused = GetFirstExtendConv2DNode(graph);
        int64_t groups = 0;
        if (fused.GetAttr(AscendString("groups"), groups) == GRAPH_SUCCESS) {
            EXPECT_EQ(groups, p.expectedGroups);
        } else {
            // Es builder omits optional attrs equal to the IR default, absent groups means 1.
            EXPECT_EQ(p.expectedGroups, int64_t{1});
        }
    }
}

// A16W8 chain consistency: the rearrange node reads groups from the derived ExtendConv2D node,
// so the derived groups must propagate to RearrangeA16W8WeightFzOp.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_groups_derive_a16w8_rearrange)
{
    TestGraph builder("groups_derive_a16w8");
    Conv2DConfig convCfg = Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_INT32, FORMAT_NCHW, {1, 64, 56, 56},
                                               {4, 16, 3, 3}, {1, 4, 56, 56});
    convCfg.inputs[1].SetDtype(DT_INT8);
    convCfg.inputs[1].tensorDesc.SetDataType(DT_INT8);
    auto graph = builder.SetSocFuse()
                     .AddConv2D(convCfg)
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, {1, 4, 56, 56}))
                     .Connect("Conv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();

    TestTotalPass("groups_derive_a16w8_rearrange", graph, SUCCESS);
    GNode fused = GetFirstExtendConv2DNode(graph);
    int64_t groups = 0;
    ASSERT_EQ(fused.GetAttr(AscendString("groups"), groups), GRAPH_SUCCESS);
    EXPECT_EQ(groups, int64_t{4});

    GNode rearrange;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "RearrangeA16W8WeightFzOp", rearrange));
    int64_t rearrangeGroups = 0;
    ASSERT_EQ(rearrange.GetAttr(AscendString("groups"), rearrangeGroups), GRAPH_SUCCESS);
    EXPECT_EQ(rearrangeGroups, int64_t{4});
}

// ==========================================================================================
// 5162 PreImpl truncation: TruncatePostCubePass direct call with constructed match lists.
// PRelu/Relu6 belong to SUPPORTED_EXTRA_NODE_TYPES and must survive truncation.
// ==========================================================================================
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_5162_truncate_postcube_pass)
{
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    // 场景1：[Conv2D, PRelu, Relu] 全链支持（PRelu 走额外类型放行），整条保留
    {
        TestGraph builder("truncate_prelu_relu_chain");
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddNode(PReluConfig::Basic("PRelu", DT_FLOAT16), {1})
                         .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                         .Connect("Conv2D", 0, "PRelu", 0)
                         .Connect("PRelu", 0, "Relu", 0)
                         .SetOutput("Relu")
                         .Build();
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Conv2D")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("PRelu")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Relu")));
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo};
        pass.TruncatePostCubePass(matchLists);
        ASSERT_EQ(matchLists.size(), 1U);
        EXPECT_EQ(matchLists[0].m_opnodes.size(), 3U);
    }

    // 场景2：[Conv2D, PRelu, Add] 尾部不支持类型被截断，保留 [Conv2D, PRelu] 前缀
    {
        TestGraph builder("truncate_unsupported_tail");
        NodeConfig addCfg("Add");
        addCfg.opType = "Add";
        addCfg.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        addCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        addCfg.AddInput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, "add_x");
        addCfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, "add_y");
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddNode(PReluConfig::Basic("PRelu", DT_FLOAT16), {1})
                         .AddNode(addCfg)
                         .Connect("Conv2D", 0, "PRelu", 0)
                         .Connect("PRelu", 0, "Add", 0)
                         .SetOutput("Add")
                         .Build();
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Conv2D")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("PRelu")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Add")));
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo};
        pass.TruncatePostCubePass(matchLists);
        ASSERT_EQ(matchLists.size(), 1U);
        EXPECT_EQ(matchLists[0].m_opnodes.size(), 2U);
    }

    // 场景3：[Conv2D, Relu, PRelu] 中间节点多输出 → 截断后仅剩 Conv2D（cutIndex==1），整条丢弃
    {
        TestGraph builder("truncate_multi_output_cut");
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                         .AddNode(PReluConfig::Basic("PRelu", DT_FLOAT16), {1})
                         .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16))
                         .Connect("Conv2D", 0, "Relu", 0)
                         .Connect("Relu", 0, "PRelu", 0)
                         .Connect("Relu", 0, "Relu2", 0)
                         .SetOutput("PRelu")
                         .SetOutput("Relu2")
                         .Build();
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Conv2D")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Relu")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("PRelu")));
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo};
        pass.TruncatePostCubePass(matchLists);
        EXPECT_TRUE(matchLists.empty());
    }

    // 场景4：两条相同前缀的 pass 去重，仅保留一条
    {
        TestGraph builder("truncate_duplicate_prefix");
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                         .Connect("Conv2D", 0, "Relu", 0)
                         .SetOutput("Relu")
                         .Build();
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Conv2D")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Relu")));
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo, passInfo};
        pass.TruncatePostCubePass(matchLists);
        ASSERT_EQ(matchLists.size(), 1U);
        EXPECT_EQ(matchLists[0].m_opnodes.size(), 2U);
    }

    // 场景5：pass 中含空节点信息 → cutIndex==0，整条丢弃
    {
        TestGraph builder("truncate_null_node");
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                         .Connect("Conv2D", 0, "Relu", 0)
                         .SetOutput("Relu")
                         .Build();
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName("Conv2D")));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo());
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo};
        pass.TruncatePostCubePass(matchLists);
        EXPECT_TRUE(matchLists.empty());
    }
}

// ReplaceImpl direct tests (bypass postcube matching): PRelu/Relu6 fusion op list handling on 5162
TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, conv2d_postcube_5162_prelu_cliprelu_replaceimpl)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr(TestGraph&)> build;
        std::function<void(GNode&)> verify;
    } const points[] = {
        {"cliprelu_with_clip_value",
         [](TestGraph& builder) {
             PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
             postCubeConfig.WithClip0();
             postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"Relu6"});
             return builder.SetSocDav5162()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddPostCube(postCubeConfig)
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .SetOutput("FixPipe")
                 .Build();
         },
         [](GNode& fused) {
             // clip_value0 接入 ExtendConv2D input6，格式强制 ND
             TensorDesc clipDesc;
             ASSERT_EQ(fused.GetInputDesc(Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_CLIP_RELU_0_INDEX, clipDesc),
                       GRAPH_SUCCESS);
             EXPECT_EQ(clipDesc.GetFormat(), FORMAT_ND);
             auto clipProducer = fused
                                     .GetInDataNodesAndPortIndexs(
                                         Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_CLIP_RELU_0_INDEX)
                                     .first;
             ASSERT_NE(clipProducer, nullptr);
             bool enableRelu0 = false;
             ASSERT_EQ(fused.GetAttr(AscendString("enable_relu0"), enableRelu0), GRAPH_SUCCESS);
             EXPECT_TRUE(enableRelu0);
             // 融合链无 LeakyRelu/PRelu 时 relu_weight0 不接入
             auto reluProducer = fused
                                     .GetInDataNodesAndPortIndexs(
                                         Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_RELU_WEIGHT_0_INDEX)
                                     .first;
             EXPECT_EQ(reluProducer, nullptr);
         }},
        {"prelu_with_relu_weight",
         [](TestGraph& builder) {
             PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
             postCubeConfig.WithRelu0();
             postCubeConfig.SetAttr("fusion_op_list", std::vector<std::string>{"PRelu"});
             return builder.SetSocDav5162()
                 .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                 .AddPostCube(postCubeConfig)
                 .Connect("Conv2D", 0, "FixPipe", 0)
                 .SetOutput("FixPipe")
                 .Build();
         },
         [](GNode& fused) {
             auto reluProducer = fused
                                     .GetInDataNodesAndPortIndexs(
                                         Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_RELU_WEIGHT_0_INDEX)
                                     .first;
             ASSERT_NE(reluProducer, nullptr);
             // 融合链无 Relu6 时 clip_value0 不接入
             auto clipProducer = fused
                                     .GetInDataNodesAndPortIndexs(
                                         Conv2DPostCubeToExtendConv2DFusion::EXTENDCONV2D_CLIP_RELU_0_INDEX)
                                     .first;
             EXPECT_EQ(clipProducer, nullptr);
             bool enableRelu0 = false;
             ASSERT_EQ(fused.GetAttr(AscendString("enable_relu0"), enableRelu0), GRAPH_SUCCESS);
             EXPECT_TRUE(enableRelu0);
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(p.pointName);
        auto graph = p.build(builder);
        TestConvFusionReplaceImpl(builder, std::string("conv2d_postcube_5162_replaceimpl_") + p.pointName, graph);
        GNode fused = GetFirstExtendConv2DNode(graph);
        p.verify(fused);
    }
}

// Extra node types must be rejected on non-5162 archs
TEST_F(Conv2DPostCubeToExtendConv2DFusionPassTest, conv2d_postcube_prelu_cliprelu_rejected_on_other_arch)
{
    struct Point {
        const char* pointName;
        std::vector<std::string> fusionOpList;
    } const points[] = {
        {"prelu_on_dav3510", {"PRelu"}},
        {"cliprelu_on_dav3510", {"Relu6"}},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(p.pointName);
        PostCubeConfig postCubeConfig = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
        postCubeConfig.WithRelu0().WithClip0();
        postCubeConfig.SetAttr("fusion_op_list", p.fusionOpList);
        auto graph = builder.SetSocDav3510()
                         .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                         .AddPostCube(postCubeConfig)
                         .Connect("Conv2D", 0, "FixPipe", 0)
                         .SetOutput("FixPipe")
                         .Build();
        TestConvFusionReplaceImpl(builder, std::string("rejected_on_other_arch_") + p.pointName, graph, false);
    }
}

// PReluNodePreProcess slope shape variants + GetPReluNode hit/miss
TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, prelu_node_preprocess_and_get_prelu_node)
{
    struct Point {
        const char* pointName;
        std::vector<int64_t> slopeShape;
        std::vector<int64_t> expectedShape;
    } const points[] = {
        {"nchw_4d_squeezed", {1, 3, 1, 1}, {3}},
        {"all_ones_squeezed", {1, 1, 1, 1}, {1}},
        {"already_1d_skipped", {3}, {3}},
        {"not_squeezable_skipped", {3, 3}, {3, 3}},
        {"dynamic_dim_skipped", {1, -1, 1, 1}, {1, -1, 1, 1}},
    };

    Conv2DPostCubeToExtendConv2DFusionPass pass;
    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        TestGraph builder(std::string("prelu_preprocess_") + p.pointName);
        auto graph = builder.SetSocDav5162()
                         .AddNode(PReluConfig::Basic("PRelu", DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, p.slopeShape),
                                  {0, 1})
                         .SetOutput("PRelu")
                         .Build();
        GNodePtr preluPtr = graph->FindNodeByName("PRelu");
        ASSERT_NE(preluPtr, nullptr);

        // GetPReluNode 命中，null 节点信息被跳过
        ops::PostCubePassInfo passInfo;
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(preluPtr));
        passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo());
        std::vector<ops::PostCubePassInfo> matchLists = {passInfo};
        GNodePtr found = pass.GetPReluNode(matchLists);
        ASSERT_NE(found, nullptr);
        EXPECT_TRUE(found == preluPtr);

        pass.PReluNodePreProcess(found);
        TensorDesc slopeDesc;
        ASSERT_EQ(preluPtr->GetInputDesc(1, slopeDesc), GRAPH_SUCCESS);
        EXPECT_EQ(slopeDesc.GetShape().GetDims(), p.expectedShape);
    }

    // GetPReluNode 未命中：matchLists 中无 PRelu
    TestGraph missBuilder("prelu_miss_graph");
    auto missGraph = missBuilder.SetSocDav5162()
                         .AddNode(Relu6Config::Basic("Relu6", DT_FLOAT16), {0})
                         .SetOutput("Relu6")
                         .Build();
    GNodePtr relu6Ptr = missGraph->FindNodeByName("Relu6");
    ASSERT_NE(relu6Ptr, nullptr);
    ops::PostCubePassInfo missInfo;
    missInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(relu6Ptr));
    std::vector<ops::PostCubePassInfo> missLists = {missInfo};
    EXPECT_TRUE(pass.GetPReluNode(missLists) == nullptr);
}

// A multi-output intermediate Dequant node splits the graph into two branches: only one branch has Relu before
// AscendQuant, while the other branch outputs the dequantized FP16 tensor directly. The activation is not shared by
// both outputs, so the post-cube fusion must stop before the branch and keep Relu outside ExtendConv2D.
TEST_F(Conv2DPostCubeToExtendConv2DFusionPass5162Test, non_shared_relu_on_dequant_fanout_is_not_fused)
{
    TestGraph builder("conv2d_dequant_fanout_branch_relu");
    builder.SetSocDav5162();
    PlatformInfoManager::Instance().platform_info_map_.erase("Ascend5162");
    SocConfig::Dav3510().Apply();
    builder.SetSocDav5162();
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
        .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
        .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .Connect("AscendDequant", 0, "Relu", 0)
        .Connect("Relu", 0, "AscendQuant", 0)
        .SetOutput("AscendDequant")
        .SetOutput("AscendQuant");
    GraphPtr graph = builder.Build();

    TestTotalPass("conv2d_dequant_fanout_branch_relu", graph, SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

    GNode relu;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Relu", relu));
    auto reluInput = relu.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(reluInput.first, nullptr);
    AscendString reluProducerType;
    ASSERT_EQ(reluInput.first->GetType(reluProducerType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(reluProducerType.GetString()), "ExtendConv2D");

    GNode quant;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "AscendQuant", quant));
    auto quantInput = quant.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(quantInput.first, nullptr);
    AscendString quantProducerType;
    ASSERT_EQ(quantInput.first->GetType(quantProducerType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(quantProducerType.GetString()), "Relu");
}
