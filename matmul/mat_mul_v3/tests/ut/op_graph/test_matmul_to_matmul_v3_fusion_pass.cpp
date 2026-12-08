/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "op_common/op_host/util/op_const_def.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/matmul_to_matmul_v3_fusion_pass.h"
#include "../../../../common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "../../../../common/tests/ut/npu_arch_mock.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {

constexpr char kPassName[] = "MatMulToMatmulV3FusionPass";
constexpr int64_t kOpImplModeHf32 = 0x40;

void SetPlatformInfo910B1()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910B1";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfoWithNpuArch(int32_t archType, const std::string& socName)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.soc_info.arch_type = archType;
    platformInfo.ai_core_spec.l1_size = 512 * 1024;
    platformInfo.soc_info.l2_size = 192 * 1024 * 1024;
    optionalInfo.soc_version = socName;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
    platformInfo.str_info.short_soc_version = socName;
    PlatformInfoManager::Instance().platform_info_map_[socName] = platformInfo;
    ops::ut::RegisterNpuArchResource(socName, archType);
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfoDav3510() { SetPlatformInfoWithNpuArch(static_cast<int32_t>(Ops::Base::DAV_3510), "dav3510"); }

TensorDesc MakeTensorDesc(const std::vector<int64_t>& dims, DataType dtype, Format format = FORMAT_ND)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginFormat(format);
    desc.SetOriginShape(Shape(dims));
    return desc;
}

int CountNodes(const std::shared_ptr<Graph>& graph, const char* nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType) {
            count++;
        }
    }
    return count;
}

bool FindFirstNodeByOpType(const std::shared_ptr<Graph>& graph, const char* opType, GNode& outNode)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == opType) {
            outNode = node;
            return true;
        }
    }
    return false;
}

std::shared_ptr<Graph> BuildMatMulLikeGraph(const std::string& name, const char* opType,
                                            const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims,
                                            const std::vector<int64_t>& outDims, DataType dtype, bool transX1,
                                            bool transX2, const std::vector<int64_t>& biasDims = {},
                                            int64_t opImplModeEnum = -1, const std::vector<int64_t>& offsetWDims = {},
                                            bool fp32HighPrecision = false, DataType x2Dtype = DT_UNDEFINED)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    const DataType bDtype = (x2Dtype == DT_UNDEFINED) ? dtype : x2Dtype;

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, bDtype);
    auto outDesc = MakeTensorDesc(outDims, dtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", bDtype, FORMAT_ND, bDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    bool hasBias = !biasDims.empty();
    EsTensorHolder dataBias = nullptr;
    if (hasBias) {
        auto biasDesc = MakeTensorDesc(biasDims, dtype);
        dataBias = graphBuilder.CreateInput(2, "dataBias", dtype, FORMAT_ND, biasDims);
        dataBias.GetProducer()->UpdateOutputDesc(0, biasDesc);
    }

    bool hasOffsetW = !offsetWDims.empty();
    EsTensorHolder dataOffsetW = nullptr;
    if (hasOffsetW) {
        int64_t offsetWInputIdx = hasBias ? 3 : 2;
        auto offsetWDesc = MakeTensorDesc(offsetWDims, DT_INT8);
        dataOffsetW = graphBuilder.CreateInput(offsetWInputIdx, "dataOffsetW", DT_INT8, FORMAT_ND, offsetWDims);
        dataOffsetW.GetProducer()->UpdateOutputDesc(0, offsetWDesc);
    }

    bool isBatch = (strcmp(opType, "BatchMatMul") == 0 || strcmp(opType, "BatchMatMulV2") == 0);
    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";

    // MatMul: x1,x2,bias(bias可选)
    // MatMulV2: x1,x2,bias,offset_w(bias/offset_w可选)
    // BatchMatMul: x1,x2
    // BatchMatMulV2: x1,x2,bias,offset_w(bias/offset_w可选)
    bool irHasOffsetW = (strcmp(opType, "MatMulV2") == 0 || strcmp(opType, "BatchMatMulV2") == 0);
    std::vector<CompliantNodeBuilder::IrInputDef> irInputs = {
        {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
    };
    if (irHasOffsetW) {
        irInputs.push_back({"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""});
    }

    std::vector<CompliantNodeBuilder::IrAttrDef> irAttrs = {
        {transAttr1, CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
        {transAttr2, CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
    };
    if (irHasOffsetW) {
        irAttrs.push_back(
            {"offset_x", CompliantNodeBuilder::kEsAttrOptional, "Int", CreateFrom(static_cast<int64_t>(0))});
    }

    auto node = CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(name.c_str())
                    .IrDefInputs(irInputs)
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs(irAttrs)
                    .Build();

    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), node, 1);
    node.UpdateInputDesc(0, x1Desc);
    node.UpdateInputDesc(1, x2Desc);
    if (hasBias) {
        AddEdgeAndUpdatePeerDesc(*graph, *dataBias.GetProducer(), dataBias.GetProducerOutIndex(), node, 2);
        TensorDesc biasDesc = MakeTensorDesc(biasDims, dtype);
        node.UpdateInputDesc(2, biasDesc);
        bool hasBiasAttr = true;
        node.SetAttr("has_bias", hasBiasAttr);
    }
    if (hasOffsetW) {
        AddEdgeAndUpdatePeerDesc(*graph, *dataOffsetW.GetProducer(), dataOffsetW.GetProducerOutIndex(), node, 3);
        TensorDesc offsetWDesc = MakeTensorDesc(offsetWDims, DT_INT8);
        node.UpdateInputDesc(3, offsetWDesc);
    }
    node.UpdateOutputDesc(0, outDesc);
    bool transX1Val = transX1;
    bool transX2Val = transX2;
    node.SetAttr(transAttr1, transX1Val);
    node.SetAttr(transAttr2, transX2Val);
    if (opImplModeEnum >= 0) {
        node.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }
    if (fp32HighPrecision) {
        node.SetAttr("_op_fp32_high_precision", fp32HighPrecision);
    }

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    return graphBuilder.BuildAndReset({output});
}

struct BatchFusionAttrExpect {
    bool adjX1 = false;
    bool adjX2 = false;
    int64_t offsetX = 0;
    bool enableHf32 = false;
};

void CheckFusedBatchMatMulV3Node(const BatchFusionAttrExpect& expect, const std::shared_ptr<Graph>& graph)
{
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));

    bool adjX1 = false;
    bool adjX2 = false;
    int64_t offsetX = 0;
    bool enableHf32 = false;
    v3Node.GetAttr("adj_x1", adjX1);
    v3Node.GetAttr("adj_x2", adjX2);
    v3Node.GetAttr("offset_x", offsetX);
    v3Node.GetAttr("enable_hf32", enableHf32);
    EXPECT_EQ(adjX1, expect.adjX1);
    EXPECT_EQ(adjX2, expect.adjX2);
    EXPECT_EQ(offsetX, expect.offsetX);
    EXPECT_EQ(enableHf32, expect.enableHf32);
}

struct FusionAttrExpect {
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t offsetX = 0;
    int64_t opImplMode = 0;
};

void CheckFusedV3Node(const FusionAttrExpect& expect, const std::shared_ptr<Graph>& graph)
{
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));

    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t offsetX = 0;
    int64_t opImplMode = 0;
    v3Node.GetAttr("transpose_x1", transposeX1);
    v3Node.GetAttr("transpose_x2", transposeX2);
    v3Node.GetAttr("offset_x", offsetX);
    v3Node.GetAttr("opImplMode", opImplMode);
    EXPECT_EQ(transposeX1, expect.transposeX1);
    EXPECT_EQ(transposeX2, expect.transposeX2);
    EXPECT_EQ(offsetX, expect.offsetX);
    EXPECT_EQ(opImplMode, expect.opImplMode);
}

void CheckInputDtype(const std::shared_ptr<Graph>& graph, size_t inputIdx, DataType expectedDtype)
{
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    TensorDesc desc;
    ASSERT_EQ(v3Node.GetInputDesc(inputIdx, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), expectedDtype);
}

void CheckOutputDtype(const std::shared_ptr<Graph>& graph, DataType expectedDtype)
{
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    TensorDesc desc;
    ASSERT_EQ(v3Node.GetOutputDesc(0, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), expectedDtype);
}

} // namespace

class MatMulToMatmulV3FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetPlatformInfoDav3510(); }

    static void TearDownTestCase() {}

    void SetUp() override { SetPlatformInfoDav3510(); }

    void TearDown() override {}
};

TEST_F(MatMulToMatmulV3FusionPassTest, patternTest)
{
    MatMulToMatmulV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(MatMulToMatmulV3FusionPassTest, unsupportedPlatform910B1Fp16Fail)
{
    SetPlatformInfo910B1();

    auto graph = BuildMatMulLikeGraph("unsupportedPlatform910B1Fp16", "MatMul", {10832, 4224}, {4224, 1408},
                                      {10832, 1408}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulFp16FusionSuccess", "MatMul", {10832, 4224}, {4224, 1408}, {10832, 1408},
                                      DT_FLOAT16, false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckInputDtype(graph, 0, DT_FLOAT16);
    CheckInputDtype(graph, 1, DT_FLOAT16);
    CheckOutputDtype(graph, DT_FLOAT16);
    CheckFusedV3Node({false, false, 0, kOpImplModeHf32}, graph);
}

// 覆盖 CheckInputDtype 失败分支: 非法 dtype 触发带实际 dtype 的拒绝日志(GetInputDtypeDesc/NodeName)
TEST_F(MatMulToMatmulV3FusionPassTest, matMulUnsupportedDtypeFail)
{
    auto graph = BuildMatMulLikeGraph("matMulUnsupportedDtypeFail", "MatMul", {10832, 4224}, {4224, 1408},
                                      {10832, 1408}, DT_INT64, false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulFp32FusionSuccess", "MatMul", {122872, 6}, {6, 2}, {122872, 2}, DT_FLOAT,
                                      false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckInputDtype(graph, 0, DT_FLOAT);
    CheckOutputDtype(graph, DT_FLOAT);
    CheckFusedV3Node({false, false, 0, kOpImplModeHf32}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp32VectorHighPrecisionFusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulFp32VectorHighPrecision", "MatMul", {122872, 6}, {6, 2}, {122872, 2},
                                      DT_FLOAT, false, false, {}, -1, {}, true);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    constexpr int64_t kOpImplModeFp32VectorHighPrecision = 0x20;
    CheckFusedV3Node({false, false, 0, kOpImplModeFp32VectorHighPrecision}, graph);
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    int64_t opImplModeEnum = 0;
    ASSERT_EQ(v3Node.GetAttr("_op_impl_mode_enum", opImplModeEnum), GRAPH_SUCCESS);
    EXPECT_EQ(opImplModeEnum, kOpImplModeFp32VectorHighPrecision);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp32ImplModeEnumHighPrecisionKeptFusionSuccess)
{
    // "_op_impl_mode_enum" exists and equals 0x20 -> keep fp32 vector high precision mode (0x20)
    auto graph = BuildMatMulLikeGraph("matMulFp32ImplModeEnumHighPrecision", "MatMul", {122872, 6}, {6, 2}, {122872, 2},
                                      DT_FLOAT, false, false, {}, 0x20);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    constexpr int64_t kOpImplModeFp32VectorHighPrecision = 0x20;
    CheckFusedV3Node({false, false, 0, kOpImplModeFp32VectorHighPrecision}, graph);
    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    int64_t opImplModeEnum = 0;
    ASSERT_EQ(v3Node.GetAttr("_op_impl_mode_enum", opImplModeEnum), GRAPH_SUCCESS);
    EXPECT_EQ(opImplModeEnum, kOpImplModeFp32VectorHighPrecision);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp32LegacyImplModeRemappedToHighPerformanceFusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulFp32LegacyImplMode", "MatMul", {122872, 6}, {6, 2}, {122872, 2}, DT_FLOAT,
                                      false, false, {}, 0x4);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    constexpr int64_t kOpImplModeFp32CubeHighPerformance = 0x2;
    CheckFusedV3Node({false, false, 0, kOpImplModeFp32CubeHighPerformance}, graph);
}

// NpuArch 平台资源查询失败时按预A5处理（返回 false）
TEST_F(MatMulToMatmulV3FusionPassTest, isNpuArch3510SeriesArchQueryFail)
{
    auto& manager = PlatformInfoManager::Instance();
    manager.platform_infos_map_.erase("dav3510");
    EXPECT_FALSE(IsNpuArch3510Series());
    ops::ut::RegisterNpuArchResource("dav3510", static_cast<int32_t>(Ops::Base::DAV_3510));
    EXPECT_TRUE(IsNpuArch3510Series());
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulBf16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulBf16FusionSuccess", "MatMul", {62080, 1536}, {1536, 384}, {62080, 384},
                                      DT_BF16, false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckInputDtype(graph, 0, DT_BF16);
    CheckOutputDtype(graph, DT_BF16);
    CheckFusedV3Node({false, false, 0, kOpImplModeHf32}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulTransposeFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulTransposeFp16FusionSuccess", "MatMul", {27392, 1024}, {2048, 27392},
                                      {1024, 2048}, DT_FLOAT16, true, true, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckFusedV3Node({true, true, 0, kOpImplModeHf32}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulInt8FusionSuccess", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT8, false,
                                      false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckInputDtype(graph, 0, DT_INT8);
    CheckOutputDtype(graph, DT_INT8);
    // A5 remap: no "_op_fp32_high_precision" attr -> fp32 cube high performance mode (0x2)
    CheckFusedV3Node({false, false, 0, 0x2}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulV2Fp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulV2Fp16FusionSuccess", "MatMulV2", {10832, 4224}, {4224, 1408},
                                      {10832, 1408}, DT_FLOAT16, false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    CheckInputDtype(graph, 0, DT_FLOAT16);
    CheckOutputDtype(graph, DT_FLOAT16);
    CheckFusedV3Node({false, false, 0, kOpImplModeHf32}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulV2NonStandardIrFusionSuccess)
{
    auto graphBuilder = EsGraphBuilder("matMulV2NonStandardIr");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({16, 32}, DT_FLOAT16);
    auto x2Desc = MakeTensorDesc({32, 16}, DT_FLOAT16);
    auto outDesc = MakeTensorDesc({16, 16}, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_FLOAT16, FORMAT_ND, {16, 32});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {32, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto matMulV2Node = CompliantNodeBuilder(graph)
                            .OpType("MatMulV2")
                            .Name("matmulv2_non_standard_ir")
                            .IrDefInputs({
                                {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                            })
                            .IrDefOutputs({
                                {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                            })
                            .IrDefAttrs({
                                {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                                {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                            })
                            .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulV2Node, 1);
    matMulV2Node.UpdateInputDesc(0, x1Desc);
    matMulV2Node.UpdateInputDesc(1, x2Desc);
    matMulV2Node.UpdateOutputDesc(0, outDesc);
    bool transX1 = false;
    bool transX2 = false;
    matMulV2Node.SetAttr("transpose_x1", transX1);
    matMulV2Node.SetAttr("transpose_x2", transX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulV2Node, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graphPtr, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graphPtr, "MatMulV3"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Cast"), 0);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graphPtr, "MatMulV3", v3Node));
    EXPECT_EQ(v3Node.GetInputsSize(), 2U);
    TensorDesc inDesc0;
    ASSERT_EQ(v3Node.GetInputDesc(0, inDesc0), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc0.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(inDesc0.GetShape().GetDims(), (std::vector<int64_t>{16, 32}));
    TensorDesc inDesc1;
    ASSERT_EQ(v3Node.GetInputDesc(1, inDesc1), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc1.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(inDesc1.GetShape().GetDims(), (std::vector<int64_t>{32, 16}));
    TensorDesc v3OutDesc;
    ASSERT_EQ(v3Node.GetOutputDesc(0, v3OutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(v3OutDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(v3OutDesc.GetShape().GetDims(), (std::vector<int64_t>{16, 16}));
    // A5 remap: no "_op_fp32_high_precision" attr -> fp32 cube high performance mode (0x2)
    CheckFusedV3Node({false, false, 0, 0x2}, graphPtr);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt8CastFp16FusionSuccess)
{
    auto graphBuilder = EsGraphBuilder("matMulInt8CastFp16");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({16, 16}, DT_INT8);
    auto x2Desc = MakeTensorDesc({16, 16}, DT_FLOAT16);
    auto outDesc = MakeTensorDesc({16, 16}, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_INT8, FORMAT_ND, {16, 16});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {16, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto matMulNode = CompliantNodeBuilder(graph)
                          .OpType("MatMul")
                          .Name("matmul_int8_cast")
                          .IrDefInputs({
                              {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          })
                          .IrDefOutputs({
                              {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                          })
                          .IrDefAttrs({
                              {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                              {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                          })
                          .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulNode, 1);
    matMulNode.UpdateInputDesc(0, x1Desc);
    matMulNode.UpdateInputDesc(1, x2Desc);
    matMulNode.UpdateOutputDesc(0, outDesc);
    bool adjX1 = false;
    bool adjX2 = false;
    matMulNode.SetAttr("transpose_x1", adjX1);
    matMulNode.SetAttr("transpose_x2", adjX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulNode, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graphPtr, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graphPtr, "MatMulV3"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Cast"), 1);

    GNode castNode;
    ASSERT_TRUE(FindFirstNodeByOpType(graphPtr, "Cast", castNode));
    TensorDesc castInDesc;
    ASSERT_EQ(castNode.GetInputDesc(0, castInDesc), GRAPH_SUCCESS);
    EXPECT_EQ(castInDesc.GetDataType(), DT_INT8);
    TensorDesc castOutDesc;
    ASSERT_EQ(castNode.GetOutputDesc(0, castOutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(castOutDesc.GetDataType(), DT_FLOAT16);

    CheckInputDtype(graphPtr, 0, DT_FLOAT16);
    CheckInputDtype(graphPtr, 1, DT_FLOAT16);
    CheckOutputDtype(graphPtr, DT_FLOAT16);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp16CastInt8FusionSuccess)
{
    auto graphBuilder = EsGraphBuilder("matMulFp16CastInt8");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({16, 16}, DT_FLOAT16);
    auto x2Desc = MakeTensorDesc({16, 16}, DT_INT8);
    auto outDesc = MakeTensorDesc({16, 16}, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_FLOAT16, FORMAT_ND, {16, 16});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_INT8, FORMAT_ND, {16, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto matMulNode = CompliantNodeBuilder(graph)
                          .OpType("MatMul")
                          .Name("matmul_fp16_cast_int8")
                          .IrDefInputs({
                              {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          })
                          .IrDefOutputs({
                              {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                          })
                          .IrDefAttrs({
                              {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                              {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                          })
                          .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulNode, 1);
    matMulNode.UpdateInputDesc(0, x1Desc);
    matMulNode.UpdateInputDesc(1, x2Desc);
    matMulNode.UpdateOutputDesc(0, outDesc);
    bool adjX1 = false;
    bool adjX2 = false;
    matMulNode.SetAttr("transpose_x1", adjX1);
    matMulNode.SetAttr("transpose_x2", adjX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulNode, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graphPtr, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graphPtr, "MatMulV3"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Cast"), 1);
    CheckInputDtype(graphPtr, 0, DT_FLOAT16);
    CheckInputDtype(graphPtr, 1, DT_FLOAT16);
    CheckOutputDtype(graphPtr, DT_FLOAT16);
}

// ===================== BatchMatMul -> BatchMatMulV3 =====================

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulFp16", "BatchMatMul", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulTransX1Fp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulTransX1Fp16", "BatchMatMul", {2, 3, 64, 32}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, true, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({true, false, 0, false}, graph);
}

// ===================== BatchMatMulV2 -> BatchMatMulV3, different dtype =====================

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Fp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Fp16", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Bf16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Bf16", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_BF16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Fp32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Fp32", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT, false, false, {}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({false, false, 0, true}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Int8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Int8", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_INT8, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Int32CastFp32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Int32", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_INT32, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "Cast"), 3);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    TensorDesc inDesc1;
    ASSERT_EQ(v3Node.GetInputDesc(0, inDesc1), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc1.GetDataType(), DT_FLOAT);
    TensorDesc v3OutDesc;
    ASSERT_EQ(v3Node.GetOutputDesc(0, v3OutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(v3OutDesc.GetDataType(), DT_FLOAT);

    bool foundOutputCast = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type != "Cast") {
            continue;
        }
        TensorDesc inDesc;
        TensorDesc outDesc;
        if (node.GetInputDesc(0, inDesc) != GRAPH_SUCCESS || node.GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
            continue;
        }
        if (inDesc.GetDataType() == DT_FLOAT && outDesc.GetDataType() == DT_INT32) {
            foundOutputCast = true;
            EXPECT_EQ(inDesc.GetShape().GetDims(), (std::vector<int64_t>{2, 3, 32, 128}));
            EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{2, 3, 32, 128}));
            EXPECT_EQ(outDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{2, 3, 32, 128}));
        }
    }
    EXPECT_TRUE(foundOutputCast);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2Int8CastFp16FusionSuccess)
{
    auto graphBuilder = EsGraphBuilder("batchMatMulV2Int8CastFp16");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({2, 3, 32, 64}, DT_INT8);
    auto x2Desc = MakeTensorDesc({2, 3, 64, 128}, DT_FLOAT16);
    auto outDesc = MakeTensorDesc({2, 3, 32, 128}, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_INT8, FORMAT_ND, {2, 3, 32, 64});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {2, 3, 64, 128});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto bmmV2Node = CompliantNodeBuilder(graph)
                         .OpType("BatchMatMulV2")
                         .Name("batchmatmulv2_int8_cast")
                         .IrDefInputs({
                             {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         })
                         .IrDefOutputs({
                             {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                         })
                         .IrDefAttrs({
                             {"adj_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                             {"adj_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                             {"offset_x", CompliantNodeBuilder::kEsAttrRequired, "Int", CreateFrom(int64_t(0))},
                         })
                         .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), bmmV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), bmmV2Node, 1);
    bmmV2Node.UpdateInputDesc(0, x1Desc);
    bmmV2Node.UpdateInputDesc(1, x2Desc);
    bmmV2Node.UpdateOutputDesc(0, outDesc);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmV2Node, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graphPtr, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graphPtr, "BatchMatMulV3"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Cast"), 1);

    GNode bmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graphPtr, "BatchMatMulV3", bmmV3Node));
    TensorDesc checkX1Desc;
    ASSERT_EQ(bmmV3Node.GetInputDesc(0, checkX1Desc), GRAPH_SUCCESS);
    EXPECT_EQ(checkX1Desc.GetDataType(), DT_FLOAT16);
    TensorDesc checkX2Desc;
    ASSERT_EQ(bmmV3Node.GetInputDesc(1, checkX2Desc), GRAPH_SUCCESS);
    EXPECT_EQ(checkX2Desc.GetDataType(), DT_FLOAT16);
    TensorDesc checkOutDesc;
    ASSERT_EQ(bmmV3Node.GetOutputDesc(0, checkOutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(checkOutDesc.GetDataType(), DT_FLOAT16);
}

// ===================== BatchMatMul with bias (post-biasadd state) -> BatchMatMulV3 =====================

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulWithBiasFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulWithBiasFp16", "BatchMatMul", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, false, false, {128});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);
    TensorDesc biasDesc;
    ASSERT_EQ(v3Node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT16);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulWithBiasTransX1Fp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulWithBiasTransX1Fp16", "BatchMatMul", {2, 3, 64, 32}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, true, false, {128});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);

    CheckFusedBatchMatMulV3Node({true, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulWithBiasBf16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulWithBiasBf16", "BatchMatMul", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_BF16, false, false, {128});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);
    TensorDesc biasDesc;
    ASSERT_EQ(v3Node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_BF16);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulWithBiasUserShapeFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulWithBiasUserShapeFp16", "BatchMatMul", {3000, 1, 60}, {3000, 60, 64},
                                      {3000, 1, 64}, DT_FLOAT16, false, false, {64});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

// ===================== BatchMatMulV2 with bias (post-biasadd state) -> BatchMatMulV3 =====================

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2WithBiasFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2WithBiasFp16", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT16, false, false, {128});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);
    TensorDesc biasDesc;
    ASSERT_EQ(v3Node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT16);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2WithBiasBf16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2WithBiasBf16", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_BF16, false, false, {128});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);
    TensorDesc biasDesc;
    ASSERT_EQ(v3Node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_BF16);

    CheckFusedBatchMatMulV3Node({false, false, 0, false}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, batchMatMulV2WithBiasFp32EnableHf32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2WithBiasFp32Hf32", "BatchMatMulV2", {2, 3, 32, 64}, {2, 3, 64, 128},
                                      {2, 3, 32, 128}, DT_FLOAT, false, false, {128}, kOpImplModeHf32);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "BatchMatMulV3", v3Node));
    ASSERT_EQ(v3Node.GetInputsSize(), 3U);

    CheckFusedBatchMatMulV3Node({false, false, 0, true}, graph);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulV2WithOffsetWFp16FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulV2WithOffsetWFp16", "MatMulV2", {16, 32}, {32, 16}, {16, 16}, DT_FLOAT16,
                                      false, false, {}, -1, {16});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    EXPECT_EQ(v3Node.GetInputsSize(), 3U);
    TensorDesc offsetWDesc;
    ASSERT_EQ(v3Node.GetInputDesc(3, offsetWDesc), GRAPH_SUCCESS);
    EXPECT_EQ(offsetWDesc.GetDataType(), DT_INT8);
}

// int32输入: 对齐canndev vector实现语义(fp32近似), 输入双cast到fp32经MatMulV3计算, 输出cast回int32
TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt32CastFp32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulInt32CastFp32", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT32, false,
                                      false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "Cast"), 3);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    TensorDesc inDesc1;
    ASSERT_EQ(v3Node.GetInputDesc(0, inDesc1), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc1.GetDataType(), DT_FLOAT);
    TensorDesc inDesc2;
    ASSERT_EQ(v3Node.GetInputDesc(1, inDesc2), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc2.GetDataType(), DT_FLOAT);
    TensorDesc v3OutDesc;
    ASSERT_EQ(v3Node.GetOutputDesc(0, v3OutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(v3OutDesc.GetDataType(), DT_FLOAT);
    // int32经cast到fp32计算, V3为fp32输入: 按upstream fp32实现模式重映射规则置0x2(fp32 cube高性能)
    constexpr int64_t kOpImplModeFp32CubeHighPerformance = 0x2;
    CheckFusedV3Node({false, false, 0, kOpImplModeFp32CubeHighPerformance}, graph);

    // 输出Cast: fp32 -> int32, 且形状保持原输出形状
    bool foundOutputCast = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type != "Cast") {
            continue;
        }
        TensorDesc inDesc;
        TensorDesc outDesc;
        if (node.GetInputDesc(0, inDesc) != GRAPH_SUCCESS || node.GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
            continue;
        }
        if (inDesc.GetDataType() == DT_FLOAT && outDesc.GetDataType() == DT_INT32) {
            foundOutputCast = true;
            EXPECT_EQ(inDesc.GetShape().GetDims(), (std::vector<int64_t>{16, 16}));
            EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{16, 16}));
            EXPECT_EQ(outDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{16, 16}));
        }
    }
    EXPECT_TRUE(foundOutputCast);
}

// int32输入带bias: x1/x2/bias三个int32输入均cast到fp32, 输出cast回int32
TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt32WithBiasCastFp32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulInt32WithBias", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT32, false,
                                      false, {16});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "Cast"), 4);

    GNode v3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "MatMulV3", v3Node));
    TensorDesc biasDesc;
    ASSERT_EQ(v3Node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT);
    EXPECT_EQ(biasDesc.GetShape().GetDims(), (std::vector<int64_t>{16}));

    bool foundOutputCast = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type != "Cast") {
            continue;
        }
        TensorDesc inDesc;
        TensorDesc outDesc;
        if (node.GetInputDesc(0, inDesc) != GRAPH_SUCCESS || node.GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
            continue;
        }
        if (inDesc.GetDataType() == DT_FLOAT && outDesc.GetDataType() == DT_INT32) {
            foundOutputCast = true;
            EXPECT_EQ(outDesc.GetShape().GetDims(), (std::vector<int64_t>{16, 16}));
            EXPECT_EQ(outDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{16, 16}));
        }
    }
    EXPECT_TRUE(foundOutputCast);
}

// int32平台隔离: 非目标域平台(910B无l12bt-bf16)int32不融合, 维持原图GE路径
TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt32NotEnabledOnNonTargetPlatform)
{
    SetPlatformInfo910B1();
    auto graph = BuildMatMulLikeGraph("matMulInt32On910B", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT32, false,
                                      false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 1);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 0);
    EXPECT_EQ(CountNodes(graph, "Cast"), 0);
}

// int32混合dtype(单侧int32)必须拒绝融合, 回退GE原路径, 避免生成非法dtype组合的MatMulV3
TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt32MixedFp32NotChanged)
{
    auto graph = BuildMatMulLikeGraph("matMulInt32MixedFp32", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT32, false,
                                      false, {}, -1, {}, false, DT_FLOAT);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 1);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 0);
    EXPECT_EQ(CountNodes(graph, "Cast"), 0);
}
