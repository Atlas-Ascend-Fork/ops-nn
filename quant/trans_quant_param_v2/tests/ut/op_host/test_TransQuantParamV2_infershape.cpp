/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <vector>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "graph/operator_factory.h"
#include "log/log.h"
#include "../../../op_graph/trans_quant_param_v2_proto.h"
#include "platform/platform_info.h"
#include "../../../op_host/trans_quant_param_v2_def.cpp"

TEST(TransQuantParamV2Def, OptionalOffsetAndPackedOutput)
{
    auto def = ops::OpDefFactory::OpDefCreate("TransQuantParamV2");
    auto& inputs = def.GetInputs();
    auto& outputs = def.GetOutputs();
    ASSERT_EQ(inputs.size(), 2U);
    ASSERT_EQ(outputs.size(), 1U);
    EXPECT_EQ(inputs[0].GetParamType(), ops::REQUIRED);
    EXPECT_EQ(inputs[1].GetParamType(), ops::OPTIONAL);
    EXPECT_EQ(inputs[0].GetDataTypes(), std::vector<ge::DataType>{ge::DT_FLOAT});
    EXPECT_EQ(inputs[1].GetDataTypes(), inputs[0].GetDataTypes());
    EXPECT_EQ(outputs[0].GetDataTypes(), std::vector<ge::DataType>{ge::DT_UINT64});
}

class TransQuantParamV2Test : public testing::Test {
protected:
    static void SetUpTestSuite()
    {
        // IsDavidSupported caches the first lookup. Set the platform before any case can query it.
        auto& manager = fe::PlatformInfoManager::Instance();
        savedLegacy_ = manager.opti_compilation_info_;
        savedOptions_ = manager.opti_compilation_infos_;
        auto& platform = manager.platform_info_map_[SOC];
        platform.soc_info.ai_core_cnt = 64;
        platform.str_info.short_soc_version = "Ascend950";
        fe::OptionalInfo options{};
        options.soc_version = SOC;
        manager.SetOptionalCompilationInfo(options);
    }

    static void TearDownTestSuite()
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.opti_compilation_info_ = savedLegacy_;
        manager.opti_compilation_infos_ = savedOptions_;
        manager.platform_info_map_.erase(SOC);
    }

private:
    static constexpr const char* SOC = "TransQuantParamV2Ascend950UT";
    static inline fe::OptionalInfo savedLegacy_{};
    static inline fe::OptionalInfos savedOptions_{};
};

TEST_F(TransQuantParamV2Test, RejectsNullInferShapeContext)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("TransQuantParamV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
}

TEST_F(TransQuantParamV2Test, trans_quant_paramV2_test_case_1)
{
    auto op = ge::OperatorFactory::CreateOperator("trans_quant_param_v2", "TransQuantParamV2");
    ASSERT_EQ(op.GetOutputsSize(), 1U);
    ge::TensorDesc tensor_scale;
    ge::Shape shape({1});
    tensor_scale.SetDataType(ge::DT_FLOAT);
    tensor_scale.SetShape(shape);
    tensor_scale.SetOriginShape(shape);

    ge::TensorDesc tensor_offset;
    ge::Shape shape2({1024});
    tensor_offset.SetDataType(ge::DT_FLOAT);
    tensor_offset.SetShape(shape2);
    tensor_offset.SetOriginShape(shape2);

    op.UpdateInputDesc("scale", tensor_scale);
    op.UpdateInputDesc("offset", tensor_offset);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({1024}));
}

TEST_F(TransQuantParamV2Test, trans_quant_paramV2_test_case_2)
{
    ge::op::TransQuantParamV2 op;
    ge::TensorDesc tensor_scale;
    ge::Shape shape({1, 64});
    tensor_scale.SetDataType(ge::DT_FLOAT);
    tensor_scale.SetShape(shape);
    tensor_scale.SetOriginShape(shape);

    op.UpdateInputDesc("scale", tensor_scale);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({1, 64}));
}

TEST_F(TransQuantParamV2Test, trans_quant_paramV2_test_case_3)
{
    ge::op::TransQuantParamV2 op;
    ge::TensorDesc tensor_scale;
    ge::Shape shape({1});
    tensor_scale.SetDataType(ge::DT_FLOAT);
    tensor_scale.SetShape(shape);
    tensor_scale.SetOriginShape(shape);

    ge::TensorDesc tensor_offset;
    ge::Shape shape2({1, 1024});
    tensor_offset.SetDataType(ge::DT_FLOAT);
    tensor_offset.SetShape(shape2);
    tensor_offset.SetOriginShape(shape2);

    op.UpdateInputDesc("scale", tensor_scale);
    op.UpdateInputDesc("offset", tensor_offset);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({1, 1024}));
}

TEST_F(TransQuantParamV2Test, ascend950_mixed_rank_output_shape)
{
    ge::op::TransQuantParamV2 op;
    ASSERT_EQ(op.UpdateInputDesc("scale", create_desc({8})), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.UpdateInputDesc("offset", create_desc({1, 8})), ge::GRAPH_SUCCESS);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({1, 8}));
    ASSERT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_UINT64);
}

TEST_F(TransQuantParamV2Test, ascend950_test_offset_greater_than_scale_2)
{
    ge::op::TransQuantParamV2 op;
    ge::TensorDesc tensor_scale;
    ge::Shape shape({1});
    tensor_scale.SetDataType(ge::DT_FLOAT);
    tensor_scale.SetShape(shape);
    tensor_scale.SetOriginShape(shape);

    ge::TensorDesc tensor_offset;
    ge::Shape shape2({64});
    tensor_offset.SetDataType(ge::DT_FLOAT);
    tensor_offset.SetShape(shape2);
    tensor_offset.SetOriginShape(shape2);

    op.UpdateInputDesc("scale", tensor_scale);
    op.UpdateInputDesc("offset", tensor_offset);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({64}));
}

TEST_F(TransQuantParamV2Test, ascend950_test_offset_less_than_scale_3)
{
    ge::op::TransQuantParamV2 op;
    ge::TensorDesc tensor_scale;
    ge::Shape shape({64});
    tensor_scale.SetDataType(ge::DT_FLOAT);
    tensor_scale.SetShape(shape);
    tensor_scale.SetOriginShape(shape);

    ge::TensorDesc tensor_offset;
    ge::Shape shape2({1});
    tensor_offset.SetDataType(ge::DT_FLOAT);
    tensor_offset.SetShape(shape2);
    tensor_offset.SetOriginShape(shape2);

    op.UpdateInputDesc("scale", tensor_scale);
    op.UpdateInputDesc("offset", tensor_offset);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({64}));
}
