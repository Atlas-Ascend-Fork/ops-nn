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
#include <iostream>
#include <vector>
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/adam_apply_one_with_decay_assign_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;

class AdamApplyOneWithDecayAssignProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdamApplyOneWithDecayAssignProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdamApplyOneWithDecayAssignProtoTest TearDown" << std::endl; }
};

TEST_F(AdamApplyOneWithDecayAssignProtoTest, adam_apply_one_with_decay_assign_case_0)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;

    gert::Shape inputShape1 = {-1};
    gert::Shape inputShape2 = {-1};

    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(11, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&inputShape1, &inputShape1, &inputShape1, &inputShape1, &inputShape2, &inputShape2,
                                    &inputShape2, &inputShape2, &inputShape2, &inputShape2, &inputShape2})
                      .OutputShapes({&output_shape_0, &output_shape_0, &output_shape_0})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc_0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape_0 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_0), Ops::Base::ToString(expected_output_shape_0));

    auto output_desc_1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expected_output_shape_1 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_1), Ops::Base::ToString(expected_output_shape_1));

    auto output_desc_2 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);
    gert::Shape expected_output_shape_2 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_2), Ops::Base::ToString(expected_output_shape_2));
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_axis_type_with_input_dim_num_equals_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;

    gert::Shape inputShape1 = {-1};
    gert::Shape inputShape2 = {-1};

    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(11, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&inputShape1, &inputShape1, &inputShape1, &inputShape1, &inputShape2, &inputShape2,
                                    &inputShape2, &inputShape2, &inputShape2, &inputShape2, &inputShape2})
                      .OutputShapes({&output_shape_0, &output_shape_0, &output_shape_0})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc_0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape_0 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_0), Ops::Base::ToString(expected_output_shape_0));

    auto output_desc_1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expected_output_shape_1 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_1), Ops::Base::ToString(expected_output_shape_1));

    auto output_desc_2 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);
    gert::Shape expected_output_shape_2 = {-1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_2), Ops::Base::ToString(expected_output_shape_2));
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_axis_type_with_input_dim_num_great_than_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;

    gert::Shape inputShape1 = {-1, -1};
    gert::Shape inputShape2 = {-1, -1};

    gert::Shape output_shape_0 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(11, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&inputShape1, &inputShape1, &inputShape1, &inputShape1, &inputShape2, &inputShape2,
                                    &inputShape2, &inputShape2, &inputShape2, &inputShape2, &inputShape2})
                      .OutputShapes({&output_shape_0, &output_shape_0, &output_shape_0})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc_0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape_0 = {-1, -1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_0), Ops::Base::ToString(expected_output_shape_0));

    auto output_desc_1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expected_output_shape_1 = {-1, -1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_1), Ops::Base::ToString(expected_output_shape_1));

    auto output_desc_2 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);
    gert::Shape expected_output_shape_2 = {-1, -1};
    ASSERT_EQ(Ops::Base::ToString(*output_desc_2), Ops::Base::ToString(expected_output_shape_2));
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_shape_with_broadcast_gradient)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape input0 = {1, 8};
    gert::Shape state = {4, 8};
    gert::Shape scalar = {};
    gert::Shape output0 = {};
    gert::Shape output1 = {};
    gert::Shape output2 = {};

    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(11, 3)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&input0, &state, &state, &state, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar})
        .OutputShapes({&output0, &output1, &output2});
    for (size_t idx = 0; idx < 11; ++idx) {
        faker.NodeInputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t idx = 0; idx < 3; ++idx) {
        faker.NodeOutputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expected = {4, 8};
    for (size_t idx = 0; idx < 3; ++idx) {
        auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(idx);
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expected));
    }
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_shape_rejects_small_inplace_state)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape input0 = {1};
    gert::Shape input1 = {8};
    gert::Shape input2 = {1};
    gert::Shape input3 = {1};
    gert::Shape scalar = {};
    gert::Shape output0 = {};
    gert::Shape output1 = {};
    gert::Shape output2 = {};

    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(11, 3)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes(
            {&input0, &input1, &input2, &input3, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar})
        .OutputShapes({&output0, &output1, &output2});
    for (size_t idx = 0; idx < 11; ++idx) {
        faker.NodeInputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t idx = 0; idx < 3; ++idx) {
        faker.NodeOutputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_shape_rejects_incompatible_inputs)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape input0 = {2, 3};
    gert::Shape input1 = {4, 5};
    gert::Shape input2 = {4, 5};
    gert::Shape input3 = {4, 5};
    gert::Shape scalar = {};
    gert::Shape output0 = {};
    gert::Shape output1 = {};
    gert::Shape output2 = {};

    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(11, 3)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes(
            {&input0, &input1, &input2, &input3, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar, &scalar})
        .OutputShapes({&output0, &output1, &output2});
    for (size_t idx = 0; idx < 11; ++idx) {
        faker.NodeInputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t idx = 0; idx < 3; ++idx) {
        faker.NodeOutputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(AdamApplyOneWithDecayAssignProtoTest, infer_data_type_follows_inplace_inputs)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("AdamApplyOneWithDecayAssign");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    for (ge::DataType dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        std::vector<ge::DataType> inputs(11, dtype);
        std::vector<ge::DataType> outputs(3, ge::DT_UNDEFINED);
        gert::InferDataTypeContextFaker faker;
        faker.NodeIoNum(11, 3);
        for (size_t idx = 0; idx < 11; ++idx) {
            faker.NodeInputTd(idx, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        for (size_t idx = 0; idx < 3; ++idx) {
            faker.NodeOutputTd(idx, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        faker
            .InputDataTypes({&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5], &inputs[6],
                             &inputs[7], &inputs[8], &inputs[9], &inputs[10]})
            .OutputDataTypes({&outputs[0], &outputs[1], &outputs[2]});
        auto holder = faker.Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
        for (size_t idx = 0; idx < 3; ++idx) {
            EXPECT_EQ(context->GetOutputDataType(idx), dtype);
        }
    }
}
