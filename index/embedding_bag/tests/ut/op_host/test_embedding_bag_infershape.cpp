/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "../../../op_graph/embedding_bag_proto.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace op;

class EmbeddingBagProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingBagProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingBagProtoTest TearDown" << std::endl; }
};

TEST_F(EmbeddingBagProtoTest, infer_shape_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ge::op::EmbeddingBag op;
    op.UpdateInputDesc("weight", create_desc({1024, 4096}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({1024}, ge::DT_INT32));
    op.UpdateInputDesc("offsets", create_desc({1024}, ge::DT_INT32));
    op.SetAttr("mode", 1);
    op.SetAttr("scale_grad_by_freq", false);
    op.SetAttr("sparse", false);
    op.SetAttr("include_last_offset", false);
    op.SetAttr("padding_idx", -1);

    std::vector<int64_t> expectedValueShape = {1024, 4096};
    Runtime2TestParam param{{"mode", "scale_grad_by_freq", "sparse", "include_last_offset", "padding_idx"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDescByName("y");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(EmbeddingBagProtoTest, infer_dtype_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef1 = ge::DT_FLOAT;
        ge::DataType inputRef2 = ge::DT_INT32;
        ge::DataType inputRef3 = ge::DT_INT32;
        ge::DataType outputRef1 = ge::DT_FLOAT;
        ge::DataType outputRef2 = ge::DT_INT32;
        ge::DataType outputRef3 = ge::DT_INT32;
        ge::DataType outputRef4 = ge::DT_INT32;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 4)
                                 .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef1, &inputRef2, &inputRef3})
                                 .OutputDataTypes({&outputRef1, &outputRef2, &outputRef3, &outputRef4})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef1);
    }
}

TEST_F(EmbeddingBagProtoTest, optional_offsets_for_2d_indices)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    for (const auto& mode : {"sum", "mean", "max"}) {
        for (bool includeLastOffset : {false, true}) {
            gert::Shape weight = {10, 4};
            gert::Shape indices = {2, 3};
            gert::Shape sampleWeights = {2, 3};
            auto holder = gert::InferShapeContextFaker()
                              .NodeIoNum(3, 4)
                              .IrInstanceNum({1, 1, 0, 1}, {1, 1, 1, 1})
                              .InputShapes({&weight, &indices, &sampleWeights})
                              .NodeAttrs(
                                  {{"mode", Ops::NN::AnyValue::CreateFrom<std::string>(mode)},
                                   {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                   {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                   {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(includeLastOffset)},
                                   {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                              .Build();
            auto context = holder.GetContext<gert::InferShapeContext>();
            ASSERT_EQ(context->GetOptionalInputShape(2), nullptr);
            ASSERT_EQ(inferShape(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(*context->GetOutputShape(0), gert::Shape({2, 4}));
            EXPECT_EQ(*context->GetOutputShape(1), gert::Shape({6}));
            EXPECT_EQ(*context->GetOutputShape(2), gert::Shape({2}));
            EXPECT_EQ(*context->GetOutputShape(3), std::string(mode) == "max" ? gert::Shape({2, 4}) : gert::Shape({0}));
        }
    }
}

TEST_F(EmbeddingBagProtoTest, auxiliary_dtypes_follow_optional_indices_and_offsets)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferDtype = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_datatype;
    for (auto indicesDtype : {ge::DT_INT32, ge::DT_INT64}) {
        for (bool hasOffsets : {false, true}) {
            auto weightDtype = ge::DT_FLOAT;
            auto offsetsDtype = ge::DT_INT64;
            auto sampleWeightDtype = ge::DT_FLOAT;
            ge::DataType yDtype, offset2bagDtype, bagSizeDtype, maxIndicesDtype;
            std::vector<void*> inputs = {&weightDtype, &indicesDtype};
            if (hasOffsets) {
                inputs.push_back(&offsetsDtype);
            }
            inputs.push_back(&sampleWeightDtype);
            auto holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(inputs.size(), 4)
                              .IrInstanceNum({1, 1, hasOffsets ? 1 : 0, 1}, {1, 1, 1, 1})
                              .InputDataTypes(inputs)
                              .OutputDataTypes({&yDtype, &offset2bagDtype, &bagSizeDtype, &maxIndicesDtype})
                              .Build();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            ASSERT_EQ(inferDtype(context), ge::GRAPH_SUCCESS);
            auto expected = hasOffsets ? ge::DT_INT64 : indicesDtype;
            EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
            EXPECT_EQ(context->GetOutputDataType(1), expected);
            EXPECT_EQ(context->GetOutputDataType(2), expected);
            EXPECT_EQ(context->GetOutputDataType(3), expected);
        }
    }
}
