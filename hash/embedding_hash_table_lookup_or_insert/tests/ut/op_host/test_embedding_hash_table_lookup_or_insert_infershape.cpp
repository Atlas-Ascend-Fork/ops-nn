/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_embedding_hash_table_lookup_or_insert_infershape.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/embedding_hash_table_lookup_or_insert_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
// ----------------EmbeddingHashTableLookupOrInsert-------------------
class EmbeddingHashTableLookupOrInsertProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingHashTableLookupOrInsert Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingHashTableLookupOrInsert Proto Test TearDown" << std::endl; }
};

//   pass cases
TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, embedding_hash_table_lookup_or_insert_infer_shape_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableLookupOrInsert")->infer_shape;

    gert::StorageShape hash_shape = {{
                                         5,
                                     },
                                     {
                                         5,
                                     }};
    gert::StorageShape keys_shape = {{
                                         1,
                                     },
                                     {
                                         1,
                                     }};
    gert::StorageShape values_shape = {{1, 2}, {1, 2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&hash_shape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(6)},
                          {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>("no_filter")},
                          {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                          {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                      })
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

//   输出首维推导：未知秩/未知维按约定透传
static void ExpectShapeWithKeys(const std::vector<int64_t>& keysDims, int64_t expectedRows)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableLookupOrInsert")->infer_shape;
    gert::StorageShape hash_shape = {{5}, {5}};
    gert::StorageShape keys_shape;
    for (auto d : keysDims) {
        keys_shape.MutableOriginShape().AppendDim(d);
        keys_shape.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape values_shape = {{1, 2}, {1, 2}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&hash_shape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(6)},
                          {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>("no_filter")},
                          {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                          {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                      })
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* outShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    ASSERT_EQ(outShape->GetDimNum(), 2U);
    EXPECT_EQ(outShape->GetDim(0), expectedRows);
    EXPECT_EQ(outShape->GetDim(1), 2);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_static_keys_dims_multiplied)
{
    ExpectShapeWithKeys({2, 3}, 6);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_unknown_dim_propagates_minus_one)
{
    ExpectShapeWithKeys({-1, 3}, -1);
    ExpectShapeWithKeys({-1, -1}, -1);
    // 含 0 维时元素数恒为 0，与基线一致
    ExpectShapeWithKeys({0, -1}, 0);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_unknown_rank_keeps_2d_output)
{
    ExpectShapeWithKeys({-2}, -1);
}

// 输出 dtype：未预填（Host 测试框架读到 DT_MAX）时推导为 float；显式 float 通过；显式其他类型拒绝
static ge::graphStatus InferDtypeWithOutput(bool preset, ge::DataType outputDtype, ge::DataType& dtypeAfter)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("EmbeddingHashTableLookupOrInsert")
                              ->infer_datatype;
    gert::InferDataTypeContextFaker faker;
    faker.SetOpType("EmbeddingHashTableLookupOrInsert").NodeIoNum(2, 1).IrInstanceNum({1, 1});
    faker.NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    if (preset) {
        // 本测试框架的 NodeOutputTd 不会写入输出 dtype，需直接在上下文上预设
        EXPECT_EQ(context->SetOutputDataType(0, outputDtype), ge::GRAPH_SUCCESS);
    }
    ge::graphStatus status = inferDtypeFunc(context);
    dtypeAfter = context->GetOutputDataType(0);
    return status;
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_dtype_unset_output_derives_float)
{
    ge::DataType dtypeAfter = ge::DT_UNDEFINED;
    EXPECT_EQ(InferDtypeWithOutput(false, ge::DT_UNDEFINED, dtypeAfter), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtypeAfter, ge::DT_FLOAT);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_dtype_explicit_undefined_derives_float)
{
    ge::DataType dtypeAfter = ge::DT_UNDEFINED;
    EXPECT_EQ(InferDtypeWithOutput(true, ge::DT_UNDEFINED, dtypeAfter), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtypeAfter, ge::DT_FLOAT);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_dtype_explicit_float_accepted)
{
    ge::DataType dtypeAfter = ge::DT_UNDEFINED;
    EXPECT_EQ(InferDtypeWithOutput(true, ge::DT_FLOAT, dtypeAfter), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtypeAfter, ge::DT_FLOAT);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_dtype_explicit_non_float_rejected)
{
    ge::DataType dtypeAfter = ge::DT_UNDEFINED;
    EXPECT_EQ(InferDtypeWithOutput(true, ge::DT_INT8, dtypeAfter), ge::GRAPH_FAILED);
    EXPECT_EQ(dtypeAfter, ge::DT_INT8);
}

} // namespace
