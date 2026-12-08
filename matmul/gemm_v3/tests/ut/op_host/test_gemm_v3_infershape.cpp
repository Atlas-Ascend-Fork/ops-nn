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
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "runtime/infer_shape_range_context.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace ge {
class GemmV3InferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GemmV3 Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GemmV3 Proto Test TearDown" << std::endl; }
};

TEST_F(GemmV3InferShape, GemmV3_Test_TransA_False_And_TransB_False)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{32, 64}, {32, 64}};
    gert::StorageShape b_shape = {{64, 128}, {64, 128}};
    gert::StorageShape c_shape = {{32, 128}, {32, 128}};
    gert::StorageShape output_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*output), "[32, 128]");
}

// 覆盖 gemm_v3_infershape GetNullNames: 可选输入 c 缺失时报告空项名称
TEST_F(GemmV3InferShape, GemmV3_Test_OptionalC_Absent)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{32, 64}, {32, 64}};
    gert::StorageShape b_shape = {{64, 128}, {64, 128}};
    gert::StorageShape output_shape = {{}, {}};

    // 仅声明 2 个输入: 可选输入 c (index 2) 缺失, shape_c 为空指针
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&a_shape, &b_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 覆盖 gemm_v3_infershape GetNullNames 逗号拼接分支: 仅 1 个输入, shape_b/shape_c 同时为空
TEST_F(GemmV3InferShape, GemmV3_Test_OnlyOneInput_MultiNullFail)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{32, 64}, {32, 64}};
    gert::StorageShape output_shape = {{}, {}};

    // 仅声明 1 个输入: shape_b 与 shape_c 均为空指针, 空项名称需逗号拼接
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&a_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(GemmV3InferShape, GemmV3_Test_TransA_False_And_TransB_True)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{256, 1024}, {256, 1024}};
    gert::StorageShape b_shape = {{64, 1024}, {64, 1024}};
    gert::StorageShape c_shape = {{256, 64}, {256, 64}};
    gert::StorageShape output_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*output), "[256, 64]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_TransA_True_And_TransB_False)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{128, 2048}, {128, 2048}};
    gert::StorageShape b_shape = {{128, 256}, {128, 2048}};
    gert::StorageShape c_shape = {{2048, 256}, {2048, 256}};
    gert::StorageShape output_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*output), "[2048, 256]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_TransA_True_And_TransB_True)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{1024, 512}, {1024, 512}};
    gert::StorageShape b_shape = {{64, 1024}, {64, 1024}};
    gert::StorageShape c_shape = {{512, 64}, {512, 64}};
    gert::StorageShape output_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*output), "[512, 64]");
}

TEST_F(GemmV3InferShape, GemmV3_GemmV3_Test_Enable_Hf32_True)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;

    gert::StorageShape a_shape = {{2048, 5120}, {2048, 5120}};
    gert::StorageShape b_shape = {{5120, 64}, {5120, 64}};
    gert::StorageShape c_shape = {{2048, 64}, {2048, 64}};
    gert::StorageShape output_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    EXPECT_EQ(Ops::Base::ToString(*output), "[2048, 64]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_Addmm_BiasBroadcastN)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{32, 64}, {32, 64}};
    gert::StorageShape b_shape = {{64, 128}, {64, 128}};
    gert::StorageShape c_shape = {{128}, {128}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[32, 128]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_Addmm_BiasBroadcastM)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{32, 64}, {32, 64}};
    gert::StorageShape b_shape = {{64, 128}, {64, 128}};
    gert::StorageShape c_shape = {{32, 1}, {32, 1}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[32, 128]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_Baddbmm_PerBatchScalar)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{2, 32, 64}, {2, 32, 64}};
    gert::StorageShape b_shape = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape c_shape = {{2, 1, 1}, {2, 1, 1}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[2, 32, 128]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_BiasBroadcastInvalid)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{2, 32, 64}, {2, 32, 64}};
    gert::StorageShape b_shape = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape c_shape = {{2, 31, 1}, {2, 31, 1}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// A5(Ascend950/350) 典型场景（与 arch35 ST/tiling 用例同形）
TEST_F(GemmV3InferShape, GemmV3_Test_A5Shape_NoTrans)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{1424, 256}, {1424, 256}};
    gert::StorageShape b_shape = {{256, 320}, {256, 320}};
    gert::StorageShape c_shape = {{1424, 320}, {1424, 320}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[1424, 320]");
}

TEST_F(GemmV3InferShape, GemmV3_Test_A5Shape_AbTrans)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{832, 240}, {832, 240}};
    gert::StorageShape b_shape = {{1536, 832}, {1536, 832}};
    gert::StorageShape c_shape = {{240, 1536}, {240, 1536}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[240, 1536]");
}

// arch35 大 shape 典型场景（与 tiling 用例同形）
TEST_F(GemmV3InferShape, GemmV3_Test_Arch35LargeShape_NoTrans)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->infer_shape;
    gert::StorageShape a_shape = {{4096, 8192}, {4096, 8192}};
    gert::StorageShape b_shape = {{8192, 1280}, {8192, 1280}};
    gert::StorageShape c_shape = {{4096, 1280}, {4096, 1280}};
    gert::StorageShape output_shape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&a_shape, &b_shape, &c_shape})
                      .OutputShapes({&output_shape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[4096, 1280]");
}
} // namespace ge
