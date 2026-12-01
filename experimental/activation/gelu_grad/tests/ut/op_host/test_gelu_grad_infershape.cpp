/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class gelugrad : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "gelugrad SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "gelugrad TearDown" << std::endl; }
};

TEST_F(gelugrad, gelugrad_infershape_910b_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {1, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape input_shape_y = {1, 16};
    gert::Shape output_shape_z = {16, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(gelugrad, gelugrad_infershape_910b_fp16_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {2, 4, 8};
    gert::Shape input_shape_x = {2, 4, 8};
    gert::Shape input_shape_y = {2, 4, 8};
    gert::Shape output_shape_z = {2, 4, 8};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(gelugrad, gelugrad_infershape_910b_bf16_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {2, 4, 8};
    gert::Shape input_shape_x = {2, 4, 8};
    gert::Shape input_shape_y = {2, 4, 8};
    gert::Shape output_shape_z = {2, 4, 8};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(gelugrad, gelugrad_infershape_310b_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend310B";
    optiCompilationInfo.soc_version = "Ascend310B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend310B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {1, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape input_shape_y = {1, 16};
    gert::Shape output_shape_z = {16, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// Current behavior: infershape copies dy shape to z without validation.
// This test records existing behavior with unknown dimensions, not a semantic
// expectation. Update this test when broadcast/rank validation is implemented.
TEST_F(gelugrad, gelugrad_infershape_910b_unknown_dim_current_behavior)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {-1, 16};
    gert::Shape input_shape_x = {-1, 16};
    gert::Shape input_shape_y = {-1, 16};
    gert::Shape output_shape_z = {-1, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(ctx), ge::GRAPH_SUCCESS);
    auto out_shape = ctx->GetOutputShape(0);
    ASSERT_EQ(out_shape->GetDimNum(), 2);
    ASSERT_EQ(out_shape->GetDim(0), -1);
    ASSERT_EQ(out_shape->GetDim(1), 16);
}

// Current behavior: infershape copies dy shape to z without validation.
// This test records existing behavior with dynamic rank (-2), not a semantic
// expectation. Update this test when broadcast/rank validation is implemented.
TEST_F(gelugrad, gelugrad_infershape_910b_dynamic_rank_current_behavior)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {-2};
    gert::Shape input_shape_x = {-2};
    gert::Shape input_shape_y = {-2};
    gert::Shape output_shape_z = {-2};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(ctx), ge::GRAPH_SUCCESS);
    auto out_shape = ctx->GetOutputShape(0);
    ASSERT_EQ(out_shape->GetDimNum(), 1);
    ASSERT_EQ(out_shape->GetDim(0), -2);
}

// Current behavior: infershape copies dy shape to z without rank/broadcast
// validation. This test records existing behavior with mismatched input ranks,
// not a semantic expectation. Update this test when broadcast/rank validation
// is implemented.
TEST_F(gelugrad, gelugrad_infershape_910b_mismatch_rank_current_behavior)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGrad")->infer_shape;

    gert::Shape input_shape_dy = {2, 4};
    gert::Shape input_shape_x = {2, 4, 8};
    gert::Shape input_shape_y = {2, 4};
    gert::Shape output_shape_z = {2, 4};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x, &input_shape_y})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(ctx), ge::GRAPH_SUCCESS);
    auto out_shape = ctx->GetOutputShape(0);
    ASSERT_EQ(out_shape->GetDimNum(), 2);
    ASSERT_EQ(out_shape->GetDim(0), 2);
    ASSERT_EQ(out_shape->GetDim(1), 4);
}
