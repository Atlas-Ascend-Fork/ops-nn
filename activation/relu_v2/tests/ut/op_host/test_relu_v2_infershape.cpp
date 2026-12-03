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
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

class ReluV2ProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReluV2ProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReluV2ProtoTest TearDown" << std::endl; }

    void SetUp() override { SetPlatform("Ascend950"); }

    static void SetPlatform(const std::string& soc)
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 24;
        platformInfo.str_info.short_soc_version = soc;
        optiCompilationInfo.soc_version = soc;
        fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_rt1_1982)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(xShape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_02)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10};
    gert::Shape outputShape = {-1, -1, -1, -1, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV2ProtoTest, infer_axis_type_with_input_dim_num_great_than_1)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, -1, -1, -1};
    gert::Shape outputShape = {-1, -1, -1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, infer_axis_type_with_input_dim_num_great_than_2)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, -1, -1, -1, -1};
    gert::Shape outputShape = {-1, -1, -1, -1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_1982_01)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_dtype_1982)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_fp32_nd)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {32, 64, 128};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_empty)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {0, 0};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_large)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {1024, 1024};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// 未知秩(-2): 对齐 1.0 op_proto 行为, CheckShape 豁免, mask 原样透传
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_unknown_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-2};
    gert::Shape yShape = {};
    gert::Shape maskShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(xShape));
}

// 未知维(-1)落在末维: 1.0 透传成功, 2.0 曾因 (-1)%8!=0 误报, 修复后应成功
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_unknown_dim_last)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, -1};
    gert::Shape yShape = {};
    gert::Shape maskShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(xShape));
}

// 非 950 路径: NHWC 4D fp16, mask=[N, ceil(C/16), H, W, 16]
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_nhwc_fp16)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expectedMask = {2, 1, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(expectedMask));
}

// 非 950 路径: NCHW 4D fp16, mask=[N, ceil(C/16), H, W, 16]
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_nchw_fp16)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 16, 10, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expectedMask = {2, 1, 10, 16, 16};
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(expectedMask));
}

// 非 950 路径: HWCN 4D fp16, mask=[N, ceil(C/16), H, W, 16]
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_hwcn_fp16)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {10, 16, 16, 8};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expectedMask = {8, 1, 10, 16, 16};
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(expectedMask));
}

// 非 950 路径: NHWC 4D int8(bint8), mask=[N, ceil(C/32), H, W, 32]
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_nhwc_int8)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 32};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    gert::Shape expectedMask = {2, 1, 10, 11, 32};
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(expectedMask));
}

// 非 950 路径: 非 4D 输入拒绝
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_dim_not_4d)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 非 950 路径: 不支持的 origin format 拒绝
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_mask_unsupported_format)
{
    SetPlatform("Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 他维未知(-1)但末维已知且合法: 末维仍正常校验(16%8==0), 放行
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_unknown_dim_not_last_valid)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, 10, 11, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto maskOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*maskOut), Ops::Base::ToString(xShape));
}

// 他维未知(-1)但末维已知且非法(9%8!=0): 末维仍正常校验, 拦截
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_unknown_dim_not_last_invalid)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, 10, 11, 9};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
