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
 * \file test_hard_swish_grad_infershape.cpp
 * \brief HardSwishGrad InferShape UT
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "ut_op_common.h"

class HardSwishGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        optiCompilationInfo.soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
        std::cout << "HardSwishGradInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase() { std::cout << "HardSwishGradInfershape TearDown" << std::endl; }
};

TEST_F(HardSwishGradInfershape, infershape_4d_fp32)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSwishGrad");
    ASSERT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape gradShape = {1, 2, 3, 4};
    gert::Shape selfShape = {1, 2, 3, 4};
    gert::Shape outShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradShape, &selfShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(Ops::Base::ToString(*output), "[1, 2, 3, 4]");
}

TEST_F(HardSwishGradInfershape, infershape_scalar_fp16)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSwishGrad");
    ASSERT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape gradShape = {};
    gert::Shape selfShape = {};
    gert::Shape outShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradShape, &selfShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(Ops::Base::ToString(*output), "[]");
}
