/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

namespace {

// 打印 ErrorManager 捕获的原始错误记录，并断言按内部码 EZ9999 上报且文案包含 expected。
void ExpectInnerError(const char* expected)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        const std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    EXPECT_NE(text.find(expected), std::string::npos) << text;
}

void PrepareErrorManager()
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
}
} // namespace

// covers rms_norm_grad_quant_infershape.cpp:31（输出 shape 容器缺失，以 dx 为例）
TEST(RmsNormGradQuantInnerError, inferShapeOutputContainerMissingReportsEz9999)
{
    gert::StorageShape dy = {{16, 8192}, {16, 8192}};
    gert::StorageShape x = {{16, 8192}, {16, 8192}};
    gert::StorageShape rstd = {{16, 1}, {16, 1}};
    gert::StorageShape gamma = {{8192}, {8192}};
    gert::StorageShape dx = {{16, 8192}, {16, 8192}};
    gert::StorageShape dgamma = {{8192}, {8192}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&dy, &x, &rstd, &gamma})
                      .OutputShapes({&dx, &dgamma})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    // InferShapeContext 的输出 shape 在内核上下文的输出链上（GetOutput），不在输入链
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->GetOutput(0), nullptr);
    kernel->GetOutput(0)->Set(nullptr, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGradQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    PrepareErrorManager();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    ExpectInnerError("the output shape container of dx");
}
