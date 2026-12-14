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
#include <memory>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"

namespace {
std::string ExpectInnerError(const char* expectedPrefix)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        const std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_FALSE(errors.empty());
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    if (expectedPrefix != nullptr && expectedPrefix[0] != '\0') {
        EXPECT_NE(text.find(expectedPrefix), std::string::npos) << text;
    }
    return text;
}

void ResetErrorManager()
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// nullSlot：构建后置空的 TilingContext 输出槽（3 = tiling data，4 = workspace；SIZE_MAX 表示不置空）。

} // namespace

TEST(BatchNormGradInnerError, inferShapeOutputContainerMissingReportsInnerError)
{
    gert::StorageShape full = MakeShape({2, 3, 4});
    gert::StorageShape channel = MakeShape({4});
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&full, &channel, &full, &full, &full, &full})
                      .OutputShapes({&full, &channel, &channel, &full, &full})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->GetOutput(0), nullptr);
    kernel->GetOutput(0)->Set(nullptr, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("BatchNormGrad");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    ResetErrorManager();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    ExpectInnerError("the output shape container of x_backprop");
}
