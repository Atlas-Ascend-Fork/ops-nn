/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace ge;

namespace {
constexpr const char* kOpType = "LayerNormGradV3";
struct Lngv3Tensors {
    gert::StorageShape dy = {{48, 4096}, {48, 4096}};
    gert::StorageShape x = {{48, 4096}, {48, 4096}};
    gert::StorageShape rstd = {{48, 1}, {48, 1}};
    gert::StorageShape pd = {{48, 1}, {48, 1}};
    gert::StorageShape gamma = {{4096}, {4096}};
    gert::StorageShape dx = {{48, 4096}, {48, 4096}};
    gert::StorageShape dgamma = {{4096}, {4096}};
    gert::StorageShape dbeta = {{4096}, {4096}};
};
} // namespace

// 打印 ErrorManager 捕获的原始错误记录（错误码 + 参数），并返回拼接后的文本供断言。
template <class Errors>
std::string DumpErrors(const Errors& errors)
{
    std::string text;
    for (const auto& err : errors) {
        std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        for (const auto& kv : err.args_map) {
            line += " " + kv.first + "=" + kv.second;
        }
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    return text;
}

// covers layer_norm_grad_v3_infershape.cpp:41（InferShapeContext 为空）
TEST(LayerNormGradV3InnerError, infer_shape_null_context_reports_ez9999)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    const auto text = DumpErrors(errors);
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, "EZ9999");
    EXPECT_NE(text.find("InferShapeContext is null"), std::string::npos) << text;
}

// covers layer_norm_grad_v3_infershape.cpp:81-101（输出 shape 容器缺失，以 pd_x 为例）
TEST(LayerNormGradV3InnerError, infer_shape_output_container_missing_reports_ez9999)
{
    Lngv3Tensors t;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&t.dy, &t.x, &t.rstd, &t.pd, &t.gamma})
                      .OutputShapes({&t.dx, &t.dgamma, &t.dbeta})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->GetOutput(0U), nullptr);
    kernel->GetOutput(0U)->Set(nullptr, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    const auto text = DumpErrors(errors);
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, "EZ9999");
    EXPECT_NE(text.find("output shape container"), std::string::npos) << text;
}
