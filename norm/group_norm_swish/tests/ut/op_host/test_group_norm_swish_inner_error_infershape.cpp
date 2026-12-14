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
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

namespace {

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
constexpr const char* kOpType = "GroupNormSwish";

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::KernelRunContextHolder MakeInferContext(gert::StorageShape* x, gert::StorageShape* gamma,
                                              gert::StorageShape* beta, gert::StorageShape* y, gert::StorageShape* mean,
                                              gert::StorageShape* rstd, bool withAttrs)
{
    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(3, 3)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({x, gamma, beta})
        .OutputShapes({y, mean, rstd})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    if (withAttrs) {
        faker.NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                         {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                         {"eps", Ops::NN::AnyValue::CreateFrom<float>(0.00001)},
                         {"activate_swish", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                         {"swish_scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)}});
    }
    return faker.Build();
}

// InferShape 阶段框架对象（输出 shape 容器 / attrs）不可用属 CANN 内部错误，按内部码 EZ9999 上报。
// slot（输出链索引）：0=y 1=mean 2=rstd。attrs 对象由 faker 总是提供，GetAttrs() 为空的分支无法用夹具构造。
void ExpectInnerErrorForNullSlot(size_t slot, const char* name)
{
    SCOPED_TRACE(name);
    auto x = MakeShape({1, 1152, 64, 64});
    auto gamma = MakeShape({1152});
    auto beta = MakeShape({1152});
    auto y = MakeShape({1, 1152, 64, 64});
    auto mean = MakeShape({1152});
    auto rstd = MakeShape({1152});
    auto holder = MakeInferContext(&x, &gamma, &beta, &y, &mean, &rstd, true);
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    // InferShapeContext 的输出 shape 在内核上下文的输出链上（GetOutput），不在输入链
    ASSERT_NE(kernel->GetOutput(slot), nullptr);
    kernel->GetOutput(slot)->Set(nullptr, nullptr);
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(slot), nullptr);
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
    EXPECT_NE(text.find("unavailable"), std::string::npos) << text;
}
} // namespace

// covers group_norm_swish_infershape.cpp:47-62
TEST(GroupNormSwishInnerError, infer_shape_y_shape_unavailable_reports_ez9999)
{
    ExpectInnerErrorForNullSlot(0U, "y_shape");
}

// covers group_norm_swish_infershape.cpp:55-70
TEST(GroupNormSwishInnerError, infer_shape_mean_shape_unavailable_reports_ez9999)
{
    ExpectInnerErrorForNullSlot(1U, "mean_shape");
}

// covers group_norm_swish_infershape.cpp:63-78
TEST(GroupNormSwishInnerError, infer_shape_rstd_shape_unavailable_reports_ez9999)
{
    ExpectInnerErrorForNullSlot(2U, "rstd_shape");
}
