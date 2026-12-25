/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infer_shape_context_faker.h"
#include "op_impl_registry.h"
#include "base/err_mgr.h"

using namespace ge;

namespace {
constexpr char kOpType[] = "SigmoidFocalLoss";

class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }
    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }
    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(error.values.size(), 4U);
}
} // namespace

TEST(SigmoidFocalLossErrorCode, InferShapeRejectsInvalidReduction)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape predShape = {2, 3};
    gert::Shape targetShape = {2, 3};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 0}, {1})
                      .InputShapes({&predShape, &targetShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"gamma", Ops::NN::AnyValue::CreateFrom<float>(2.0f)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(0.25f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("median")}})
                      .Build();
    ScopedErrorContext errorContext;
    EXPECT_EQ(opImpl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0024");
    EXPECT_EQ(ErrorValue(error, "param_name"), "reduction");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "median");
    EXPECT_EQ(ErrorValue(error, "correct_value"), "none, sum or mean");
}

TEST(SigmoidFocalLossErrorCode, InferShapeReportsNullContextOnce)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    ScopedErrorContext errorContext;
    EXPECT_EQ(opImpl->infer_shape(nullptr), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().error_id, "EZ9999");
    EXPECT_NE(errors.front().error_message.find("infer-shape context"), std::string::npos);
}

TEST(SigmoidFocalLossInferShape, NoneCopiesPredShape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Shape predShape = {2, 3};
    gert::Shape targetShape = {2, 3};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&predShape, &targetShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"gamma", Ops::NN::AnyValue::CreateFrom<float>(2.0f)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(0.25f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2U);
    EXPECT_EQ(output->GetDim(0), 2);
    EXPECT_EQ(output->GetDim(1), 3);
}

TEST(SigmoidFocalLossInferShape, SumReturnsScalarShape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    gert::Shape predShape = {2, 3};
    gert::Shape targetShape = {2, 3};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&predShape, &targetShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"gamma", Ops::NN::AnyValue::CreateFrom<float>(2.0f)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(0.25f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("sum")}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 0U);
}

TEST(SigmoidFocalLossInferShape, NoneWithNullPredRejected)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    gert::Shape targetShape = {2, 3};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&targetShape, &targetShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"gamma", Ops::NN::AnyValue::CreateFrom<float>(2.0f)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(0.25f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    auto* kernelContext = reinterpret_cast<gert::KernelContext*>(context);
    kernelContext->MutableInput(0)->Set(nullptr, nullptr);
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}
