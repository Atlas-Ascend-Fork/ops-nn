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
#include <cstdint>
#include <string>
#include <vector>

#include "base/err_mgr.h"
#include "register/op_impl_registry.h"
#include "tiling_case_executor.h"

namespace {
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

static bool RunHuberLossGradTiling(const gert::StorageShape& predictionsShape, const gert::StorageShape& targetsShape,
                                   ge::DataType predictionsDtype = ge::DT_FLOAT,
                                   ge::DataType targetsDtype = ge::DT_FLOAT)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    const std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"delta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
    };
    const gert::TilingContextPara tilingContextPara("HuberLossGrad",
                                                    {
                                                        {predictionsShape, predictionsDtype, ge::FORMAT_ND},
                                                        {targetsShape, targetsDtype, ge::FORMAT_ND},
                                                    },
                                                    {
                                                        {predictionsShape, predictionsDtype, ge::FORMAT_ND},
                                                    },
                                                    attrs, &compileInfo);
    TilingInfo tilingInfo;
    return ExecuteTiling(tilingContextPara, tilingInfo);
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_dimensions)
{
    ScopedErrorContext errorContext;
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 3}, {2, 3}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_ranks)
{
    ScopedErrorContext errorContext;
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 4, 1}, {2, 4, 1}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_unresolved_input_dimensions)
{
    ScopedErrorContext errorContext;
    const gert::StorageShape predictionsShape = {{-1, 4}, {-1, 4}};
    const gert::StorageShape targetsShape = {{-1, 4}, {-1, 4}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, accepts_matching_concrete_shapes)
{
    ScopedErrorContext errorContext;
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 4}, {2, 4}};

    EXPECT_TRUE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_element_count_above_uint32_tiling_limit)
{
    const int64_t largeDim = (1LL << 31);
    const gert::StorageShape inputShape = {{2, largeDim}, {2, largeDim}};

    ScopedErrorContext errorContext;
    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_FLOAT16, ge::DT_FLOAT16));

    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0015");
    EXPECT_EQ(ErrorValue(error, "param_name"), "predictions");
    EXPECT_EQ(ErrorValue(error, "op_name"), "HuberLossGrad");
    EXPECT_EQ(ErrorValue(error, "incorrect_size"), "elements=2*2147483648 (exceeds UINT32_MAX=4294967295)");
    EXPECT_EQ(ErrorValue(error, "reason"), "element count must fit uint32_t tiling fields");
}

TEST(HuberLossGradShapeValidation, rejects_aligned_byte_size_above_uint32_tiling_limit)
{
    const int64_t largeDim = (1LL << 30) + 1;
    const gert::StorageShape inputShape = {{2, largeDim}, {2, largeDim}};

    ScopedErrorContext errorContext;
    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape));

    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0015");
    EXPECT_EQ(ErrorValue(error, "param_name"), "predictions");
    EXPECT_EQ(ErrorValue(error, "op_name"), "HuberLossGrad");
    EXPECT_EQ(ErrorValue(error, "incorrect_size"), "alignedBytes+32=8589934656");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "aligned input bytes plus one 32-byte scheduling block must fit uint32_t tiling fields");
}

TEST(HuberLossGradShapeValidation, rejects_unsupported_input_dtype)
{
    const gert::StorageShape inputShape = {{2, 4}, {2, 4}};

    ScopedErrorContext errorContext;
    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_INT32, ge::DT_INT32));

    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "predictions");
    EXPECT_EQ(ErrorValue(error, "op_name"), "HuberLossGrad");
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(ErrorValue(error, "correct_dtype"), "DT_FLOAT, DT_FLOAT16 or DT_BFLOAT16");
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_dtypes)
{
    const gert::StorageShape inputShape = {{2, 4}, {2, 4}};

    ScopedErrorContext errorContext;
    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_FLOAT, ge::DT_FLOAT16));
}

TEST(HuberLossGradShapeValidation, rejects_null_context_and_negative_delta)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("HuberLossGrad");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);

    struct HuberLossGradCompileInfo {
    } compileInfo;
    const gert::StorageShape inputShape = {{2, 4}, {2, 4}};
    const std::vector<gert::TilingContextPara::OpAttr> negAttrs = {
        {"delta", Ops::NN::AnyValue::CreateFrom<float>(-1.0f)},
    };
    const gert::TilingContextPara para("HuberLossGrad",
                                       {
                                           {inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                       },
                                       {
                                           {inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                       },
                                       negAttrs, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
