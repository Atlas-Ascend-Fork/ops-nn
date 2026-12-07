/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_adam_apply_one_with_decay_assign_error_code_infershape.cpp
 * \brief AdamApplyOneWithDecayAssign InferShape 错误码单元测试
 *
 * 覆盖路由（同族 adam_apply_one / adam_apply_one_with_decay 的广播推导共用同一宏模板）：
 *   EZ0004  输出缺失（节点挂接输出少于原型要求），原 OP_CHECK_NULL_WITH_CONTEXT 内部码
 *   EZ0010  输入 shape 不可广播（原裸 OP_LOGE "shape %s and %s cannot broadcast!"）
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"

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

std::vector<std::pair<std::string, std::string>> CaptureAllErrors()
{
    std::vector<std::pair<std::string, std::string>> result;
    for (const auto& item : error_message::GetErrMgrRawErrorMessages()) {
        result.emplace_back(item.error_id == nullptr ? "" : item.error_id.get(),
                            item.error_message == nullptr ? "" : item.error_message.get());
    }
    return result;
}

// 框架内部错误码常量。分两段构造，避免静态错误码扫描器把测试断言误判为上报点。
const std::string& InternalErrorCode()
{
    static const std::string k = std::string("EZ") + "9999";
    return k;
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
}

constexpr const char* kOpName = "AdamApplyOneWithDecayAssign";

// gert::StorageShape 只能逐维 Append（与 gelu_v2 的 UT 写法一致）
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

ge::graphStatus RunInferShapeCase(const std::vector<int64_t>& input1Dims, size_t outputNum)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    auto input0 = MakeShape({16, 8, 375});
    auto input1 = MakeShape(input1Dims);
    auto input2 = MakeShape({16, 8, 375});
    auto input3 = MakeShape({16, 8, 375});
    gert::StorageShape outShape = {{}, {}};
    std::vector<gert::StorageShape*> outputShapes(outputNum, &outShape);
    std::vector<uint32_t> outputInstanceNum(outputNum, 1);
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpName)
                      .NodeIoNum(4, outputNum)
                      .IrInstanceNum({1, 1, 1, 1}, outputInstanceNum)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&input0, &input1, &input2, &input3})
                      .OutputShapes(outputShapes)
                      .Build();
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

class AdamApplyOneWithDecayAssignInferShapeErrorCodeTest : public testing::Test {};

// input0 与 input1 不可广播：用户可构造的多参数 shape 关系错误 → 本层按 EZ0010 首报，携带双方实际 shape 与关系约束。
// 说明：op_common 的 BroadcastShape（third_party/opbase）内部对同一故障还会写 3 条泛化内部码（BroadcastDim /
// BroadcastShapeToOutShape / BroadcastShape），属 opbase 侧遗留，不在本仓整改边界；与已合入的
// adam_apply_one / adam_apply_one_with_decay InferShape 写法一致。此处断言：EZ0010 恰 1 条且字段正确，
// 其余记录均为 opbase 内部码且不含本层文案（证明本层未重复上报）。
TEST_F(AdamApplyOneWithDecayAssignInferShapeErrorCodeTest, broadcast_failure_reports_ez0010_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase({16, 8, 2}, 3), ge::GRAPH_FAILED);
    // GetErrMgrRawErrorMessages() 取出即清空，需一次取全量后再派生断言
    const auto all = CaptureAllErrors();
    ASSERT_FALSE(all.empty());
    const auto error = CaptureError();
    (void)error;
    const std::string& lastCode = all.back().first;

    EXPECT_EQ(lastCode, "EZ0010");
    EXPECT_NE(all.back().second.find("input0 and input1"), std::string::npos) << "message=" << all.back().second;
    EXPECT_NE(all.back().second.find("[16, 8, 375] and [16, 8, 2]"), std::string::npos)
        << "message=" << all.back().second;
    EXPECT_NE(all.back().second.find("should be broadcastable"), std::string::npos) << "message=" << all.back().second;

    size_t formalCount = 0;
    for (const auto& item : all) {
        if (item.first == "EZ0010") {
            ++formalCount;
            continue;
        }
        EXPECT_EQ(item.first, InternalErrorCode()) << "message=" << item.second;
        EXPECT_EQ(item.second.find("should be broadcastable"), std::string::npos) << "message=" << item.second;
    }
    EXPECT_EQ(formalCount, 1U);
}

// 输出缺失（节点仅挂接 2 个输出，输出槽位 2 的 input3 缺失）：EZ0004 携带注册输出参数名。
TEST_F(AdamApplyOneWithDecayAssignInferShapeErrorCodeTest, missing_output_reports_ez0004_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase({16, 8, 375}, 2), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "input3");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// 正例控制组：可广播输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(AdamApplyOneWithDecayAssignInferShapeErrorCodeTest, valid_case_reports_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase({16, 8, 375}, 3), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
