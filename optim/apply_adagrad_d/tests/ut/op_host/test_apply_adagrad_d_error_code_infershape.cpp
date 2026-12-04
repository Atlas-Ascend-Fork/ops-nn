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
 * \file test_apply_adagrad_d_error_code_infershape.cpp
 * \brief ApplyAdagradD InferShape / InferDataType 错误码单元测试
 *
 * 覆盖路由（同族 apply_adam_d / adam_apply_one* / apply_adam_w 的拷贝 helper 共用同一宏模板）：
 *   EZ0004  必选输入 / 输出 shape 缺失（原 OP_CHECK_NULL_WITH_CONTEXT 内部码），外层拷贝 helper 仅 PLOG 透传
 *   EZ0021  InferDataType 输入 dtype 不一致（原裸 OP_LOGE "All input dtypes must be the same."）
 */

#include <array>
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

constexpr const char* kOpName = "ApplyAdagradD";

// 通过收窄 NodeIoNum 模拟图节点实际挂接的输入/输出少于算子原型要求：gert::GetInputShape / GetOutputShape
// 对 index >= InputsNum/OutputsNum 的位置返回空指针，与真实缺参场景一致（InferShapeContextFaker 对中间位
// 置空 InputShapes 会按实例数重排后续槽位，无法稳定构造该场景）。
ge::graphStatus RunInferShapeCase(size_t inputNum, size_t outputNum)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    gert::StorageShape varShape = {{64, 32}, {64, 32}};
    gert::StorageShape lrShape = {{1}, {1}};
    gert::StorageShape outShape = {{}, {}};
    std::vector<gert::StorageShape*> allInputShapes = {&varShape, &varShape, &lrShape, &varShape};
    std::vector<gert::StorageShape*> allOutputShapes = {&outShape, &outShape};
    std::vector<gert::StorageShape*> inputShapes(allInputShapes.begin(), allInputShapes.begin() + inputNum);
    std::vector<gert::StorageShape*> outputShapes(allOutputShapes.begin(), allOutputShapes.begin() + outputNum);
    std::vector<uint32_t> inputInstanceNum(inputNum, 1);
    std::vector<uint32_t> outputInstanceNum(outputNum, 1);
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpName)
                      .NodeIoNum(inputNum, outputNum)
                      .IrInstanceNum(inputInstanceNum, outputInstanceNum)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .NodeAttrs({{"update_slots", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunInferDataTypeCase(size_t mismatchInputIdx)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_datatype;
    std::array<ge::DataType, 4> inputDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    if (mismatchInputIdx < inputDtypes.size()) {
        inputDtypes[mismatchInputIdx] = ge::DT_FLOAT16;
    }
    ge::DataType outputVarDtype = ge::DT_UNDEFINED;
    ge::DataType outputAccumDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType(kOpName)
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtypes[0], &inputDtypes[1], &inputDtypes[2], &inputDtypes[3]})
                      .OutputDataTypes({&outputVarDtype, &outputAccumDtype})
                      .Build();
    return inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>());
}

class ApplyAdagradDInferShapeErrorCodeTest : public testing::Test {};

// 必选输入 accum 缺失（节点仅挂接 var，首路 var 拷贝成功，次路 accum 缺失）：helper 首报 EZ0004；
// InferShape4ApplyAdagradD 外层仅 PLOG 透传（原为内部码 + 内部码双上报）。
// var 缺失（节点 0 输入）场景 InferShapeContextFaker 无法构造（Build 后崩溃），不再单独覆盖；
// 其判空与 accum 位走同一宏模板（OP_CHECK_NULL_WITH_INVALID_INPUT + kInputNames[input_idx]）。
TEST_F(ApplyAdagradDInferShapeErrorCodeTest, missing_accum_shape_reports_ez0004_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase(1, 2), ge::GRAPH_FAILED); // 节点仅挂接 1 个输入，accum 缺失
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "accum");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// 输出 accum 缺失：EZ0004 携带输出参数名。
TEST_F(ApplyAdagradDInferShapeErrorCodeTest, missing_output_shape_reports_ez0004_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase(4, 1), ge::GRAPH_FAILED); // 节点仅挂接 1 个输出，accum 输出缺失
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004");
    EXPECT_EQ(error.keys.size(), 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "accum");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

// InferDataType 输入 dtype 不一致：用户可构造的多参数 dtype 关系错误 → EZ0021（原裸 OP_LOGE 内部码）。
TEST_F(ApplyAdagradDInferShapeErrorCodeTest, dtype_mismatch_reports_ez0021_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferDataTypeCase(2), ge::GRAPH_FAILED); // lr 与 var 不一致
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0021");
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "lr and var");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dtypes"), "DT_FLOAT16 and DT_FLOAT");
    EXPECT_EQ(ErrorValue(error, "reason"), "Their dtypes should be the same");
}

// 正例控制组：合法输入 → GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(ApplyAdagradDInferShapeErrorCodeTest, valid_cases_report_no_error)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeCase(4, 2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunInferDataTypeCase(99), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
}

} // namespace
