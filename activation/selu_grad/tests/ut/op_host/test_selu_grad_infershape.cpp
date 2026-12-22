/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include <cstdarg>
#include <cstdio>
namespace errmsg_capture {
struct ReportedError {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::string message;
};

inline bool& Enabled()
{
    static bool enabled = false;
    return enabled;
}

inline std::vector<ReportedError>& Store()
{
    static std::vector<ReportedError> store;
    return store;
}
} // namespace errmsg_capture

// Test-side definitions that take precedence over the weak liberror_manager symbols. While a capture is enabled,
// every report is recorded with its error code, keys, values and message, so assertions do not depend on the
// toolkit error registry. Otherwise the report is passed to the real implementation unchanged.
namespace error_message {
__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    if (!errmsg_capture::Enabled()) {
        std::map<std::string, std::string> argsMap;
        for (size_t i = 0; i < key.size() && i < value.size(); ++i) {
            argsMap.emplace(key[i] != nullptr ? key[i] : "", value[i] != nullptr ? value[i] : "");
        }
        return ErrorManager::GetInstance().ReportErrMessage(error_code != nullptr ? error_code : "", argsMap);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    for (const char* k : key) {
        error.keys.emplace_back(k != nullptr ? k : "");
    }
    for (const char* v : value) {
        error.values.emplace_back(v != nullptr ? v : "");
    }
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}

__attribute__((weak)) int32_t ReportInnerErrMsg(const char* file_name, const char* func, uint32_t line,
                                                const char* error_code, const char* format, ...)
{
    char message[2048] = {0};
    va_list args;
    va_start(args, format);
    (void)vsnprintf(message, sizeof(message), format != nullptr ? format : "", args);
    va_end(args);
    if (!errmsg_capture::Enabled()) {
        (void)func;
        (void)line;
        return ErrorManager::GetInstance().ReportInterErrMessage(error_code != nullptr ? error_code : "", message);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    error.message = message;
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}
} // namespace error_message

namespace errmsg_test {
class CaptureGuard {
public:
    CaptureGuard()
    {
        errmsg_capture::Store().clear();
        errmsg_capture::Enabled() = true;
    }

    ~CaptureGuard()
    {
        errmsg_capture::Enabled() = false;
        errmsg_capture::Store().clear();
    }
};

inline void StopCapture()
{
    errmsg_capture::Enabled() = false;
    errmsg_capture::Store().clear();
}

inline std::string Describe(const errmsg_capture::ReportedError& report)
{
    std::string text = report.code;
    for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
        text += " " + report.keys[i] + "=" + report.values[i];
    }
    return text + " " + report.message;
}

inline void ExpectReport(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs = {},
                         const std::vector<std::string>& expectedPhrases = {})
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error report was captured";
    std::string captured;
    for (const auto& report : reports) {
        if (report.code == expectedCode) {
            bool matched = true;
            for (const auto& expected : expectedArgs) {
                bool found = false;
                for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
                    if (report.keys[i] == expected.first) {
                        found = true;
                        if (report.values[i] != expected.second) {
                            matched = false;
                        }
                    }
                }
                if (!found) {
                    matched = false;
                }
            }
            for (const auto& phrase : expectedPhrases) {
                if (report.message.find(phrase) == std::string::npos) {
                    matched = false;
                }
            }
            if (matched) {
                return;
            }
        }
        captured += "[" + Describe(report) + "]";
    }
    FAIL() << "error " << expectedCode << " with the expected arguments was not reported, captured: " << captured;
}
} // namespace errmsg_test

class SeluGradInferShapeTest : public testing::Test {};

TEST_F(SeluGradInferShapeTest, SameShapeSucceeds)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {2, 3, 4};
    gert::Shape outputsShape = {2, 3, 4};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* inferredYShape = context->GetOutputShape(0);
    ASSERT_NE(inferredYShape, nullptr);
    EXPECT_EQ(*inferredYShape, gradientsShape);
}

TEST_F(SeluGradInferShapeTest, BroadcastableShapeFails)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {2, 3, 4};
    gert::Shape outputsShape = {1, 3, 1};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(SeluGradInferShapeTest, CompatibleDynamicDimensionSucceeds)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {-1, 3, 4};
    gert::Shape outputsShape = {2, 3, 4};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* inferredYShape = context->GetOutputShape(0);
    ASSERT_NE(inferredYShape, nullptr);
    EXPECT_EQ(*inferredYShape, gradientsShape);
}

TEST_F(SeluGradInferShapeTest, DynamicDimensionDoesNotHideKnownMismatch)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {-1, 3, 4};
    gert::Shape outputsShape = {2, 5, 4};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(SeluGradInferShapeTest, UnknownGradientsRankAllowsRankNineOutputs)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {-2};
    gert::Shape outputsShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*context->GetOutputShape(0), gradientsShape);
}

TEST_F(SeluGradInferShapeTest, ScalarShapeSucceeds)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {};
    gert::Shape outputsShape = {};
    gert::Shape yShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDimNum(), 0);
}

TEST_F(SeluGradInferShapeTest, ScalarAndOneElementTensorAreNotSameShape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape scalarShape = {};
    gert::Shape tensorShape = {1};
    gert::Shape yShape = {};
    for (bool scalarFirst : {true, false}) {
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(2, 1)
                          .InputShapes(
                              {scalarFirst ? &scalarShape : &tensorShape, scalarFirst ? &tensorShape : &scalarShape})
                          .OutputShapes({&yShape})
                          .Build();
        EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}

TEST_F(SeluGradInferShapeTest, UnknownGradientsRankAllowsScalarOutputs)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {-2};
    gert::Shape outputsShape = {};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*context->GetOutputShape(0), gradientsShape);
}

TEST_F(SeluGradInferShapeTest, errmsg_missing_output_shape_reports_ez1014)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SeluGrad")->infer_shape;
    gert::Shape gradientsShape = {2, 3, 4};
    gert::Shape outputsShape = {2, 3, 4};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&gradientsShape, &outputsShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ1014");
}
