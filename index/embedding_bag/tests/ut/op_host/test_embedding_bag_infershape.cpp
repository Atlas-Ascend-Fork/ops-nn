/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include <gtest/gtest.h>
#include "../../../op_graph/embedding_bag_proto.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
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

using namespace ge;
using namespace op;

class EmbeddingBagProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingBagProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingBagProtoTest TearDown" << std::endl; }
};

TEST_F(EmbeddingBagProtoTest, infer_shape_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ge::op::EmbeddingBag op;
    op.UpdateInputDesc("weight", create_desc({1024, 4096}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({1024}, ge::DT_INT32));
    op.UpdateInputDesc("offsets", create_desc({1024}, ge::DT_INT32));
    op.SetAttr("mode", 1);
    op.SetAttr("scale_grad_by_freq", false);
    op.SetAttr("sparse", false);
    op.SetAttr("include_last_offset", false);
    op.SetAttr("padding_idx", -1);

    std::vector<int64_t> expectedValueShape = {1024, 4096};
    Runtime2TestParam param{{"mode", "scale_grad_by_freq", "sparse", "include_last_offset", "padding_idx"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDescByName("y");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(EmbeddingBagProtoTest, infer_dtype_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef1 = ge::DT_FLOAT;
        ge::DataType inputRef2 = ge::DT_INT32;
        ge::DataType inputRef3 = ge::DT_INT32;
        ge::DataType outputRef1 = ge::DT_FLOAT;
        ge::DataType outputRef2 = ge::DT_INT32;
        ge::DataType outputRef3 = ge::DT_INT32;
        ge::DataType outputRef4 = ge::DT_INT32;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 4)
                                 .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef1, &inputRef2, &inputRef3})
                                 .OutputDataTypes({&outputRef1, &outputRef2, &outputRef3, &outputRef4})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef1);
    }
}

TEST_F(EmbeddingBagProtoTest, optional_offsets_for_2d_indices)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    for (const auto& mode : {"sum", "mean", "max"}) {
        for (bool includeLastOffset : {false, true}) {
            gert::Shape weight = {10, 4};
            gert::Shape indices = {2, 3};
            gert::Shape sampleWeights = {2, 3};
            auto holder = gert::InferShapeContextFaker()
                              .NodeIoNum(3, 4)
                              .IrInstanceNum({1, 1, 0, 1}, {1, 1, 1, 1})
                              .InputShapes({&weight, &indices, &sampleWeights})
                              .NodeAttrs(
                                  {{"mode", Ops::NN::AnyValue::CreateFrom<std::string>(mode)},
                                   {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                   {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                   {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(includeLastOffset)},
                                   {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                              .Build();
            auto context = holder.GetContext<gert::InferShapeContext>();
            ASSERT_EQ(context->GetOptionalInputShape(2), nullptr);
            ASSERT_EQ(inferShape(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(*context->GetOutputShape(0), gert::Shape({2, 4}));
            EXPECT_EQ(*context->GetOutputShape(1), gert::Shape({6}));
            EXPECT_EQ(*context->GetOutputShape(2), gert::Shape({2}));
            EXPECT_EQ(*context->GetOutputShape(3), std::string(mode) == "max" ? gert::Shape({2, 4}) : gert::Shape({0}));
        }
    }
}

TEST_F(EmbeddingBagProtoTest, auxiliary_dtypes_follow_optional_indices_and_offsets)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferDtype = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_datatype;
    for (auto indicesDtype : {ge::DT_INT32, ge::DT_INT64}) {
        for (bool hasOffsets : {false, true}) {
            auto weightDtype = ge::DT_FLOAT;
            auto offsetsDtype = ge::DT_INT64;
            auto sampleWeightDtype = ge::DT_FLOAT;
            ge::DataType yDtype, offset2bagDtype, bagSizeDtype, maxIndicesDtype;
            std::vector<void*> inputs = {&weightDtype, &indicesDtype};
            if (hasOffsets) {
                inputs.push_back(&offsetsDtype);
            }
            inputs.push_back(&sampleWeightDtype);
            auto holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(inputs.size(), 4)
                              .IrInstanceNum({1, 1, hasOffsets ? 1 : 0, 1}, {1, 1, 1, 1})
                              .InputDataTypes(inputs)
                              .OutputDataTypes({&yDtype, &offset2bagDtype, &bagSizeDtype, &maxIndicesDtype})
                              .Build();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            ASSERT_EQ(inferDtype(context), ge::GRAPH_SUCCESS);
            auto expected = hasOffsets ? ge::DT_INT64 : indicesDtype;
            EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
            EXPECT_EQ(context->GetOutputDataType(1), expected);
            EXPECT_EQ(context->GetOutputDataType(2), expected);
            EXPECT_EQ(context->GetOutputDataType(3), expected);
        }
    }
}

TEST_F(EmbeddingBagProtoTest, errmsg_offsets_required_for_1d_indices_reports_ez0037)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    gert::Shape weight = {10, 4};
    gert::Shape indices = {6};
    gert::Shape sampleWeights = {6};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1}, {1, 1, 1, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetOptionalInputShape(2), nullptr);
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(inferShape(context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "offsets"}});
}

TEST_F(EmbeddingBagProtoTest, errmsg_missing_output_shape_reports_ez9999)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    gert::Shape weight = {10, 4};
    gert::Shape indices = {2, 3};
    gert::Shape sampleWeights = {2, 3};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1}, {1, 1, 1, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"include_last_offset", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"padding_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetOptionalInputShape(2), nullptr);
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(inferShape(context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ9999", {}, {"output y shape is null", "contact technical support"});
}

TEST_F(EmbeddingBagProtoTest, errmsg_missing_include_last_offset_attr_reports_ez0037)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optionalInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    gert::Shape weight = {10, 4};
    gert::Shape indices = {2, 3};
    gert::Shape sampleWeights = {2, 3};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 0, 1}, {1, 1, 1, 1})
                      .InputShapes({&weight, &indices, &sampleWeights})
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(inferShape(context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "include_last_offset"}});
}

// runtime2.0 (Ascend950) path: mode attr missing
// legacy path (non Ascend950/350): include_last_offset attr missing
TEST_F(EmbeddingBagProtoTest, errmsg_legacy_missing_include_last_offset_attr_reports_ez0037)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optionalInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_[optionalInfo.soc_version] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_shape;
    gert::Shape weight = {10, 4};
    gert::Shape indices = {2, 3};
    gert::Shape offsets = {2};
    gert::Shape sampleWeights = {2, 3};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 4)
                      .IrInstanceNum({1, 1, 1, 1}, {1, 1, 1, 1})
                      .InputShapes({&weight, &indices, &offsets, &sampleWeights})
                      .NodeAttrs({{"mode", Ops::NN::AnyValue::CreateFrom<std::string>("sum")},
                                  {"scale_grad_by_freq", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"sparse", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    errmsg_test::CaptureGuard capture;
    EXPECT_EQ(inferShape(context), ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "include_last_offset"}});
}

// legacy path (non Ascend950/350): mode attr missing
