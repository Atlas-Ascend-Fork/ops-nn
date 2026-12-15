/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include <iostream>
#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "../../../../op_host/op_api/aclnn_foreach_sub_scalar_v2.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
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

using namespace std;

class l2_foreach_sub_scalar_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_sub_scalar_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_sub_scalar_test TearDown" << endl; }
};

// dtype DOUBLE
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_double)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc(1.0);
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto x = TensorDesc(selfDims[0], ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// dtype float16
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_fp16)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc((double)1.0);
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto x = TensorDesc(selfDims[0], ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// dtype int32
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_int32)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc((int32_t)1);
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto x = TensorDesc(selfDims[0], ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_INT32, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// out and self different dtype
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_dtype_different)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc(1.0);
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto x = TensorDesc(selfDims[0], ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// out and self different shape
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalarforeach_sub_scalar_v2_test_shape_different)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc(1.0);
    vector<vector<int64_t>> outDims = {{2, 6}};
    auto x = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// private format
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_)
{
    vector<vector<int64_t>> selfDims = {{2, 2}};
    auto scalar_desc = ScalarDesc(1.0);
    vector<vector<int64_t>> outDims = {{2, 2}};
    auto x = TensorDesc(selfDims[0], ACL_BF16, ACL_FORMAT_NC1HWC0).ValueRange(-1, 1);
    auto out = TensorDesc(outDims[0], ACL_BF16, ACL_FORMAT_NC1HWC0).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// support non-contiguous input and output
TEST_F(l2_foreach_sub_scalar_v2_test, ascend910B2_foreach_sub_scalar_v2_test_non_contiguous)
{
    vector<int64_t> selfDims = {2, 4};
    auto scalar_desc = ScalarDesc((double)1.0);
    vector<int64_t> outDims = {2, 4};
    auto x = TensorDesc(selfDims, ACL_FLOAT16, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(-1, 1);
    auto out = TensorDesc(outDims, ACL_FLOAT16, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

class l2_foreach_sub_scalar_v2_errmsg_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_sub_scalar_v2_errmsg_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_sub_scalar_v2_errmsg_test TearDown" << endl; }
};

TEST_F(l2_foreach_sub_scalar_v2_errmsg_test, errmsg_format_mismatch_reports_ez0018)
{
    vector<int64_t> dims = {2, 2};
    auto scalar_desc = ScalarDesc(1.0);
    auto x = TensorDesc(dims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(dims, ACL_FLOAT, ACL_FORMAT_NCHW).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    errmsg_test::CaptureGuard capture;
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    errmsg_test::ExpectReport("EZ0018", {{"param_names", "x,out"}, {"incorrect_formats", "ND, NCHW"}});
}

TEST_F(l2_foreach_sub_scalar_v2_errmsg_test, errmsg_private_format_reports_ez0035)
{
    vector<int64_t> dims = {2, 2};
    auto scalar_desc = ScalarDesc(1.0);
    auto x = TensorDesc(dims, ACL_BF16, ACL_FORMAT_NC1HWC0).ValueRange(-1, 1);
    auto out = TensorDesc(dims, ACL_BF16, ACL_FORMAT_NC1HWC0).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    errmsg_test::CaptureGuard capture;
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    errmsg_test::ExpectReport("EZ0035", {{"param_name", "x"}, {"incorrect_format", "NC1HWC0"}});
}

// SoC without a registered dtype support list is rejected by the runtime-error branch
TEST_F(l2_foreach_sub_scalar_v2_errmsg_test, errmsg_unsupported_soc_reports_ez3002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910);
    vector<int64_t> dims = {2, 2};
    auto scalar_desc = ScalarDesc(1.0);
    auto x = TensorDesc(dims, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc(dims, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachSubScalarV2, INPUT(xList, scalar_desc), OUTPUT(outList));
    errmsg_test::CaptureGuard capture;
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    errmsg_test::ExpectReport("EZ3002", {{"optype", "ForeachSubScalar"}, {"opskernel", "AiCore"}});
}
