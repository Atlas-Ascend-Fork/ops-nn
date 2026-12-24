/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "log/log.h"
#include "op_api/aclnn_util_nn.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

#include "../../../../op_host/op_api/aclnn_add_rms_norm_dynamic_quant.h"
#include "../../../../op_host/op_api/add_rms_norm_dynamic_quant.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_add_rms_norm_dynamic_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_dynamic_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "add_rms_norm_dynamic_quant_test TearDown" << endl; }
};

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910B_case_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_FLOAT16, ACL_FORMAT_ND);

    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    double eps = 1e-5;

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910B_case_002)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

//***************************************************************************************************************
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_001)
{
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_002)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_003)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_case_004)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc(
        {
            64,
        },
        ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);

    double eps = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, eps),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_rank_zero_x_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuant,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5),
        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_rank_one_x_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuant,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, 1e-5),
        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}

// A2 上 x2 dtype 与 x1 不一致应在首段返回 161002（修复前一致性检查被 IsRegbase 门控，
// 混配首段放行、执行段以资料外内部码 561000 失败，issue #8695）
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910b_dtype_relation_x2_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, 1e-5),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// A2 上 gamma dtype 与 x1 不一致应在首段返回 161002（同 issue #8695 机制）
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910b_dtype_relation_gamma_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, 1e-5),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// A2 上 s2-only（s1 为空指针）违反资料 :188 配套约束，应在首段返回 161002；
// 修复前落到 tiling 才失败，错误以资料外内部码 561103 透出（issue #8696）
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend910b_s2_only_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(
        aclnnAddRmsNormDynamicQuant,
        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, (aclTensor*)nullptr, tensor_desc_s2, 1e-5),
        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 白盒记录 l0op::AddRmsNormDynamicQuant 与 l0op::ViewCopy 调用（私有命名空间 + hidden 可见性 +
// 重命名 extern "C" 入口，不改变正式库或其他用例的符号解析，对齐 test_aclnn_matmul.cpp /
// test_aclnn_convolution_internal_cover.cpp 先例）。
#pragma GCC visibility push(hidden)
namespace add_rms_norm_dynamic_quant_viewcopy_whitebox {

struct CallTrace {
    int l0CallCount = 0;
    std::vector<const aclTensor*> viewCopyTargets;

    void Reset()
    {
        l0CallCount = 0;
        viewCopyTargets.clear();
    }
};

CallTrace& GetCallTrace()
{
    static CallTrace trace;
    return trace;
}

namespace l0op {
const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor* /*executor*/) { return x; }

const aclTensor* ViewCopy(const aclTensor* src, const aclTensor* dst, aclOpExecutor* /*executor*/)
{
    GetCallTrace().viewCopyTargets.push_back(dst);
    return src;
}

const std::array<aclTensor*, 5> AddRmsNormDynamicQuant(
    const aclTensor* x1, const aclTensor* /*x2*/, const aclTensor* /*gamma*/, const aclTensor* /*smoothScale1Optional*/,
    const aclTensor* smoothScale2Optional, const aclTensor* /*betaOptional*/, double /*epsilon*/,
    const aclBoolArray* /*outputMask*/, int dstType, const aclTensor* xOutRef, const aclTensor* scale1OutRef,
    const aclTensor* scale2OutRef, aclOpExecutor* executor)
{
    ++GetCallTrace().l0CallCount;
    const op::Shape dummyShape({1});
    const bool out2Flag = smoothScale2Optional != nullptr;
    aclTensor* y1Out = executor->AllocTensor(x1->GetViewShape(), op::DataType(dstType), op::Format::FORMAT_ND);
    aclTensor* y2Out = executor->AllocTensor(out2Flag ? x1->GetViewShape() : dummyShape, op::DataType(dstType),
                                             op::Format::FORMAT_ND);
    aclTensor* xOut = executor->AllocTensor(xOutRef->GetViewShape(), xOutRef->GetDataType(), op::Format::FORMAT_ND);
    aclTensor* scale1Out = executor->AllocTensor(scale1OutRef->GetViewShape(), scale1OutRef->GetDataType(),
                                                 op::Format::FORMAT_ND);
    aclTensor* scale2Out = executor->AllocTensor(out2Flag ? scale2OutRef->GetViewShape() : dummyShape,
                                                 scale2OutRef->GetDataType(), op::Format::FORMAT_ND);
    return {y1Out, y2Out, xOut, scale1Out, scale2Out};
}
} // namespace l0op

#define aclnnAddRmsNormDynamicQuantGetWorkspaceSize add_rms_norm_dynamic_quant_wb_GetWorkspaceSize
#define aclnnAddRmsNormDynamicQuant add_rms_norm_dynamic_quant_wb_Exec
#include "../../../../op_host/op_api/aclnn_add_rms_norm_dynamic_quant.cpp"
#undef aclnnAddRmsNormDynamicQuantGetWorkspaceSize
#undef aclnnAddRmsNormDynamicQuant

} // namespace add_rms_norm_dynamic_quant_viewcopy_whitebox

// 主 UT 链接行不含 unified_dlog，按 test_aclnn_convolution_internal_cover.cpp 先例补 weak+hidden
// 日志弱桩（不与全仓聚合 UT 中其他用例或正式库产生符号冲突）。
__attribute__((weak, visibility("hidden"))) void DlogRecordInner(int32_t /*moduleId*/, int32_t /*level*/,
                                                                 const char* /*fmt*/, ...)
{}

__attribute__((weak, visibility("hidden"))) int32_t CheckLogLevelInner(int32_t /*moduleId*/, int32_t /*level*/)
{
    return 0;
}

__attribute__((weak, visibility("hidden"))) void ReportErrorMessageInner(const std::string& /*code*/,
                                                                         const char* /*fmt*/, ...)
{}

extern "C" __attribute__((weak, visibility("hidden"))) void DlogRecord(int32_t /*moduleId*/, int32_t /*level*/,
                                                                       const char* /*fmt*/, ...)
{}

extern "C" __attribute__((weak, visibility("hidden"))) int32_t CheckLogLevel(int32_t /*moduleId*/, int32_t /*level*/)
{
    return 0;
}
#pragma GCC visibility pop

// 单路（不传 smoothScale2Optional）下 y2Out 为无效占位：全平台（950/910B/910_93）不校验 y2Out 形状、
// 不执行 y2Out/scale2Out ViewCopy，且不因 y2Out 为空占位触发整算子误早退（必须真正调用 L0 并回写
// y1Out/xOut/scale1Out；覆盖无 smooth 与仅 smooth1 组合）。
TEST_F(l2_add_rms_norm_dynamic_quant_test, single_path_accepts_non_placeholder_and_empty_y2out_across_socs)
{
    for (auto soc : {op::SocVersion::ASCEND950, op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SocVersionManager versionManager(soc);
        for (bool withSmooth1 : {false, true}) {
            for (const auto& y2Shape : {std::vector<int64_t>{8, 64}, std::vector<int64_t>{0, 64}}) {
                auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
                auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
                auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
                auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
                auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
                auto tensor_desc_y2 = TensorDesc(y2Shape, ACL_INT8, ACL_FORMAT_ND);
                auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
                auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
                auto tensor_desc_scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
                aclTensor* s1Ptr = withSmooth1 ? tensor_desc_s1.ToAclTypeRawPtr() : nullptr;

                auto ut = OP_API_UT(
                    aclnnAddRmsNormDynamicQuant,
                    INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, s1Ptr, (aclTensor*)nullptr, 1e-5),
                    OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

                uint64_t workspace_size = 0;
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);

                // 白盒断言真实调用了 L0 且仅向 y1Out/xOut/scale1Out 执行 ViewCopy（不误早退、不回写 y2Out/scale2Out）。
                auto x1 = tensor_desc_x1.ToAclType();
                auto x2 = tensor_desc_x2.ToAclType();
                auto gamma = tensor_desc_gamma.ToAclType();
                auto s1 = tensor_desc_s1.ToAclType();
                auto y1 = tensor_desc_y1.ToAclType();
                auto y2 = tensor_desc_y2.ToAclType();
                auto xOut = tensor_desc_x.ToAclType();
                auto scale1 = tensor_desc_scale1.ToAclType();
                auto scale2 = tensor_desc_scale2.ToAclType();
                auto& trace = add_rms_norm_dynamic_quant_viewcopy_whitebox::GetCallTrace();
                trace.Reset();

                uint64_t wbWorkspaceSize = 0;
                aclOpExecutor* wbExecutor = nullptr;
                aclnnStatus wbRet = add_rms_norm_dynamic_quant_viewcopy_whitebox::
                    add_rms_norm_dynamic_quant_wb_GetWorkspaceSize(
                        x1.get(), x2.get(), gamma.get(), withSmooth1 ? s1.get() : nullptr, nullptr, 1e-5, y1.get(),
                        y2.get(), xOut.get(), scale1.get(), scale2.get(), &wbWorkspaceSize, &wbExecutor);
                std::unique_ptr<aclOpExecutor> executorGuard(wbExecutor);
                EXPECT_EQ(wbRet, ACLNN_SUCCESS);
                EXPECT_EQ(trace.l0CallCount, 1);
                const std::vector<const aclTensor*> expectedTargets = {y1.get(), xOut.get(), scale1.get()};
                EXPECT_EQ(trace.viewCopyTargets, expectedTargets);
            }
        }
    }
}

// 双路（传 smoothScale2Optional）仍完整执行 L0 并向 5 路输出执行 ViewCopy；
// 真正空输入（x1={0,64}）仍走早退（workspace=0，不调用 L0 与 ViewCopy）。
TEST_F(l2_add_rms_norm_dynamic_quant_test, dual_path_viewcopies_all_outputs_and_empty_x_early_returns)
{
    for (auto soc : {op::SocVersion::ASCEND950, op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SocVersionManager versionManager(soc);
        auto x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        auto y2 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        auto xOut = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

        auto& trace = add_rms_norm_dynamic_quant_viewcopy_whitebox::GetCallTrace();
        trace.Reset();
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus ret = add_rms_norm_dynamic_quant_viewcopy_whitebox::add_rms_norm_dynamic_quant_wb_GetWorkspaceSize(
            x1.get(), x2.get(), gamma.get(), s1.get(), s2.get(), 1e-5, y1.get(), y2.get(), xOut.get(), scale1.get(),
            scale2.get(), &ws, &exec);
        std::unique_ptr<aclOpExecutor> execGuard(exec);
        EXPECT_EQ(ret, ACLNN_SUCCESS);
        EXPECT_EQ(trace.l0CallCount, 1);
        const std::vector<const aclTensor*> expectedDualTargets = {y1.get(), xOut.get(), scale1.get(), y2.get(),
                                                                   scale2.get()};
        EXPECT_EQ(trace.viewCopyTargets, expectedDualTargets);

        // 真空输入早退对照组
        auto emptyX1 = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto emptyX2 = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto emptyY1 = TensorDesc({0, 64}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        auto emptyY2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        auto emptyXOut = TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        auto emptyS1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto emptyS2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

        trace.Reset();
        uint64_t emptyWs = 99;
        aclOpExecutor* emptyExec = nullptr;
        aclnnStatus
            emptyRet = add_rms_norm_dynamic_quant_viewcopy_whitebox::add_rms_norm_dynamic_quant_wb_GetWorkspaceSize(
                emptyX1.get(), emptyX2.get(), gamma.get(), nullptr, nullptr, 1e-5, emptyY1.get(), emptyY2.get(),
                emptyXOut.get(), emptyS1.get(), emptyS2.get(), &emptyWs, &emptyExec);
        std::unique_ptr<aclOpExecutor> emptyExecGuard(emptyExec);
        EXPECT_EQ(emptyRet, ACLNN_SUCCESS);
        EXPECT_EQ(emptyWs, 0U);
        EXPECT_EQ(trace.l0CallCount, 0);
        EXPECT_TRUE(trace.viewCopyTargets.empty());
    }
}

// 双路（传 smoothScale2Optional）时 y2Out 为有效输出，950 上错 shape 仍在首段返回 561002。
TEST_F(l2_add_rms_norm_dynamic_quant_test, ascend950_dual_path_rejects_mismatched_y2out)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto tensor_desc_x1 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_x2 = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_gamma = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s1 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_s2 = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_y1 = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto tensor_desc_x = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_desc_scale1 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_desc_scale2 = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(tensor_desc_x1, tensor_desc_x2, tensor_desc_gamma, tensor_desc_s1, tensor_desc_s2, 1e-5),
                        OUTPUT(tensor_desc_y1, tensor_desc_y2, tensor_desc_x, tensor_desc_scale1, tensor_desc_scale2));

    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_INNER_TILING_ERROR);
}
