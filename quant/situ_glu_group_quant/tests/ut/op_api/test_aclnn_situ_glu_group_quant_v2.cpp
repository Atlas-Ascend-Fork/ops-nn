/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_situ_glu_group_quant_v2.cpp
 * \brief aclnn-layer UT of aclnnSituGluGroupQuantV2. Both quantization modes are accepted. scaleAlg is a
 *        reserved parameter: its value (0 or 1) is validated for quantMode = 1 only and not for
 *        quantMode = 0.
 */

#include <iostream>

#include "gtest/gtest.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "../../../op_host/op_api/aclnn_situ_glu_group_quant_v2.h"

using namespace std;

// aclDataType enum values of the target CANN version: 42 = ACL_HIFLOAT4, 43 = ACL_HIFLOAT4_SCALE. Written as
// numeric constants so the UT also compiles with CANN versions whose acl headers do not define the enums yet.
constexpr aclDataType kAclHiFloat4 = static_cast<aclDataType>(42);
constexpr aclDataType kAclHiFloat4Scale = static_cast<aclDataType>(43);

class l2_situ_glu_group_quant_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_situ_glu_group_quant_v2_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_situ_glu_group_quant_v2_test TearDown" << endl; }
};

// quantMode = 0 (MX quantization): x [2, 128] -> y [2, 64] FLOAT8_E4M3FN, y_scale [2, 1, 2] FLOAT8_E8M0
static aclnnStatus GetMxWorkspaceSize(int64_t scaleAlg, int64_t groupListType)
{
    auto x_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto y_desc = TensorDesc({2, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto y_scale_desc = TensorDesc({2, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    char* roundMode = const_cast<char*>("rint");
    auto ut = OP_API_UT(
        aclnnSituGluGroupQuantV2,
        INPUT(x_desc, nullptr, nullptr, 1.0, 0.0, false, static_cast<int64_t>(-1), static_cast<int64_t>(0), scaleAlg,
              static_cast<int64_t>(36), 0.0, roundMode, groupListType),
        OUTPUT(y_desc, y_scale_desc));
    uint64_t workspace_size = 0;
    return ut.TestGetWorkspaceSize(&workspace_size);
}

// quantMode = 1 (HIFLOAT4 quantization): x [2, 128] -> y [2, 64] HIFLOAT4,
// y_scale [2, 1, 1] HIFLOAT4_SCALE (one 64-element scale group per row)
static aclnnStatus GetHiF4WorkspaceSize(int64_t scaleAlg, int64_t groupListType)
{
    auto x_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto y_desc = TensorDesc({2, 64}, kAclHiFloat4, ACL_FORMAT_ND);
    auto y_scale_desc = TensorDesc({2, 1, 1}, kAclHiFloat4Scale, ACL_FORMAT_ND);
    char* roundMode = const_cast<char*>("rint");
    auto ut = OP_API_UT(
        aclnnSituGluGroupQuantV2,
        INPUT(x_desc, nullptr, nullptr, 1.0, 0.0, false, static_cast<int64_t>(-1), static_cast<int64_t>(1), scaleAlg,
              static_cast<int64_t>(42), 0.0, roundMode, groupListType),
        OUTPUT(y_desc, y_scale_desc));
    uint64_t workspace_size = 0;
    return ut.TestGetWorkspaceSize(&workspace_size);
}

constexpr int64_t kCountMode = 1;
constexpr int64_t kCumsumMode = 0;

// The aclnn-layer parameter checks reject invalid input with ACLNN_ERR_PARAM_INVALID. A call that passes them
// goes on to the aclnnInner interface, which needs a runtime context and therefore cannot complete in this UT
// environment; such a call is recognised by its result not being ACLNN_ERR_PARAM_INVALID.
TEST_F(l2_situ_glu_group_quant_v2_test, mx_quantization_passes_param_checks)
{
    EXPECT_NE(GetMxWorkspaceSize(0, kCountMode), ACLNN_ERR_PARAM_INVALID);
}

// the MX quantization path accepts cumsum mode as well
TEST_F(l2_situ_glu_group_quant_v2_test, mx_quantization_cumsum_mode_passes_param_checks)
{
    EXPECT_NE(GetMxWorkspaceSize(0, kCumsumMode), ACLNN_ERR_PARAM_INVALID);
}

// scaleAlg takes no effect for quantMode = 0 and is not validated there
TEST_F(l2_situ_glu_group_quant_v2_test, mx_quantization_scale_alg_not_validated)
{
    EXPECT_NE(GetMxWorkspaceSize(7, kCountMode), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_situ_glu_group_quant_v2_test, hifloat4_quantization_passes_param_checks)
{
    EXPECT_NE(GetHiF4WorkspaceSize(0, kCountMode), ACLNN_ERR_PARAM_INVALID);
    EXPECT_NE(GetHiF4WorkspaceSize(1, kCountMode), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_situ_glu_group_quant_v2_test, hifloat4_quantization_scale_alg_invalid)
{
    EXPECT_EQ(GetHiF4WorkspaceSize(2, kCountMode), ACLNN_ERR_PARAM_INVALID);
}

// the hifloat4 quantization path supports count mode only
TEST_F(l2_situ_glu_group_quant_v2_test, hifloat4_quantization_cumsum_mode_rejected)
{
    EXPECT_EQ(GetHiF4WorkspaceSize(0, kCumsumMode), ACLNN_ERR_PARAM_INVALID);
}
