/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <limits>

#include "gtest/gtest.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "../../../../op_host/op_api/aclnn_situ_mx_quant.h"

using namespace std;

class l2_situ_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_situ_mx_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_situ_mx_quant_test TearDown" << endl; }
};

static aclnnStatus GetWorkspaceSize(double beta)
{
    auto x_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto y_desc = TensorDesc({2, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto y_scale_desc = TensorDesc({2, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    char* roundMode = const_cast<char*>("rint");
    auto ut = OP_API_UT(aclnnSituMxQuant,
                        INPUT(x_desc, beta, 0.0, false, static_cast<int64_t>(-1), static_cast<int64_t>(36), roundMode),
                        OUTPUT(y_desc, y_scale_desc));
    uint64_t workspace_size = 0;
    return ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_situ_mx_quant_test, beta_nan)
{
    EXPECT_EQ(GetWorkspaceSize(numeric_limits<double>::quiet_NaN()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_situ_mx_quant_test, beta_pos_inf)
{
    EXPECT_EQ(GetWorkspaceSize(numeric_limits<double>::infinity()), ACLNN_ERR_PARAM_INVALID);
}
