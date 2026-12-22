/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include <vector>

#include "gtest/gtest.h"

#include "../../../op_api/aclnn_add_rms_norm_hi_f4_quant.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace {
class l2_add_rms_norm_hi_f4_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "add_rms_norm_hi_f4_quant_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "add_rms_norm_hi_f4_quant_test TearDown" << endl; }
};

struct AddRmsHiF4Case {
    double epsilon = 1e-6;
    vector<int64_t> x1Dims{2, 128};
    vector<int64_t> x2Dims{2, 128};
    vector<int64_t> gammaDims{128};
    vector<int64_t> betaDims{128};
    aclDataType x1Dtype = ACL_FLOAT16;
    aclDataType x2Dtype = ACL_FLOAT16;
    aclDataType gammaDtype = ACL_FLOAT16;
    aclDataType betaDtype = ACL_FLOAT16;
    aclDataType yDtype = ACL_HIFLOAT4;
    aclDataType xOutDtype = ACL_FLOAT16;
    aclDataType scaleDtype = ACL_HIFLOAT4_SCALE;
    aclDataType rstdDtype = ACL_FLOAT;
    bool hasBeta = false;
};

aclnnStatus RunAddRmsNormHiF4Quant(const AddRmsHiF4Case& c)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x1_desc = TensorDesc(c.x1Dims, c.x1Dtype, ACL_FORMAT_ND);
    auto x2_desc = TensorDesc(c.x2Dims, c.x2Dtype, ACL_FORMAT_ND);
    auto gamma_desc = TensorDesc(c.gammaDims, c.gammaDtype, ACL_FORMAT_ND);
    auto beta_desc = TensorDesc(c.betaDims, c.betaDtype, ACL_FORMAT_ND);
    auto y_desc = TensorDesc(c.x1Dims, c.yDtype, ACL_FORMAT_ND);
    auto x_desc = TensorDesc(c.x1Dims, c.xOutDtype, ACL_FORMAT_ND);
    auto scale_desc = TensorDesc({2, 2, 1}, c.scaleDtype, ACL_FORMAT_ND);
    auto rstd_desc = TensorDesc({2, 1}, c.rstdDtype, ACL_FORMAT_ND);
    bool outputRstd = true;
    int64_t scaleAlg = 0;
    uint64_t workspaceSize = 0;
    if (c.hasBeta) {
        auto ut = OP_API_UT(aclnnAddRmsNormHiF4Quant,
                            INPUT(x1_desc, x2_desc, gamma_desc, beta_desc, c.epsilon, outputRstd, scaleAlg),
                            OUTPUT(y_desc, x_desc, scale_desc, rstd_desc));
        return ut.TestGetWorkspaceSize(&workspaceSize);
    }
    auto ut = OP_API_UT(aclnnAddRmsNormHiF4Quant,
                        INPUT(x1_desc, x2_desc, gamma_desc, nullptr, c.epsilon, outputRstd, scaleAlg),
                        OUTPUT(y_desc, x_desc, scale_desc, rstd_desc));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_add_rms_norm_hi_f4_quant_test, valid_params_succeed)
{
    EXPECT_EQ(RunAddRmsNormHiF4Quant(AddRmsHiF4Case{}), ACLNN_SUCCESS);
}

TEST_F(l2_add_rms_norm_hi_f4_quant_test, rejects_invalid_epsilon)
{
    for (double epsilon :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 0.0, -1e-6}) {
        AddRmsHiF4Case c;
        c.epsilon = epsilon;
        EXPECT_EQ(RunAddRmsNormHiF4Quant(c), ACLNN_ERR_PARAM_INVALID) << "epsilon=" << epsilon;
    }
}

TEST_F(l2_add_rms_norm_hi_f4_quant_test, rejects_invalid_dtype_and_shape)
{
    AddRmsHiF4Case x1Bad;
    x1Bad.x1Dtype = ACL_FLOAT;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(x1Bad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case x2DtypeBad;
    x2DtypeBad.x2Dtype = ACL_BF16;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(x2DtypeBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case x2ShapeBad;
    x2ShapeBad.x2Dims = {2, 64};
    EXPECT_EQ(RunAddRmsNormHiF4Quant(x2ShapeBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case gammaBad;
    gammaBad.gammaDims = {64};
    EXPECT_EQ(RunAddRmsNormHiF4Quant(gammaBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case betaBad;
    betaBad.hasBeta = true;
    betaBad.betaDims = {64};
    EXPECT_EQ(RunAddRmsNormHiF4Quant(betaBad), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_hi_f4_quant_test, rejects_invalid_output_dtype)
{
    AddRmsHiF4Case yBad;
    yBad.yDtype = ACL_FLOAT16;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(yBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case xBad;
    xBad.xOutDtype = ACL_BF16;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(xBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case scaleBad;
    scaleBad.scaleDtype = ACL_FLOAT;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(scaleBad), ACLNN_ERR_PARAM_INVALID);

    AddRmsHiF4Case rstdBad;
    rstdBad.rstdDtype = ACL_FLOAT16;
    EXPECT_EQ(RunAddRmsNormHiF4Quant(rstdBad), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_add_rms_norm_hi_f4_quant_test, rejects_rank_above_seven)
{
    AddRmsHiF4Case c;
    c.x1Dims = {1, 1, 1, 1, 1, 1, 1, 128};
    c.x2Dims = c.x1Dims;
    c.gammaDims = {128};
    EXPECT_EQ(RunAddRmsNormHiF4Quant(c), ACLNN_ERR_PARAM_INVALID);
}
