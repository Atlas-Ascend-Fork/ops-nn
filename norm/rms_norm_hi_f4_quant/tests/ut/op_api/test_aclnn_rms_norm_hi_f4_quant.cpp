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

#include "../../../op_api/aclnn_rms_norm_hi_f4_quant.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace {
class l2_rms_norm_hi_f4_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "rms_norm_hi_f4_quant_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "rms_norm_hi_f4_quant_test TearDown" << endl; }
};

struct RmsHiF4Case {
    double epsilon = 1e-6;
    vector<int64_t> xDims{2, 128};
    vector<int64_t> gammaDims{128};
    aclDataType xDtype = ACL_FLOAT16;
    aclDataType gammaDtype = ACL_FLOAT16;
    aclDataType betaDtype = ACL_FLOAT16;
    aclDataType yDtype = ACL_HIFLOAT4;
    aclDataType scaleDtype = ACL_HIFLOAT4_SCALE;
    aclDataType rstdDtype = ACL_FLOAT;
    vector<int64_t> betaDims{128};
    bool hasBeta = false;
};

aclnnStatus RunRmsNormHiF4Quant(const RmsHiF4Case& c)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x_desc = TensorDesc(c.xDims, c.xDtype, ACL_FORMAT_ND);
    auto gamma_desc = TensorDesc(c.gammaDims, c.gammaDtype, ACL_FORMAT_ND);
    auto beta_desc = TensorDesc(c.betaDims, c.betaDtype, ACL_FORMAT_ND);
    auto y_desc = TensorDesc(c.xDims, c.yDtype, ACL_FORMAT_ND);
    auto scale_desc = TensorDesc({2, 2, 1}, c.scaleDtype, ACL_FORMAT_ND);
    auto rstd_desc = TensorDesc({2, 1}, c.rstdDtype, ACL_FORMAT_ND);
    bool outputRstd = true;
    int64_t scaleAlg = 0;
    uint64_t workspaceSize = 0;
    if (c.hasBeta) {
        auto ut = OP_API_UT(aclnnRmsNormHiF4Quant,
                            INPUT(x_desc, gamma_desc, beta_desc, c.epsilon, outputRstd, scaleAlg),
                            OUTPUT(y_desc, scale_desc, rstd_desc));
        return ut.TestGetWorkspaceSize(&workspaceSize);
    }
    auto ut = OP_API_UT(aclnnRmsNormHiF4Quant, INPUT(x_desc, gamma_desc, nullptr, c.epsilon, outputRstd, scaleAlg),
                        OUTPUT(y_desc, scale_desc, rstd_desc));
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_rms_norm_hi_f4_quant_test, valid_params_succeed)
{
    EXPECT_EQ(RunRmsNormHiF4Quant(RmsHiF4Case{}), ACLNN_SUCCESS);
}

TEST_F(l2_rms_norm_hi_f4_quant_test, rejects_invalid_epsilon)
{
    for (double epsilon :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 0.0, -1e-6}) {
        RmsHiF4Case c;
        c.epsilon = epsilon;
        EXPECT_EQ(RunRmsNormHiF4Quant(c), ACLNN_ERR_PARAM_INVALID) << "epsilon=" << epsilon;
    }
}

TEST_F(l2_rms_norm_hi_f4_quant_test, rejects_invalid_input_dtype)
{
    RmsHiF4Case xBad;
    xBad.xDtype = ACL_FLOAT;
    EXPECT_EQ(RunRmsNormHiF4Quant(xBad), ACLNN_ERR_PARAM_INVALID);

    RmsHiF4Case gammaBad;
    gammaBad.gammaDtype = ACL_INT32;
    EXPECT_EQ(RunRmsNormHiF4Quant(gammaBad), ACLNN_ERR_PARAM_INVALID);

    RmsHiF4Case betaMismatch;
    betaMismatch.hasBeta = true;
    betaMismatch.gammaDtype = ACL_FLOAT;
    betaMismatch.betaDtype = ACL_FLOAT16;
    EXPECT_EQ(RunRmsNormHiF4Quant(betaMismatch), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_hi_f4_quant_test, rejects_invalid_gamma_or_beta_shape)
{
    RmsHiF4Case gammaBad;
    gammaBad.gammaDims = {64};
    EXPECT_EQ(RunRmsNormHiF4Quant(gammaBad), ACLNN_ERR_PARAM_INVALID);

    RmsHiF4Case betaBad;
    betaBad.hasBeta = true;
    betaBad.betaDims = {64};
    EXPECT_EQ(RunRmsNormHiF4Quant(betaBad), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_hi_f4_quant_test, rejects_invalid_output_dtype)
{
    RmsHiF4Case yBad;
    yBad.yDtype = ACL_FLOAT16;
    EXPECT_EQ(RunRmsNormHiF4Quant(yBad), ACLNN_ERR_PARAM_INVALID);

    RmsHiF4Case scaleBad;
    scaleBad.scaleDtype = ACL_FLOAT;
    EXPECT_EQ(RunRmsNormHiF4Quant(scaleBad), ACLNN_ERR_PARAM_INVALID);

    RmsHiF4Case rstdBad;
    rstdBad.rstdDtype = ACL_FLOAT16;
    EXPECT_EQ(RunRmsNormHiF4Quant(rstdBad), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_rms_norm_hi_f4_quant_test, rejects_rank_above_seven)
{
    RmsHiF4Case c;
    c.xDims = {1, 1, 1, 1, 1, 1, 1, 128};
    c.gammaDims = {128};
    EXPECT_EQ(RunRmsNormHiF4Quant(c), ACLNN_ERR_PARAM_INVALID);
}
