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
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_ctc_loss.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_ctc_loss_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ctc_loss_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ctc_loss_test TearDown" << std::endl; }
};

int64_t T = 12;
int64_t N = 4;
int64_t TEMP_N = N;
int64_t C = 5;
int64_t S = 7;
int64_t LOGALPHA_X = ((2 * S + 1) + 7) / 8 * 8;
// int64_t CC_V3 = 20000;

// logProbs is empty Tensor 空tensor
TEST_F(l2_ctc_loss_test, test_ctc_loss_logprobs_is_empty_tensor_normal)
{
    N = 0;
    S = 0;
    LOGALPHA_X = ((2 * S + 1) + 7) / 8 * 8;
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{});
    auto targetLengths = IntArrayDesc(vector<int64_t>{});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    N = TEMP_N;
    S = 7;
    LOGALPHA_X = ((2 * S + 1) + 7) / 8 * 8;
    ut.TestPrecision();
}

// ============以下为异常拦截场景
// output is null
TEST_F(l2_ctc_loss_test, test_ctc_loss_output_is_null)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = nullptr;
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// input is null
TEST_F(l2_ctc_loss_test, test_ctc_loss_input_is_null)
{
    auto logProbs = nullptr;
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// logProbs dtype不在范围内
TEST_F(l2_ctc_loss_test, test_ctc_loss_logprobs_dtype_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// negLogLikelihood dtype不在范围内
TEST_F(l2_ctc_loss_test, test_ctc_loss_negLogLikelihood_dtype_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_INT8, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// logAlpha dtype不在范围内
TEST_F(l2_ctc_loss_test, test_ctc_loss_logAlpha_dtype_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targets dtype不在范围内
TEST_F(l2_ctc_loss_test, test_ctc_loss_targets_dtype_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// logprobs first Dim is 0
TEST_F(l2_ctc_loss_test, test_ctc_loss_logprobs_first_dim_0_error)
{
    auto logProbs = TensorDesc({0, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// logProbs DimNum is not 3
TEST_F(l2_ctc_loss_test, test_ctc_loss_logProbs_dimnum_not_3_error)
{
    auto logProbs = TensorDesc({T, N, C, 2}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// blank is greater than C
TEST_F(l2_ctc_loss_test, test_ctc_loss_blank_greater_than_C_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = C + 1;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// inputLengths's max value is greater than T
TEST_F(l2_ctc_loss_test, test_ctc_loss_inputLengths_maxvalue_greater_than_T_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T + 1, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targetLengths's size is not N
TEST_F(l2_ctc_loss_test, test_ctc_loss_targetLengths_size_not_N_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targets's shape [N,S] , S < targetMaxLength
TEST_F(l2_ctc_loss_test, test_ctc_loss_target_second_dim_less_than_targetMaxLength_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S + 1, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targets's shape [X] , X not equal sum(targetLengths)
TEST_F(l2_ctc_loss_test, test_ctc_loss_target_1_dim_size_not_sumtargetlengths_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4 * S + 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targets's shape is not 1 or 2
TEST_F(l2_ctc_loss_test, test_ctc_loss_target_shape_isnot_1or2_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// negLogLikelihoodOut's shape is not N
TEST_F(l2_ctc_loss_test, test_ctc_loss_outNegLogLikelihood_shape_not_N_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N + 1}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// logAlphaOut's shape is not [N, T, LOGALPHA_X]
TEST_F(l2_ctc_loss_test, test_ctc_loss_outLogAlpha_shape_error)
{
    auto logProbs = TensorDesc({T, N, C}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({N, S}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto inputLengths = IntArrayDesc(vector<int64_t>{T, T, T, T});
    auto targetLengths = IntArrayDesc(vector<int64_t>{S, S, S, S});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({N}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({N, T, LOGALPHA_X + 1}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 2维(T,C)形态fp16大类别数(C>8180)场景放行，N按rank解析为1，不再误用C与MAX_BATCH比较
TEST_F(l2_ctc_loss_test, test_ctc_loss_logprobs_2dim_fp16_large_classnum)
{
    int64_t localT = 1;
    int64_t localN = 1;
    int64_t localC = 8181;
    int64_t localS = 1;
    int64_t logAlphaX = ((2 * localS + 1) + 7) / 8 * 8;
    auto logProbs = TensorDesc({localT, localC}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({localN, localS}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{localT});
    auto targetLengths = IntArrayDesc(vector<int64_t>{localS});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto logAlphaOut = TensorDesc({localN, localT, logAlphaX}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// fp16场景max(targetLengths)=1000拒绝：inputS由logAlphaOut尾维对齐反算((2*1000+1+7)/8*8-1)/2=1003，超出上限1000，
// 实际生效边界为999，与内核IsV3AiCoreSupport的对齐反算约束一致
TEST_F(l2_ctc_loss_test, test_ctc_loss_fp16_targetlengths_1000)
{
    int64_t localT = 1000;
    int64_t localN = 1;
    int64_t localC = 2;
    int64_t localS = 1000;
    int64_t logAlphaX = ((2 * localS + 1) + 7) / 8 * 8;
    auto logProbs = TensorDesc({localT, localN, localC}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({localN, localS}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{localT});
    auto targetLengths = IntArrayDesc(vector<int64_t>{localS});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({localN}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto logAlphaOut = TensorDesc({localN, localT, logAlphaX}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// fp16场景max(targetLengths)=1001超出上限拒绝
TEST_F(l2_ctc_loss_test, test_ctc_loss_fp16_targetlengths_1001)
{
    int64_t localT = 1001;
    int64_t localN = 1;
    int64_t localC = 2;
    int64_t localS = 1001;
    int64_t logAlphaX = ((2 * localS + 1) + 7) / 8 * 8;
    auto logProbs = TensorDesc({localT, localN, localC}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({localN, localS}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{localT});
    auto targetLengths = IntArrayDesc(vector<int64_t>{localS});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({localN}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto logAlphaOut = TensorDesc({localN, localT, logAlphaX}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// logProbs为非法视图：stride{21,5,1}对shape{12,4,5}非连续，且按stride外推的最大偏移21*11+5*3+1*4=250
// 大于等于storage元素数12*4*5=240，l0op::Contiguous校验失败返回nullptr并透传。
// 预期日志出现"ViewShape overlap"与"Invalid input tensor"错误，属用例预期输出。
// 以下新增用例的维度一律使用字面量，不读写文件级全局变量T/N/TEMP_N/C/S/LOGALPHA_X。
TEST_F(l2_ctc_loss_test, test_ctc_loss_logprobs_invalid_view_contiguous_error)
{
    auto logProbs = TensorDesc({12, 4, 5}, ACL_DOUBLE, ACL_FORMAT_ND, /*stride*/ {21, 5, 1}, /*offset*/ 0,
                               /*storage*/ {12, 4, 5});
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({4}, ACL_DOUBLE, ACL_FORMAT_ND);
    // logAlphaOut尾维((2*7+1)+7)/8*8=16
    auto logAlphaOut = TensorDesc({4, 12, 16}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER_NULLPTR);
}

// targets为非法视图：stride{8,1}对shape{4,7}非连续，最大偏移8*3+1*6=30大于等于storage元素数4*7=28，
// l0op::Contiguous校验失败返回nullptr并透传；logProbs为普通连续张量，logProbsReshapeAndContiguous正常返回。
// 预期日志出现"ViewShape overlap"与"Invalid input tensor"错误，属用例预期输出。
TEST_F(l2_ctc_loss_test, test_ctc_loss_targets_invalid_view_contiguous_error)
{
    auto logProbs = TensorDesc({12, 4, 5}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND, /*stride*/ {8, 1}, /*offset*/ 0, /*storage*/ {4, 7});
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({4, 12, 16}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER_NULLPTR);
}

// targets为BOOL类型：不等于INT32/INT64，进入l0op::Cast(BOOL->INT64)分支后走正常流程，
// 覆盖Cast分支的判断条件行；UT桩环境下Cast成功，整体返回成功。
// 维度一律使用字面量，不读写文件级全局变量T/N/TEMP_N/C/S/LOGALPHA_X。
TEST_F(l2_ctc_loss_test, test_ctc_loss_targets_bool_cast_to_int64_normal)
{
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targets = TensorDesc({4, 7}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto negLogLikelihoodOut = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto logAlphaOut = TensorDesc({4, 12, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, blank, zeroInfinity),
                        OUTPUT(negLogLikelihoodOut, logAlphaOut));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
