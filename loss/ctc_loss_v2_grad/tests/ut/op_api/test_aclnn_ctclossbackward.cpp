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
#include "../../../op_api/aclnn_ctc_loss_backward.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_ctc_loss_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ctc_loss_backward_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ctc_loss_backward_test TearDown" << std::endl; }
};

int64_t TT = 12;
int64_t NN = 4;
int64_t TEMP_NN = NN;
int64_t CC = 5;
int64_t SS = 7;
int64_t CC_V3 = 20000;

// 正常情況aicore target is bool
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_float_target_is_bool)
{
    auto gradOut = TensorDesc({NN}, ACL_FLOAT, ACL_FORMAT_ND)
                       .ValueRange(-10, 10)
                       .Value(vector<float>{1.0, 1.0, 1.0, 1.0});
    auto logProbs = TensorDesc({TT, NN, CC}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({NN, SS}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{TT, TT, TT, TT});
    auto targetLengths = IntArrayDesc(vector<int64_t>{SS, SS, SS, SS});
    auto negLogLikelihood = TensorDesc({NN}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({NN, TT, 15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({TT, NN, CC}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// ============以下为异常拦截场景
// 基准入参（取自上方正向用例）：gradOut={4}、logProbs={12,4,5}、targets={4,7}、inputLengths={12,12,12,12}、
// targetLengths={7,7,7,7}、negLogLikelihood={4}、logAlpha={4,12,15}、out={12,4,5}，blank=0，zeroInfinity=false。
// 维度一律写字面量。各负向用例只违反一条规则，入参均能通过其前的所有校验，精确落到目标校验分支。

// 910B 上 FLOAT16 的 S 超过上限：logAlpha={4,12,2003} 使 inputS=(2003-1)/2=1001 > 1000，
// shapeCheck 与 dtypeCheck 同时成立。形状校验（maxTargetLength 7 <= 1001、N/T/C 一致）全部通过后才进入
// CheckDtypeValid。 用 SocVersionManager 显式限定 910B（RAII，析构自动还原），不依赖桩默认的 SoC 版本
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_910b_float16_shape_exceeds_limit_failed)
{
    op::SocVersionManager socManager(op::SocVersion::ASCEND910B);
    auto gradOut = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    auto negLogLikelihood = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({4, 12, 2003}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({12, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// targets 第 1 维小于 max(targetLengths)：targets={4,6}，6 < 7；N 校验为真，在 targets 的 S 校验处失败
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_targets_dim1_less_than_max_target_length_failed)
{
    auto gradOut = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4, 6}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    auto negLogLikelihood = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({4, 12, 15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// batch size 不一致：仅 gradOut={3}（gradOutN=3 != inputN=4），其余 N 均为 4；targets 的 S 校验通过后在 N 校验处失败
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_batch_size_mismatch_failed)
{
    auto gradOut = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    auto negLogLikelihood = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({4, 12, 15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// time length 不一致：仅 logAlpha={4,11,15}（logAlphaT=11 != inputT=12），logAlphaN=4 使 N 校验通过，在 T 校验处失败
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_time_length_mismatch_failed)
{
    auto gradOut = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    auto negLogLikelihood = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({4, 11, 15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// symbol set 不一致：仅 out={12,4,6}（outC=6 != inputC=5），outN=4、outT=12 使 N/T 校验通过，在 C 校验处失败
// （CheckTargetAndOutShapeParameterValue 中的 out 与 logProbs 形状比较在其后，不会先命中）
TEST_F(l2_ctc_loss_backward_test, test_ctc_loss_backward_symbol_set_mismatch_failed)
{
    auto gradOut = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logProbs = TensorDesc({12, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto targets = TensorDesc({4, 7}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto inputLengths = IntArrayDesc(vector<int64_t>{12, 12, 12, 12});
    auto targetLengths = IntArrayDesc(vector<int64_t>{7, 7, 7, 7});
    auto negLogLikelihood = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto logAlpha = TensorDesc({4, 12, 15}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t blank = 0;
    bool zeroInfinity = false;
    auto out = TensorDesc({12, 4, 6}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnCtcLossBackward,
        INPUT(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, blank, zeroInfinity),
        OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
