/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_ctc_loss.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;

class l2_ctc_loss_lengths_test : public testing::Test {};

// 仅测试参数阶段：无需执行 numerical kernel；原生 SDK/项目 CI 仍需编译和运行。
static void ExpectInvalidLengths(const std::vector<int64_t>& inputs, const std::vector<int64_t>& lengths,
                                 bool padded = true, int64_t batch = 4)
{
    auto logProbs = TensorDesc({3, batch, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, -1);
    auto targets = TensorDesc(padded ? std::vector<int64_t>{batch, 1} : std::vector<int64_t>{4}, ACL_INT64,
                              ACL_FORMAT_ND)
                       .ValueRange(1, 2);
    auto inputLengths = IntArrayDesc(inputs);
    auto targetLengths = IntArrayDesc(lengths);
    auto loss = TensorDesc({batch}, ACL_FLOAT, ACL_FORMAT_ND);
    auto alpha = TensorDesc({batch, 3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, 0, false),
                        OUTPUT(loss, alpha));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ctc_loss_lengths_test, negative_input_length) { ExpectInvalidLengths({-1, 3, 3, 3}, {1, 1, 1, 1}); }

TEST_F(l2_ctc_loss_lengths_test, negative_padded_target_length) { ExpectInvalidLengths({3, 3, 3, 3}, {-1, 1, 1, 1}); }

TEST_F(l2_ctc_loss_lengths_test, negative_concatenated_target_length)
{
    ExpectInvalidLengths({3, 3, 3, 3}, {-1, 1, 1, 1}, false);
}

TEST_F(l2_ctc_loss_lengths_test, excessive_input_length_has_no_sum_overflow)
{
    const auto max = std::numeric_limits<int64_t>::max();
    ExpectInvalidLengths({max, 1, 1, 1}, {1, 1, 1, 1});
}

TEST_F(l2_ctc_loss_lengths_test, target_length_overflows_output_shape)
{
    ExpectInvalidLengths({3, 3, 3, 3}, {std::numeric_limits<int64_t>::max(), 1, 1, 1});
}

TEST_F(l2_ctc_loss_lengths_test, concatenated_target_sum_overflows)
{
    const auto length = std::numeric_limits<int64_t>::max() / 3;
    ExpectInvalidLengths({3, 3, 3, 3}, {length, length, length, length}, false);
}

static void ExpectValidLengths(bool batched)
{
    const auto shape = batched ? std::vector<int64_t>{3, 4, 5} : std::vector<int64_t>{3, 5};
    const int64_t batch = batched ? 4 : 1;
    auto logProbs = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, -1);
    auto targets = TensorDesc({batch, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 2);
    auto inputLengths = IntArrayDesc(std::vector<int64_t>(batch, 3));
    auto targetLengths = IntArrayDesc(std::vector<int64_t>(batch, 1));
    auto loss = TensorDesc(batched ? std::vector<int64_t>{batch} : std::vector<int64_t>{}, ACL_FLOAT, ACL_FORMAT_ND);
    auto alpha = TensorDesc({batch, 3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, 0, false),
                        OUTPUT(loss, alpha));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_ctc_loss_lengths_test, valid_batched_lengths) { ExpectValidLengths(true); }

TEST_F(l2_ctc_loss_lengths_test, valid_unbatched_lengths) { ExpectValidLengths(false); }

TEST_F(l2_ctc_loss_lengths_test, valid_concatenated_targets_batched_and_unbatched)
{
    for (bool batched : {false, true}) {
        SCOPED_TRACE(batched);
        const vector<int64_t> lengths = batched ? vector<int64_t>{0, 1, 2, 1} : vector<int64_t>{2};
        const int64_t batch = batched ? 4 : 1;
        auto logProbs = TensorDesc(batched ? vector<int64_t>{3, 4, 5} : vector<int64_t>{3, 5}, ACL_FLOAT, ACL_FORMAT_ND)
                            .ValueRange(-2, -1);
        auto targets = TensorDesc({batched ? 4 : 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 2);
        auto inputLengths = IntArrayDesc(vector<int64_t>(batch, 3));
        auto targetLengths = IntArrayDesc(lengths);
        auto loss = TensorDesc(batched ? vector<int64_t>{batch} : vector<int64_t>{}, ACL_FLOAT, ACL_FORMAT_ND);
        auto alpha = TensorDesc({batch, 3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
        for (bool zeroInfinity : {false, true}) {
            auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, 0, zeroInfinity),
                                OUTPUT(loss, alpha));
            uint64_t workspace = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace), ACLNN_SUCCESS);
        }
    }
}

TEST_F(l2_ctc_loss_lengths_test, concatenated_target_sum_must_match_storage)
{
    // All lengths are valid individually; their sum is 5, not the storage size 4.
    ExpectInvalidLengths({3, 3, 3, 3}, {1, 1, 2, 1}, false);
}

// 求和恰好只在最后一个元素处越界：(max/2)*2 = max-1 仍在 int64 范围内，
// 再加 2 时逐元素累加检查必须命中，而不是依赖最终比较或让累加本身溢出。
TEST_F(l2_ctc_loss_lengths_test, concatenated_target_sum_overflows_on_last_element)
{
    const auto half = std::numeric_limits<int64_t>::max() / 2;
    ExpectInvalidLengths({3, 3, 3}, {half, half, 2}, false, 3);
}

// 一维拼接 targets 的正向路径（calculateSum = (dimNum == 1) 为 true）：
// targets.GetDim(0) 必须等于 sum(targetLengths)，logAlphaOut 宽度为 2*max+1 的 8 元素对齐。
static void ExpectValidConcatenated(int64_t targetSize, const std::vector<int64_t>& lengths, bool batched)
{
    const int64_t batch = batched ? static_cast<int64_t>(lengths.size()) : 1;
    ASSERT_EQ(batch, static_cast<int64_t>(lengths.size()));
    const int64_t maxLength = *std::max_element(lengths.begin(), lengths.end());
    auto logProbs = TensorDesc(batched ? std::vector<int64_t>{5, batch, 3} : std::vector<int64_t>{5, 3}, ACL_FLOAT,
                               ACL_FORMAT_ND)
                        .ValueRange(-2, -1);
    auto targets = TensorDesc({targetSize}, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 2);
    auto inputLengths = IntArrayDesc(std::vector<int64_t>(batch, 5));
    auto targetLengths = IntArrayDesc(lengths);
    auto loss = TensorDesc(batched ? std::vector<int64_t>{batch} : std::vector<int64_t>{}, ACL_FLOAT, ACL_FORMAT_ND);
    auto alpha = TensorDesc({batch, 5, (2 * maxLength + 1 + 7) / 8 * 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCtcLoss, INPUT(logProbs, targets, inputLengths, targetLengths, 0, false),
                        OUTPUT(loss, alpha));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// 单元素一维 targets：sum == 1 == targets.GetDim(0)，此前只有 2D {1,1} 控制用例。
TEST_F(l2_ctc_loss_lengths_test, valid_single_element_concatenated_targets) { ExpectValidConcatenated(1, {1}, false); }

// 更长的一维 targets（含 0 长度、非均匀长度）：sum == targets.GetDim(0)。
TEST_F(l2_ctc_loss_lengths_test, valid_longer_concatenated_targets)
{
    ExpectValidConcatenated(4, {4}, false);
    ExpectValidConcatenated(6, {1, 2, 0, 3}, true);
    ExpectValidConcatenated(3, {0, 0, 3}, true);
}

// 求和超出 int32 但仍在 int64 范围内的正向用例：2^31 已经超出 int32，只有按 64 位累加
// 才能与 targets.GetDim(0) 相等；若在 32 位域里求和会退化为负值并被误判为 shape 不匹配。
TEST_F(l2_ctc_loss_lengths_test, valid_concatenated_targets_sum_above_int32)
{
    const int64_t half = int64_t{1} << 30;
    ExpectValidConcatenated(2 * half, {half, half}, true);
}
