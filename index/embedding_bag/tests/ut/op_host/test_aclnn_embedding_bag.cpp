/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_embedding_bag.cpp
 * \brief
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_embedding_bag.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

class l2_embedding_bag_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "embedding_bag_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "embedding_bag_test TearDown" << endl; }
};

TEST_F(l2_embedding_bag_test, case_0)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 1;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, case_1)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 4});
    bool scaleGradByFreq = false;
    int64_t mode = 2;
    bool sparse = false;
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              (aclTensor*)nullptr, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, case_2)
{
    auto tensorWeightDesc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 0, 1});
    auto tensorOffsetsDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{0, 2});
    bool scaleGradByFreq = false;
    int64_t mode = 0;
    bool sparse = false;
    auto tensorperSampleWeightsDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    bool includeLastOffset = false;
    int64_t paddingIdx = -1;
    auto tensorOutputDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorOffset2BagDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto tensorBagSizeDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto tensorMaxIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5);
    auto ut = OP_API_UT(aclnnEmbeddingBag,
                        INPUT(tensorWeightDesc, tensorIndicesDesc, tensorOffsetsDesc, scaleGradByFreq, mode, sparse,
                              tensorperSampleWeightsDesc, includeLastOffset, paddingIdx),
                        OUTPUT(tensorOutputDesc, tensorOffset2BagDesc, tensorBagSizeDesc, tensorMaxIndicesDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_embedding_bag_test, empty_indices_supported_on_a2_a3)
{
    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SocVersionManager manager(soc);
        for (int64_t mode : {0, 1, 2}) {
            for (bool last : {false, true}) {
                auto weight = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);
                auto indices = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
                auto offsets = TensorDesc({last ? 3 : 2}, ACL_INT32, ACL_FORMAT_ND);
                auto output = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
                auto offset2bag = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
                auto bagSize = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
                auto maxIndices = TensorDesc(mode == 2 ? vector<int64_t>{2, 3} : vector<int64_t>{2}, ACL_INT32,
                                             ACL_FORMAT_ND);
                auto ut = OP_API_UT(
                    aclnnEmbeddingBag,
                    INPUT(weight, indices, offsets, false, mode, false, (aclTensor*)nullptr, last, int64_t{-1}),
                    OUTPUT(output, offset2bag, bagSize, maxIndices));
                uint64_t workspaceSize = 0;
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            }
        }
    }
}

TEST_F(l2_embedding_bag_test, empty_optional_weights_supported_for_sum)
{
    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SocVersionManager manager(soc);
        auto weight = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);
        auto indices = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
        auto offsets = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
        auto sampleWeights = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
        auto output = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
        auto offset2bag = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
        auto bagSize = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
        auto maxIndices = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnEmbeddingBag,
            INPUT(weight, indices, offsets, false, int64_t{0}, false, sampleWeights, false, int64_t{-1}),
            OUTPUT(output, offset2bag, bagSize, maxIndices));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_embedding_bag_test, a5_rejects_empty_inputs_with_nonempty_outputs)
{
    SocVersionManager manager(SocVersion::ASCEND950);
    for (int emptyInput = 0; emptyInput < 4; ++emptyInput) {
        for (int64_t mode : {0, 1, 2}) {
            for (bool last : {false, true}) {
                if (emptyInput == 3 && last) {
                    continue;
                }
                SCOPED_TRACE(emptyInput);
                const int64_t dim = emptyInput == 1 ? 0 : 3;
                const int64_t indicesCount = emptyInput == 2 ? 0 : 4;
                const int64_t offsetsCount = emptyInput == 3 ? 0 : last ? 3 : 2;
                const int64_t bags = offsetsCount - static_cast<int64_t>(last);
                auto weight = TensorDesc({emptyInput == 0 ? 0 : 4, dim}, ACL_FLOAT, ACL_FORMAT_ND);
                auto indices = TensorDesc({indicesCount}, ACL_INT32, ACL_FORMAT_ND);
                auto offsets = TensorDesc({offsetsCount}, ACL_INT32, ACL_FORMAT_ND);
                auto output = TensorDesc({bags, dim}, ACL_FLOAT, ACL_FORMAT_ND);
                auto offset2bag = TensorDesc({indicesCount}, ACL_INT32, ACL_FORMAT_ND);
                auto bagSize = TensorDesc({offsetsCount}, ACL_INT32, ACL_FORMAT_ND);
                auto maxIndices = TensorDesc(mode == 2 ? vector<int64_t>{bags, dim} : vector<int64_t>{0}, ACL_INT32,
                                             ACL_FORMAT_ND);
                auto ut = OP_API_UT(
                    aclnnEmbeddingBag,
                    INPUT(weight, indices, offsets, false, mode, false, (aclTensor*)nullptr, last, int64_t{-1}),
                    OUTPUT(output, offset2bag, bagSize, maxIndices));
                uint64_t workspaceSize = 123;
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
            }
        }
    }
}

// Validate the A5 contract without changing earlier architectures.
class l2_embedding_bag_contract_test : public testing::TestWithParam<int64_t> {
protected:
    int64_t Mode() const { return GetParam(); }

    std::vector<int64_t> MaxIndicesShape(int64_t numBags, int64_t embeddingDim) const
    {
        if (Mode() == 2) {
            return {numBags, embeddingDim};
        }
        return {0};
    }

    aclnnStatus GetWorkspaceSize(const std::vector<int64_t>& weightShape, int64_t numIndices, int64_t numOffsets,
                                 bool includeLastOffset, const std::vector<int64_t>& maxIndicesShape,
                                 uint64_t* workspaceSize)
    {
        NpuArchManager platform(NpuArch::DAV_3510);
        int64_t numBags = numOffsets - (includeLastOffset ? 1 : 0);
        auto weight = TensorDesc(weightShape, ACL_FLOAT, ACL_FORMAT_ND);
        auto indices = TensorDesc({numIndices}, ACL_INT32, ACL_FORMAT_ND);
        auto offsets = TensorDesc({numOffsets}, ACL_INT32, ACL_FORMAT_ND);
        auto output = TensorDesc({numBags, weightShape[1]}, ACL_FLOAT, ACL_FORMAT_ND);
        auto offset2bag = TensorDesc({numIndices}, ACL_INT32, ACL_FORMAT_ND);
        auto bagSize = TensorDesc({numOffsets}, ACL_INT32, ACL_FORMAT_ND);
        auto maxIndices = TensorDesc(maxIndicesShape, ACL_INT32, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnEmbeddingBag,
            INPUT(weight, indices, offsets, false, Mode(), false, (aclTensor*)nullptr, includeLastOffset, -1),
            OUTPUT(output, offset2bag, bagSize, maxIndices));
        return ut.TestGetWorkspaceSize(workspaceSize);
    }
};

TEST_P(l2_embedding_bag_contract_test, valid_output_shapes)
{
    for (bool includeLastOffset : {false, true}) {
        uint64_t workspaceSize = 0;
        EXPECT_EQ(GetWorkspaceSize({10, 4}, 2, 2 + includeLastOffset, includeLastOffset, MaxIndicesShape(2, 4),
                                   &workspaceSize),
                  ACLNN_SUCCESS);
    }
}

TEST_P(l2_embedding_bag_contract_test, rejects_invalid_max_indices_shape)
{
    for (bool includeLastOffset : {false, true}) {
        uint64_t workspaceSize = 0;
        std::vector<int64_t> invalidShape = Mode() == 2 ? std::vector<int64_t>{2} : std::vector<int64_t>{1};
        EXPECT_EQ(GetWorkspaceSize({10, 4}, 2, 2 + includeLastOffset, includeLastOffset, invalidShape, &workspaceSize),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_embedding_bag_contract_test, a5_rejects_empty_indices_with_nonempty_output)
{
    for (bool includeLastOffset : {false, true}) {
        uint64_t workspaceSize = 0;
        EXPECT_EQ(GetWorkspaceSize({10, 4}, 0, 2 + includeLastOffset, includeLastOffset, MaxIndicesShape(2, 4),
                                   &workspaceSize),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(l2_embedding_bag_contract_test, rejects_empty_weight_with_nonempty_output)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceSize({0, 4}, 2, 2, false, MaxIndicesShape(2, 4), &workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(l2_embedding_bag_contract_test, rejects_empty_output_with_nonempty_auxiliary_outputs)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceSize({10, 0}, 2, 2, false, MaxIndicesShape(2, 0), &workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(l2_embedding_bag_contract_test, rejects_empty_offsets_with_nonempty_offset2bag)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceSize({10, 4}, 2, 0, false, MaxIndicesShape(0, 4), &workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(l2_embedding_bag_contract_test, all_outputs_empty)
{
    uint64_t workspaceSize = 123;
    EXPECT_EQ(GetWorkspaceSize({10, 4}, 0, 0, false, MaxIndicesShape(0, 4), &workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0);
}

TEST_P(l2_embedding_bag_contract_test, offsets_is_required_for_1d_indices)
{
    NpuArchManager platform(NpuArch::DAV_3510);
    auto weight = TensorDesc({10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indices = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto output = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto offset2bag = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto bagSize = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto maxIndices = TensorDesc(MaxIndicesShape(1, 4), ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnEmbeddingBag,
        INPUT(weight, indices, (aclTensor*)nullptr, false, Mode(), false, (aclTensor*)nullptr, false, -1),
        OUTPUT(output, offset2bag, bagSize, maxIndices));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

INSTANTIATE_TEST_SUITE_P(a5_modes, l2_embedding_bag_contract_test, testing::Values(int64_t{0}, int64_t{1}, int64_t{2}));

TEST_F(l2_embedding_bag_test, regbase_non_max_rejects_empty_max_indices_with_wrong_rank)
{
    NpuArchManager platform(NpuArch::DAV_3510);
    for (int64_t mode : {0, 1}) {
        for (const auto& shape : {std::vector<int64_t>{0, 1}, std::vector<int64_t>{1, 0}}) {
            auto weight = TensorDesc({10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
            auto indices = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
            auto offsets = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
            auto output = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
            auto offset2bag = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
            auto bagSize = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
            auto maxIndices = TensorDesc(shape, ACL_INT32, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnEmbeddingBag,
                                INPUT(weight, indices, offsets, false, mode, false, (aclTensor*)nullptr, false, -1),
                                OUTPUT(output, offset2bag, bagSize, maxIndices));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_P(l2_embedding_bag_contract_test, optional_offsets_for_2d_indices)
{
    NpuArchManager platform(NpuArch::DAV_3510);
    for (auto dtype : {ACL_INT32, ACL_INT64}) {
        for (bool includeLastOffset : {false, true}) {
            auto weight = TensorDesc({10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
            auto indices = TensorDesc({2, 3}, dtype, ACL_FORMAT_ND);
            auto output = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
            auto offset2bag = TensorDesc({6}, dtype, ACL_FORMAT_ND);
            auto bagSize = TensorDesc({2}, dtype, ACL_FORMAT_ND);
            auto maxIndices = TensorDesc(MaxIndicesShape(2, 4), dtype, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnEmbeddingBag,
                                INPUT(weight, indices, (aclTensor*)nullptr, false, Mode(), false, (aclTensor*)nullptr,
                                      includeLastOffset, -1),
                                OUTPUT(output, offset2bag, bagSize, maxIndices));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        }
    }
}

TEST_P(l2_embedding_bag_contract_test, optional_offsets_with_empty_2d_indices)
{
    NpuArchManager platform(NpuArch::DAV_3510);
    for (int64_t numBags : {0, 2}) {
        auto weight = TensorDesc({10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto indices = TensorDesc({numBags, 0}, ACL_INT64, ACL_FORMAT_ND);
        auto output = TensorDesc({numBags, 4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto offset2bag = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
        auto bagSize = TensorDesc({numBags}, ACL_INT64, ACL_FORMAT_ND);
        auto maxIndices = TensorDesc(MaxIndicesShape(numBags, 4), ACL_INT64, ACL_FORMAT_ND);
        auto ut = OP_API_UT(
            aclnnEmbeddingBag,
            INPUT(weight, indices, (aclTensor*)nullptr, false, Mode(), false, (aclTensor*)nullptr, false, -1),
            OUTPUT(output, offset2bag, bagSize, maxIndices));
        uint64_t workspaceSize = 123;
        auto expected = numBags == 0 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
        if (expected == ACLNN_SUCCESS) {
            EXPECT_EQ(workspaceSize, 0);
        }
    }
}

TEST_F(l2_embedding_bag_test, optional_offsets_with_per_sample_weights)
{
    NpuArchManager platform(NpuArch::DAV_3510);
    auto weight = TensorDesc({10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indices = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto perSampleWeights = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto output = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto offset2bag = TensorDesc({6}, ACL_INT32, ACL_FORMAT_ND);
    auto bagSize = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    auto maxIndices = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnEmbeddingBag,
        INPUT(weight, indices, (aclTensor*)nullptr, false, int64_t{0}, false, perSampleWeights, false, -1),
        OUTPUT(output, offset2bag, bagSize, maxIndices));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}
