/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lrn_grad_tiling.cpp
 * \brief UT cases for the tiling of the LRNGrad operator
 *
 * Covers attribute validity, the same-shape and rank-4 checks, tiling data filling, tiling key selection by
 * RadiusCap bucket, block dim computation and the int64 overflow guards including their boundary values. The
 * tiling data layout is the field twin of LRNGradTiling in op_host/arch35/lrn_grad_tiling.h.
 */
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "securec.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
// Layout twin header of LRNGradTiling (independent of PyPTO codegen, same UT approach as norm/lrn)
#include "../../../../op_host/arch35/lrn_grad_tiling.h"

using namespace std;
using namespace ge;

namespace {
// Matches the empty compile info in op_host/arch35/lrn_grad_tiling.cpp (this operator has no static tiling info)
struct LRNGradCompileInfo {};

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

constexpr int64_t CORE_NUM = 20;
constexpr int64_t UB_SIZE = 262144;
constexpr size_t TILING_DATA_SIZE = 4096;
// Keep in sync with op_host/arch35/lrn_grad_tiling.cpp and op_kernel/lrn_grad.py
constexpr int64_t CHANNEL_BLOCK = 16;
constexpr int64_t VL = 64;
// Same as MAX_RADIUS in op_host/arch35/lrn_grad_tiling.cpp (the largest depth_radius supported by the kernel)
constexpr int64_t MAX_RADIUS = 48;

struct LRNGradCaseResult {
    bool succeeded = false;
    TilingInfo info;
    LRNGradTiling tiling{}; // zero-initialized so no uninitialized memory is read when the copy does not happen
};

LRNGradCaseResult RunLRNGradCase(const vector<int64_t>& gradsShape, const vector<int64_t>& xShape,
                                 const vector<int64_t>& yShape, ge::DataType dtype, int64_t depthRadius, float bias,
                                 float alpha, float beta)
{
    const gert::StorageShape gradsS = MakeShape(gradsShape);
    const gert::StorageShape xS = MakeShape(xShape);
    const gert::StorageShape yS = MakeShape(yShape);
    vector<gert::TilingContextPara::TensorDescription> inputs = {
        {gradsS, dtype, ge::FORMAT_NCHW},
        {xS, dtype, ge::FORMAT_NCHW},
        {yS, dtype, ge::FORMAT_NCHW},
    };
    vector<gert::TilingContextPara::TensorDescription> outputs = {
        {gradsS, dtype, ge::FORMAT_NCHW},
    };
    vector<gert::TilingContextPara::OpAttr> attrs = {
        {"depth_radius", Ops::NN::AnyValue::CreateFrom<int64_t>(depthRadius)},
        {"bias", Ops::NN::AnyValue::CreateFrom<float>(bias)},
        {"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
        {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
    };
    LRNGradCompileInfo compileInfo;
    gert::TilingContextPara para("LRNGrad", inputs, outputs, attrs, &compileInfo, CORE_NUM, UB_SIZE, TILING_DATA_SIZE);
    LRNGradCaseResult result;
    result.succeeded = ExecuteTiling(para, result.info);
    if (result.succeeded) {
        if (result.info.tilingDataSize == sizeof(result.tiling)) {
            const errno_t ret = memcpy_s(&result.tiling, sizeof(result.tiling), result.info.tilingData.get(),
                                         sizeof(result.tiling));
            if (ret != EOK) {
                result.succeeded = false;
            }
        } else {
            // Registered length differs from the twin header (host/kernel layout drift): fail the case instead of
            // reading uninitialized tiling data
            result.succeeded = false;
        }
    }
    return result;
}

int64_t ExpectedTotalTasks(const vector<int64_t>& shape)
{
    const int64_t n = shape[0];
    const int64_t c = shape[1];
    const int64_t hw = shape[2] * shape[3];
    const int64_t cBlocks = (c + CHANNEL_BLOCK - 1) / CHANNEL_BLOCK;
    const int64_t wBlocks = (hw + VL - 1) / VL;
    return n * cBlocks * wBlocks;
}
} // namespace

class LRNGradTilingTest : public testing::Test {
public:
    static void SetUpTestCase() { cout << "LRNGradTilingTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "LRNGradTilingTest TearDown" << endl; }
};

TEST_F(LRNGradTilingTest, alexnet_norm2_fp32)
{
    auto result = RunLRNGradCase({1, 256, 13, 13}, {1, 256, 13, 13}, {1, 256, 13, 13}, ge::DT_FLOAT, 2, 2.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.nTotal, 1);
    EXPECT_EQ(result.tiling.channels, 256);
    EXPECT_EQ(result.tiling.hw, 169);
    EXPECT_EQ(result.tiling.radius, 2);
    EXPECT_FLOAT_EQ(result.tiling.bias, 2.0F);
    EXPECT_FLOAT_EQ(result.tiling.alpha, 1e-4F);
    EXPECT_FLOAT_EQ(result.tiling.beta, 0.75F);
    EXPECT_FLOAT_EQ(result.tiling.negTwoAb, -1.5e-4F); // -2*alpha*beta
    EXPECT_EQ(result.info.tilingDataSize, sizeof(LRNGradTiling));
    EXPECT_EQ(result.info.tilingKey, 1); // index of 2 in the RadiusCap candidates {0,2,4,8,16,32,48}
    EXPECT_EQ(result.info.workspaceSizes, (std::vector<int64_t>{0}));
}

TEST_F(LRNGradTilingTest, alexnet_norm1_fp16)
{
    auto result = RunLRNGradCase({2, 96, 27, 27}, {2, 96, 27, 27}, {2, 96, 27, 27}, ge::DT_FLOAT16, 2, 2.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.nTotal, 2);
    EXPECT_EQ(result.tiling.channels, 96);
    EXPECT_EQ(result.tiling.hw, 729);
    EXPECT_EQ(result.tiling.radius, 2);
    EXPECT_EQ(result.info.tilingKey, 1);
}

TEST_F(LRNGradTilingTest, block_dim_clamped_to_tasks)
{
    // totalTasks = 1 * ceil(64/16) * ceil(3136/64) = 4 * 49 = 196 > CORE_NUM(20)
    auto result = RunLRNGradCase({1, 64, 56, 56}, {1, 64, 56, 56}, {1, 64, 56, 56}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.info.blockNum, CORE_NUM);
}

TEST_F(LRNGradTilingTest, block_dim_clamped_to_cores)
{
    // totalTasks = 1 * 1 * 1 = 1 < CORE_NUM
    auto result = RunLRNGradCase({1, 7, 1, 5}, {1, 7, 1, 5}, {1, 7, 1, 5}, ge::DT_FLOAT, 2, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.info.blockNum, ExpectedTotalTasks({1, 7, 1, 5}));
}

TEST_F(LRNGradTilingTest, empty_batch_single_block)
{
    auto result = RunLRNGradCase({0, 64, 56, 56}, {0, 64, 56, 56}, {0, 64, 56, 56}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.nTotal, 0);
    EXPECT_EQ(result.info.blockNum, 1);
}

TEST_F(LRNGradTilingTest, radius_bucket_selection)
{
    auto r0 = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 0, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r0.succeeded);
    EXPECT_EQ(r0.info.tilingKey, 0);

    auto r3 = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 3, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r3.succeeded);
    EXPECT_EQ(r3.info.tilingKey, 2);

    auto r48 = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 48, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r48.succeeded);
    EXPECT_EQ(r48.info.tilingKey, 6);
}

TEST_F(LRNGradTilingTest, shape_mismatch_rejected)
{
    auto result = RunLRNGradCase({1, 96, 27, 27}, {1, 96, 27, 26}, {1, 96, 27, 27}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    EXPECT_FALSE(result.succeeded);
}

TEST_F(LRNGradTilingTest, rank_mismatch_rejected)
{
    auto result = RunLRNGradCase({96, 27, 27}, {96, 27, 27}, {96, 27, 27}, ge::DT_FLOAT, 2, 1.0F, 1e-4F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

TEST_F(LRNGradTilingTest, radius_over_max_rejected)
{
    auto result = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 49, 1.0F, 1e-4F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

TEST_F(LRNGradTilingTest, non_positive_bias_rejected)
{
    EXPECT_FALSE(
        RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 0.0F, 1e-4F, 0.75F).succeeded);
}

TEST_F(LRNGradTilingTest, non_positive_alpha_rejected)
{
    EXPECT_FALSE(
        RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, -1e-4F, 0.75F).succeeded);
}

// beta is only required to be finite, consistent with the CANN built-in LRNGrad
TEST_F(LRNGradTilingTest, non_positive_beta_accepted)
{
    auto zero = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, 1e-4F, 0.0F);
    ASSERT_TRUE(zero.succeeded);
    EXPECT_FLOAT_EQ(zero.tiling.beta, 0.0F);
    EXPECT_FLOAT_EQ(zero.tiling.negTwoAb, 0.0F);
    auto negative = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, 1e-4F, -0.75F);
    ASSERT_TRUE(negative.succeeded);
    EXPECT_FLOAT_EQ(negative.tiling.beta, -0.75F);
    EXPECT_FLOAT_EQ(negative.tiling.negTwoAb, 1.5e-4F);
}

TEST_F(LRNGradTilingTest, negative_dims_rejected)
{
    // When H and W are both negative H*W > 0, so each dim must be rejected on its own
    LRNGradCaseResult bothNegative = RunLRNGradCase({2, -3, -4, 5}, {2, -3, -4, 5}, {2, -3, -4, 5}, ge::DT_FLOAT, 1,
                                                    1.0F, 1.0F, 0.75F);
    EXPECT_FALSE(bothNegative.succeeded);
    LRNGradCaseResult negativeC = RunLRNGradCase({2, -3, 4, 5}, {2, -3, 4, 5}, {2, -3, 4, 5}, ge::DT_FLOAT, 1, 1.0F,
                                                 1.0F, 0.75F);
    EXPECT_FALSE(negativeC.succeeded);
    LRNGradCaseResult unknownDim = RunLRNGradCase({-1, 3, 4, 5}, {-1, 3, 4, 5}, {-1, 3, 4, 5}, ge::DT_FLOAT, 1, 1.0F,
                                                  1.0F, 0.75F);
    EXPECT_FALSE(unknownDim.succeeded);
}

// Any zero dim makes the tensor empty: tiling succeeds and the single idle block writes nothing
TEST_F(LRNGradTilingTest, zero_dim_accepted)
{
    LRNGradCaseResult zeroC = RunLRNGradCase({2, 0, 4, 5}, {2, 0, 4, 5}, {2, 0, 4, 5}, ge::DT_FLOAT, 1, 1.0F, 1.0F,
                                             0.75F);
    ASSERT_TRUE(zeroC.succeeded);
    EXPECT_EQ(zeroC.tiling.channels, 0);
    EXPECT_EQ(zeroC.info.blockNum, 1);
    LRNGradCaseResult zeroH = RunLRNGradCase({2, 3, 0, 5}, {2, 3, 0, 5}, {2, 3, 0, 5}, ge::DT_FLOAT, 1, 1.0F, 1.0F,
                                             0.75F);
    ASSERT_TRUE(zeroH.succeeded);
    EXPECT_EQ(zeroH.tiling.hw, 0);
    EXPECT_EQ(zeroH.info.blockNum, 1);
    LRNGradCaseResult zeroW = RunLRNGradCase({2, 3, 4, 0}, {2, 3, 4, 0}, {2, 3, 4, 0}, ge::DT_FLOAT, 1, 1.0F, 1.0F,
                                             0.75F);
    ASSERT_TRUE(zeroW.succeeded);
    EXPECT_EQ(zeroW.tiling.hw, 0);
    EXPECT_EQ(zeroW.info.blockNum, 1);
}

TEST_F(LRNGradTilingTest, hw_mul_overflow_rejected)
{
    // H * W = 2^32 * 2^32 wraps around to 0
    const int64_t bigDim = static_cast<int64_t>(1) << 32;
    LRNGradCaseResult result = RunLRNGradCase({1, 1, bigDim, bigDim}, {1, 1, bigDim, bigDim}, {1, 1, bigDim, bigDim},
                                              ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

TEST_F(LRNGradTilingTest, total_elements_mul_overflow_rejected)
{
    // No single multiplication overflows, but N * C * H * W exceeds int64_t
    const int64_t bigDim = static_cast<int64_t>(1) << 31;
    LRNGradCaseResult result = RunLRNGradCase({bigDim, bigDim, bigDim, 2}, {bigDim, bigDim, bigDim, 2},
                                              {bigDim, bigDim, bigDim, 2}, ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

TEST_F(LRNGradTilingTest, large_but_valid_shape_accepted)
{
    // The guard only rejects overflow: N * C * H * W = 2^62 is valid
    const int64_t bigDim = static_cast<int64_t>(1) << 31;
    LRNGradCaseResult result = RunLRNGradCase({bigDim, bigDim, 1, 1}, {bigDim, bigDim, 1, 1}, {bigDim, bigDim, 1, 1},
                                              ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.nTotal, bigDim);
    EXPECT_EQ(result.tiling.channels, bigDim);
    EXPECT_EQ(result.tiling.hw, 1);
    EXPECT_EQ(result.info.blockNum, CORE_NUM);
}

// The bound reserves the ceil headroom (CHANNEL_BLOCK - 1) plus 2*MAX_RADIUS for the kernel-side channel index
// additions; C at the bound passes and anything larger by 1 is rejected
TEST_F(LRNGradTilingTest, ceil_add_boundary_of_channels)
{
    const int64_t maxSafeChannels = INT64_MAX - (CHANNEL_BLOCK - 1 + 2 * MAX_RADIUS);
    LRNGradCaseResult accepted = RunLRNGradCase({1, maxSafeChannels, 1, 1}, {1, maxSafeChannels, 1, 1},
                                                {1, maxSafeChannels, 1, 1}, ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    ASSERT_TRUE(accepted.succeeded);
    EXPECT_EQ(accepted.tiling.channels, maxSafeChannels);
    EXPECT_EQ(accepted.info.blockNum, CORE_NUM);

    LRNGradCaseResult rejected = RunLRNGradCase({1, maxSafeChannels + 1, 1, 1}, {1, maxSafeChannels + 1, 1, 1},
                                                {1, maxSafeChannels + 1, 1, 1}, ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    EXPECT_FALSE(rejected.succeeded);
}

TEST_F(LRNGradTilingTest, ceil_add_boundary_of_hw)
{
    const int64_t maxSafeHw = INT64_MAX - (VL - 1);
    LRNGradCaseResult accepted = RunLRNGradCase({1, 1, 1, maxSafeHw}, {1, 1, 1, maxSafeHw}, {1, 1, 1, maxSafeHw},
                                                ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    ASSERT_TRUE(accepted.succeeded);
    EXPECT_EQ(accepted.tiling.hw, maxSafeHw);
    EXPECT_EQ(accepted.info.blockNum, CORE_NUM);

    LRNGradCaseResult rejected = RunLRNGradCase({1, 1, 1, maxSafeHw + 1}, {1, 1, 1, maxSafeHw + 1},
                                                {1, 1, 1, maxSafeHw + 1}, ge::DT_FLOAT, 1, 1.0F, 1.0F, 0.75F);
    EXPECT_FALSE(rejected.succeeded);
}

TEST_F(LRNGradTilingTest, non_finite_attrs_rejected)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, nan, 1.0F, 0.75F).succeeded);
    EXPECT_FALSE(RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, inf, 0.75F).succeeded);
    EXPECT_FALSE(RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, 1.0F, -inf).succeeded);
}

// 2*alpha*beta out of the float range is narrowed to -Inf by the host and accepted, not rejected
TEST_F(LRNGradTilingTest, neg_two_ab_overflow_propagates_as_inf)
{
    LRNGradCaseResult result = RunLRNGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, 1.0e20F,
                                              1.0e20F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_TRUE(std::isinf(result.tiling.negTwoAb));
    EXPECT_LT(result.tiling.negTwoAb, 0.0F);
}
