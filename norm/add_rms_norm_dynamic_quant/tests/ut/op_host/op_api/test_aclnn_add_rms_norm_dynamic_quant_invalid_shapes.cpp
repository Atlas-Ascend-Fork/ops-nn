/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_add_rms_norm_dynamic_quant.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
struct InvalidDynamicQuantShape {
    const char* name;
    std::vector<int64_t> x1;
    std::vector<int64_t> x2;
    std::vector<int64_t> gamma;
    std::vector<int64_t> smooth1;
    std::vector<int64_t> smooth2;
};

class AddRmsNormDynamicQuantInvalidShape : public testing::TestWithParam<InvalidDynamicQuantShape> {};

TEST_P(AddRmsNormDynamicQuantInvalidShape, RejectsInvalidInput)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const auto& param = GetParam();
    auto x1 = TensorDesc(param.x1, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(param.x2, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc(param.gamma, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc(param.smooth1, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc(param.smooth2, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(param.x1, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(param.x1, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(param.x1, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

INSTANTIATE_TEST_SUITE_P(
    ErrorReporting, AddRmsNormDynamicQuantInvalidShape,
    testing::Values(InvalidDynamicQuantShape{"X2ShapeMismatch", {2, 8}, {3, 8}, {8}, {8}, {8}},
                    InvalidDynamicQuantShape{"RankBelowMinimum", {8}, {8}, {8}, {8}, {8}},
                    InvalidDynamicQuantShape{
                        "RankAboveMaximum", {1, 1, 1, 1, 1, 1, 1, 2, 8}, {1, 1, 1, 1, 1, 1, 1, 2, 8}, {8}, {8}, {8}},
                    InvalidDynamicQuantShape{"GammaRankMismatch", {2, 8}, {2, 8}, {1, 8}, {8}, {8}},
                    InvalidDynamicQuantShape{"GammaShapeMismatch", {2, 8}, {2, 8}, {9}, {8}, {8}},
                    InvalidDynamicQuantShape{"Smooth1ShapeMismatch", {2, 8}, {2, 8}, {8}, {9}, {8}},
                    InvalidDynamicQuantShape{"Smooth2ShapeMismatch", {2, 8}, {2, 8}, {8}, {8}, {9}}),
    [](const testing::TestParamInfo<InvalidDynamicQuantShape>& info) { return info.param.name; });

enum class ReshapedOutput { Y1, Y2, X };
class AddRmsNormDynamicQuantOutputShape : public testing::TestWithParam<ReshapedOutput> {};

TEST_P(AddRmsNormDynamicQuantOutputShape, RejectsTransposedShapeWithSameElementCount)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> inputShape{2, 8};
    const std::vector<int64_t> reshaped{8, 2};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(GetParam() == ReshapedOutput::Y1 ? reshaped : inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(GetParam() == ReshapedOutput::Y2 ? reshaped : inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(GetParam() == ReshapedOutput::X ? reshaped : inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

INSTANTIATE_TEST_SUITE_P(ErrorReporting, AddRmsNormDynamicQuantOutputShape,
                         testing::Values(ReshapedOutput::Y1, ReshapedOutput::Y2, ReshapedOutput::X));

class AddRmsNormDynamicQuantEmptyOutputShape : public testing::TestWithParam<ReshapedOutput> {};

// 空输入走早退路径前仍须校验活动输出形状，错误形状返回561002
TEST_P(AddRmsNormDynamicQuantEmptyOutputShape, RejectsMismatchedShapeBeforeEmptyEarlyReturn)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> emptyShape{0, 8};
    const std::vector<int64_t> mismatched{1, 8};
    auto x1 = TensorDesc(emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(GetParam() == ReshapedOutput::Y1 ? mismatched : emptyShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(GetParam() == ReshapedOutput::Y2 ? mismatched : emptyShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(GetParam() == ReshapedOutput::X ? mismatched : emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

INSTANTIATE_TEST_SUITE_P(ErrorReporting, AddRmsNormDynamicQuantEmptyOutputShape,
                         testing::Values(ReshapedOutput::Y1, ReshapedOutput::Y2, ReshapedOutput::X));

// 合法空输入保持早退成功，workspace为0
TEST(AddRmsNormDynamicQuantEmptyOutputShape, AcceptsMatchingEmptyOutputs)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> emptyShape{0, 8};
    auto x1 = TensorDesc(emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(emptyShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(emptyShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(emptyShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 99;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// 输出形状校验仅在 RegBase（Ascend 950）场景生效：非 RegBase 平台不受本次校验影响，
// 同样的错误输出形状不得由该首段校验返回 561002。
TEST_P(AddRmsNormDynamicQuantOutputShape, SkipsOutputShapeCheckOnNonRegbase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    const std::vector<int64_t> inputShape{2, 8};
    const std::vector<int64_t> reshaped{8, 2};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(GetParam() == ReshapedOutput::Y1 ? reshaped : inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(GetParam() == ReshapedOutput::Y2 ? reshaped : inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(GetParam() == ReshapedOutput::X ? reshaped : inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_NE(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}
} // namespace

// 有效输出 scale 的元素数须等于 x1 除末维外各维乘积：小于行数时首段必须返回
// 561002（资料 :308 的 shape 约束码），而不是放行到执行段越界写（issue #11799）。
TEST(AddRmsNormDynamicQuantScaleShape, RejectsScaleSmallerThanRows)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

// 声明元素数大于行数时同样拒绝，校验口径为元素数相等而非仅防“过小”。
TEST(AddRmsNormDynamicQuantScaleShape, RejectsScaleLargerThanRows)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

// 非 RegBase（A3）同样在首段拒绝 scale 小于行数，错误码与 RegBase 一致为 561002。
TEST(AddRmsNormDynamicQuantScaleShape, RejectsScaleSmallerThanRowsOnNonRegbase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910_93);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

// 双路启用时 scale2Out 为有效输出，元素数小于行数同样在首段返回 561002。
TEST(AddRmsNormDynamicQuantScaleShape, RejectsScale2SmallerThanRowsWhenSecondPathEnabled)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_TILING_ERROR);
}

// RegBase 仅接受既有三种合法 scale 输出 shape：1D 展平、x1 去掉末维、同秩末维为 1。
TEST(AddRmsNormDynamicQuantScaleShape, AcceptsSameElementCountScaleShapes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto expectAccepted = [](const std::vector<int64_t>& inputShape, const std::vector<int64_t>& scaleShape) {
        auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto gamma = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto smooth1 = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto smooth2 = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
        auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
        auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto scale1 = TensorDesc(scaleShape, ACL_FLOAT, ACL_FORMAT_ND);
        auto scale2 = TensorDesc(scaleShape, ACL_FLOAT, ACL_FORMAT_ND);
        double epsilon = 1e-5;
        auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                            OUTPUT(y1, y2, xOut, scale1, scale2));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    };
    expectAccepted({4, 8}, {4});
    expectAccepted({4, 8}, {4, 1});
    expectAccepted({2, 3, 4}, {2, 3});
    expectAccepted({2, 3, 4}, {6});
    expectAccepted({2, 3, 4}, {2, 3, 1});
}

// 非 RegBase 的首段仅做元素数兜底，不收紧既有非标准同元素数 reshape 视图。
TEST(AddRmsNormDynamicQuantScaleShape, AcceptsNonStandardEqualCountScaleShapesOnNonRegbase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910_93);
    auto expectAccepted = [](const std::vector<int64_t>& inputShape, const std::vector<int64_t>& scaleShape) {
        auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto gamma = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto smooth1 = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto smooth2 = TensorDesc({inputShape.back()}, ACL_BF16, ACL_FORMAT_ND);
        auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
        auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
        auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto scale1 = TensorDesc(scaleShape, ACL_FLOAT, ACL_FORMAT_ND);
        auto scale2 = TensorDesc(scaleShape, ACL_FLOAT, ACL_FORMAT_ND);
        double epsilon = 1e-5;
        auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                            OUTPUT(y1, y2, xOut, scale1, scale2));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    };
    expectAccepted({4, 8}, {2, 2});
    expectAccepted({2, 3, 4}, {1, 6});
}

// 非 RegBase 首段对双路 scale 只做元素数兜底；RegBase 仍受既有 shape 约束。
TEST(AddRmsNormDynamicQuantScaleShape, AcceptsDifferentScaleShapesWithSameElementCountOnNonRegbase)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910_93);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// 单路多行（不传 smoothScale2Optional）：scale2Out 为无效输出，不校验其形状，也不执行
// scale2 的 ViewCopy；传占位 [1] 或任意形状都不得在首段或执行段失败（issue #11799 检视意见）。
TEST(AddRmsNormDynamicQuantScaleShape, AcceptsSinglePathMultiRowWithDummyScale2)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto expectAccepted = [](bool withSmooth1, const std::vector<int64_t>& scale2Shape) {
        const std::vector<int64_t> inputShape{4, 8};
        auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
        auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
        auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
        auto y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
        auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
        auto scale1 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto scale2 = TensorDesc(scale2Shape, ACL_FLOAT, ACL_FORMAT_ND);
        aclTensor* smooth1Ptr = withSmooth1 ? smooth1.ToAclTypeRawPtr() : nullptr;
        double epsilon = 1e-5;
        auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1Ptr, (aclTensor*)nullptr, epsilon),
                            OUTPUT(y1, y2, xOut, scale1, scale2));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    };
    expectAccepted(false, {1});
    expectAccepted(false, {4});
    expectAccepted(true, {1});
    expectAccepted(true, {4});
}

// x1 尾轴为 0（空张量）：scale shape 校验跳过除零；进入空 tensor 早退并返回成功。
TEST(AddRmsNormDynamicQuantScaleShape, AcceptsEmptyNormAxisWithoutScaleShapeCheck)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> inputShape{2, 0};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({0}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({1}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant,
                        INPUT(x1, x2, gamma, (aclTensor*)nullptr, (aclTensor*)nullptr, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 99;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// A3 非 RegBase 仅支持 INT8 出参；FP8 输出应在首段返回 161002，而不是执行段 561000。
TEST(AddRmsNormDynamicQuantScaleShape, RejectsFp8OutputOnA3)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910_93);
    const std::vector<int64_t> inputShape{4, 8};
    auto x1 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto x2 = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto gamma = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth1 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto smooth2 = TensorDesc({8}, ACL_BF16, ACL_FORMAT_ND);
    auto y1 = TensorDesc(inputShape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto y2 = TensorDesc(inputShape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto xOut = TensorDesc(inputShape, ACL_BF16, ACL_FORMAT_ND);
    auto scale1 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale2 = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    double epsilon = 1e-5;
    auto ut = OP_API_UT(aclnnAddRmsNormDynamicQuant, INPUT(x1, x2, gamma, smooth1, smooth2, epsilon),
                        OUTPUT(y1, y2, xOut, scale1, scale2));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
