/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_convolution_extra.cpp
 * \brief aclnnConvolution 分支补测：conv1d(3维输入)的 pad 尺寸分支与特判路径、
 *        conv3d转conv2d(D==1)分支、conv3d转置的权重DHWCN转置、dtype/bias shape校验分支。
 *        与现有 test_aclnn_convolution.cpp 互补，后者只覆盖常规4D/5D组合。
 */

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "../../../op_host/op_api/aclnn_convolution.h"
#include "../../../op_host/op_api/convolution_util.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

namespace {
constexpr int64_t kGroups1 = 1;
constexpr int8_t kCubeMathType = 0; // KEEP_DTYPE
} // namespace

class convolution_extra_test : public testing::Test {
public:
    void SetUp() {}

    void TearDown() {}
};

// conv1d基础路径：3维输入+1维pad(ViewConv1dPad1dAs4d)，bias 1维
TEST_F(convolution_extra_test, conv1d_pad1d_success)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 16};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv1d：2维pad(ViewConv1dPad2dAs4d)
TEST_F(convolution_extra_test, conv1d_pad2d_bias3d_success)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 16};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv1d：pad维度非法(3)走报错分支
TEST_F(convolution_extra_test, conv1d_invalid_pad_size_fail)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 32};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// conv1d特判路径：大stride(stride[1]=64>63)且等于weight的第3维，pad为0，C=1
TEST_F(convolution_extra_test, conv1d_special_stride_case)
{
    vector<int64_t> inp = {1, 1, 256};
    vector<int64_t> weight = {1, 1, 64};
    vector<int64_t> output = {1, 1, 4};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{64});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv3d转conv2d分支：D==1且Kd==1且padD==0
TEST_F(convolution_extra_test, conv3d_to_conv2d_d1_case)
{
    vector<int64_t> inp = {1, 4, 1, 8, 8};
    vector<int64_t> weight = {8, 4, 1, 3, 3};
    vector<int64_t> bias = {8};
    vector<int64_t> output = {1, 8, 1, 6, 6};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv3d转置路径：transposed=true，非退化kernel，走权重DHWCN转置等分支
TEST_F(convolution_extra_test, conv3d_transposed_case)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 7, 7, 7};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dtype校验分支：x与weight dtype不一致
TEST_F(convolution_extra_test, dtype_mismatch_fail)
{
    vector<int64_t> inp = {2, 16, 32, 16};
    vector<int64_t> weight = {16, 16, 3, 3};
    vector<int64_t> output = {2, 16, 32, 8};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_INT8, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// bias shape校验分支：bias尺寸不等于Cout
TEST_F(convolution_extra_test, bias_shape_mismatch_fail)
{
    vector<int64_t> inp = {2, 16, 32, 16};
    vector<int64_t> weight = {16, 16, 3, 3};
    vector<int64_t> bias = {99};
    vector<int64_t> output = {2, 16, 32, 8};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// groups>1的分组卷积：走groups相关校验与L0分支
TEST_F(convolution_extra_test, grouped_conv2d_case)
{
    vector<int64_t> inp = {2, 16, 32, 32};
    vector<int64_t> weight = {16, 8, 3, 3};
    vector<int64_t> output = {2, 16, 32, 32};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, 2),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(convolution_extra_test, conv2d_transpose_vec_fallback_selector)
{
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_BF16, ACL_FLOAT};
    for (auto dataType : dataTypes) {
        auto input = TensorDesc({1, 16, 1, 16}, dataType, ACL_FORMAT_NCHW).ToAclType();
        auto weight = TensorDesc({16, 16, 64, 64}, dataType, ACL_FORMAT_NCHW).ToAclType();
        auto bias = TensorDesc({16}, dataType, ACL_FORMAT_NCHW).ToAclType();
        auto output = TensorDesc({1, 16, 64, 79}, dataType, ACL_FORMAT_NCHW).ToAclType();
        EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), weight.get(), bias.get(),
                                                                               output.get(), 512 * 1024));
        EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), weight.get(), bias.get(),
                                                                                output.get(), 8 * 1024 * 1024));
    }

    auto input = TensorDesc({1, 16, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto output = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), weight.get(), nullptr,
                                                                           output.get(), 512 * 1024));
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(nullptr, weight.get(), nullptr,
                                                                            output.get(), 512 * 1024));
}

TEST_F(convolution_extra_test, conv2d_transpose_vec_fallback_selector_rejects_invalid_input)
{
    auto input = TensorDesc({1, 16, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NHWC).ToAclType();
    auto output = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), weight.get(), nullptr,
                                                                            output.get(), 512 * 1024));

    auto input3d = TensorDesc({1, 16, 16}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto weight3d = TensorDesc({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto output2d = TensorDesc({1, 16, 18}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input3d.get(), weight3d.get(), nullptr,
                                                                            output2d.get(), 512 * 1024));

    auto int8Input = TensorDesc({1, 16, 1, 16}, ACL_INT8, ACL_FORMAT_NCHW).ToAclType();
    auto int8Weight = TensorDesc({16, 16, 64, 64}, ACL_INT8, ACL_FORMAT_NCHW).ToAclType();
    auto int8Output = TensorDesc({1, 16, 64, 79}, ACL_INT8, ACL_FORMAT_NCHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(int8Input.get(), int8Weight.get(), nullptr,
                                                                            int8Output.get(), 512 * 1024));
}

TEST_F(convolution_extra_test, conv3d_transpose_vec_fallback_selector)
{
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_BF16, ACL_FLOAT};
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    for (auto dataType : dataTypes) {
        auto input = TensorDesc({1, 8, 96, 1, 1024}, dataType, ACL_FORMAT_NCDHW).ToAclType();
        auto weight = TensorDesc({8, 8, 5, 3, 1}, dataType, ACL_FORMAT_NCDHW).ToAclType();
        auto output = TensorDesc({1, 8, 100, 3, 1024}, dataType, ACL_FORMAT_NCDHW).ToAclType();
        EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
            input.get(), weight.get(), output.get(), stride.get(), dilation.get(), 512 * 1024));
        EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
            input.get(), weight.get(), output.get(), stride.get(), dilation.get(), 8 * 1024 * 1024));
    }
}

TEST_F(convolution_extra_test, conv3d_transpose_vec_fallback_rdv_shapes)
{
    struct Case {
        std::vector<int64_t> inputShape;
        std::vector<int64_t> weightShape;
        std::vector<int64_t> outputShape;
        std::vector<int64_t> stride;
    };
    const std::vector<Case> cases = {
        {{1, 16, 1, 66, 1}, {16, 190, 1, 1, 511}, {1, 190, 1, 4096, 1}, {1, 63, 1}},
        {{1, 27, 4096, 1, 1}, {27, 316, 1, 1, 511}, {1, 316, 4096, 1, 1}, {1, 63, 63}},
        {{1, 22, 4096, 1, 1}, {22, 420, 1, 1, 511}, {1, 420, 4096, 1, 1}, {1, 63, 1}},
    };
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    for (const auto& testCase : cases) {
        auto input = TensorDesc(testCase.inputShape, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
        auto weight = TensorDesc(testCase.weightShape, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
        auto output = TensorDesc(testCase.outputShape, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
        auto stride = IntArrayDesc(testCase.stride).ToAclType();
        EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
            input.get(), weight.get(), output.get(), stride.get(), dilation.get(), 512 * 1024));
    }
}

TEST_F(convolution_extra_test, conv3d_transpose_vec_fallback_l1_and_width_boundaries)
{
    constexpr uint64_t l1Size = 512 * 1024;
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 63, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto input = TensorDesc({1, 16, 1, 66, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output = TensorDesc({1, 190, 1, 4096, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();

    auto belowThreshold = TensorDesc({16, 190, 1, 1, 383}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto atFirstOverThreshold = TensorDesc({16, 190, 1, 1, 384}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto aboveThreshold = TensorDesc({16, 190, 1, 1, 385}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input.get(), belowThreshold.get(), output.get(), stride.get(), dilation.get(), l1Size));
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input.get(), atFirstOverThreshold.get(), output.get(), stride.get(), dilation.get(), l1Size));
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input.get(), aboveThreshold.get(), output.get(), stride.get(), dilation.get(), l1Size));

    auto unitStride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto narrowInput = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto narrowOutput = TensorDesc({1, 16, 1, 1, 4096}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto maxWidthWeight = TensorDesc({16, 16, 1, 1, 4096}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto overWidthWeight = TensorDesc({16, 16, 1, 1, 4097}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        narrowInput.get(), maxWidthWeight.get(), narrowOutput.get(), unitStride.get(), dilation.get(), l1Size));
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        narrowInput.get(), overWidthWeight.get(), narrowOutput.get(), unitStride.get(), dilation.get(), l1Size));
}

TEST_F(convolution_extra_test, conv2d_transpose_vec_fallback_l1_boundary)
{
    constexpr uint64_t l1Size = 512 * 1024;
    auto input = TensorDesc({1, 16, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto output = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto bias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto atThreshold = TensorDesc({16, 16, 32, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto firstOverThreshold = TensorDesc({16, 16, 32, 33}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), atThreshold.get(), nullptr,
                                                                            output.get(), l1Size));
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), atThreshold.get(), bias.get(),
                                                                           output.get(), l1Size));
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input.get(), firstOverThreshold.get(),
                                                                           nullptr, output.get(), l1Size));
}

TEST_F(convolution_extra_test, conv3d_transpose_vec_fallback_selector_handles_limits)
{
    auto input = TensorDesc({1, 8, 96, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight = TensorDesc({8, 8, 5, 3, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output = TensorDesc({1, 8, 100, 3, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    EXPECT_TRUE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(input.get(), weight.get(), output.get(),
                                                                           stride.get(), dilation.get(), 1024));

    auto wideInput = TensorDesc({1, 8, 96, 1, 8192}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto wideOutput = TensorDesc({1, 8, 100, 3, 8192}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        wideInput.get(), weight.get(), wideOutput.get(), stride.get(), dilation.get(), 8 * 1024 * 1024));
}

TEST_F(convolution_extra_test, conv3d_transpose_vec_fallback_selector_rejects_invalid_shape)
{
    auto input = TensorDesc({1, 8, 96, 1, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight = TensorDesc({8, 8, 5, 3, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output = TensorDesc({1, 8, 100, 3, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto shortStride = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input.get(), weight.get(), output.get(), shortStride.get(), dilation.get(), 512 * 1024));

    auto invalidInput = TensorDesc({1, 8, 0, 1, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto invalidOutput = TensorDesc({1, 8, 0, 3, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        invalidInput.get(), weight.get(), invalidOutput.get(), stride.get(), dilation.get(), 512 * 1024));

    auto int8Input = TensorDesc({1, 8, 96, 1, 64}, ACL_INT8, ACL_FORMAT_NCDHW).ToAclType();
    auto int8Weight = TensorDesc({8, 8, 5, 3, 1}, ACL_INT8, ACL_FORMAT_NCDHW).ToAclType();
    auto int8Output = TensorDesc({1, 8, 100, 3, 64}, ACL_INT8, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        int8Input.get(), int8Weight.get(), int8Output.get(), stride.get(), dilation.get(), 512 * 1024));

    auto nhwcWeight = TensorDesc({8, 8, 5, 3, 1}, ACL_FLOAT16, ACL_FORMAT_NDHWC).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(input.get(), nhwcWeight.get(), output.get(),
                                                                            stride.get(), dilation.get(), 512 * 1024));
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_selector_rejects_dtype_mismatch)
{
    auto input2d = TensorDesc({1, 16, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight2dBf16 = TensorDesc({16, 16, 64, 64}, ACL_BF16, ACL_FORMAT_NCHW).ToAclType();
    auto output2d = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input2d.get(), weight2dBf16.get(), nullptr,
                                                                            output2d.get(), 512 * 1024));

    auto input3d = TensorDesc({1, 8, 96, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight3d = TensorDesc({8, 8, 5, 3, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output3dBf16 = TensorDesc({1, 8, 100, 3, 1024}, ACL_BF16, ACL_FORMAT_NCDHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input3d.get(), weight3d.get(), output3dBf16.get(), stride.get(), dilation.get(), 512 * 1024));

    auto longDilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1}).ToAclType();
    auto output3d = TensorDesc({1, 8, 100, 3, 1024}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
        input3d.get(), weight3d.get(), output3d.get(), stride.get(), longDilation.get(), 512 * 1024));
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_is_disabled_on_other_architectures)
{
    auto input2d = TensorDesc({1, 16, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight2d = TensorDesc({16, 16, 64, 64}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto output2d = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto input3d = TensorDesc({1, 8, 96, 1, 1024}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight3d = TensorDesc({8, 8, 5, 3, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto output3d = TensorDesc({1, 8, 100, 3, 1024}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1, 1}).ToAclType();

    std::vector<NpuArch> unsupportedArchs = {
        NpuArch::DAV_1001, NpuArch::DAV_1002, NpuArch::DAV_1003, NpuArch::DAV_1004, NpuArch::DAV_1999,
        NpuArch::DAV_2002, NpuArch::DAV_2003, NpuArch::DAV_2004, NpuArch::DAV_2006, NpuArch::DAV_2102,
        NpuArch::DAV_2103, NpuArch::DAV_2104, NpuArch::DAV_3002, NpuArch::DAV_3003, NpuArch::DAV_3004,
        NpuArch::DAV_3102, NpuArch::DAV_3103, NpuArch::DAV_3113, NpuArch::DAV_3502, NpuArch::DAV_3505,
        NpuArch::DAV_3510, NpuArch::DAV_3801, NpuArch::DAV_5101, NpuArch::DAV_5102, NpuArch::DAV_5161,
        NpuArch::DAV_5162, NpuArch::DAV_9201, NpuArch::DAV_9202, NpuArch::DAV_9301, NpuArch::DAV_RESV};
    for (auto arch : unsupportedArchs) {
        op::NpuArchManager platform(arch);
        EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose2DVecFallbackWithL1(input2d.get(), weight2d.get(), nullptr,
                                                                                output2d.get(), 512 * 1024));
        EXPECT_FALSE(ConvolutionUtil::ShouldUseConvTranspose3DVecFallbackWithL1(
            input3d.get(), weight3d.get(), output3d.get(), stride.get(), dilation.get(), 512 * 1024));
    }
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_builds_5d_output_view)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    auto output4d = TensorDesc({1, 16, 64, 79}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto outputView = ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output4d.get(), executor.get());
    ASSERT_NE(outputView, nullptr);
    EXPECT_EQ(outputView->GetViewShape().GetDimNum(), 5U);
    EXPECT_EQ(outputView->GetOriginalShape(), outputView->GetViewShape());
    EXPECT_EQ(outputView->GetViewFormat(), op::Format::FORMAT_NCDHW);

    auto output5d = TensorDesc({1, 8, 100, 3, 1024}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output5d.get(), executor.get()), output5d.get());

    auto output3d = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output3d.get(), executor.get()), nullptr);
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_normalizes_flattened_3d_output_info)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const std::vector<int64_t> outputShape = {1, 190, 1, 4096, 1};
    constexpr int64_t outputElementCount = 1 * 190 * 1 * 4096 * 1;
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_BF16, ACL_FLOAT};
    for (auto dataType : dataTypes) {
        auto output = TensorDesc(outputShape, dataType, ACL_FORMAT_NCDHW, {}, 0, {outputElementCount}).ToAclType();
        output->SetOriginalShape(op::Shape{outputElementCount});

        auto outputInfo = ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get());
        ASSERT_NE(outputInfo, nullptr);
        EXPECT_NE(outputInfo, output.get());
        EXPECT_EQ(outputInfo->GetViewShape().GetDimNum(), 5U);
        EXPECT_EQ(outputInfo->GetOriginalShape(), output->GetViewShape());
        EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetOriginalFormat()), op::Format::FORMAT_NCDHW);
        EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetStorageFormat()), op::Format::FORMAT_NCDHW);
        EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetViewFormat()), op::Format::FORMAT_NCDHW);
    }
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_accepts_nd_flattened_3d_output_info)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const std::vector<int64_t> outputShape = {1, 8, 2, 4, 4};
    constexpr int64_t outputElementCount = 1 * 8 * 2 * 4 * 4;
    auto output = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_ND, {}, 0, {outputElementCount}).ToAclType();
    output->SetOriginalShape(op::Shape{outputElementCount});

    auto outputInfo = ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get());
    ASSERT_NE(outputInfo, nullptr);
    EXPECT_EQ(outputInfo->GetOriginalShape(), output->GetViewShape());
    EXPECT_EQ(outputInfo->GetStorageShape(), output->GetViewShape());
    EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetStorageFormat()), op::Format::FORMAT_NCDHW);
    EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetOriginalFormat()), op::Format::FORMAT_NCDHW);
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_accepts_nd_flattened_2d_output_info)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const std::vector<int64_t> outputShape = {1, 8, 4, 4};
    constexpr int64_t outputElementCount = 1 * 8 * 4 * 4;
    auto output = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_ND, {}, 0, {outputElementCount}).ToAclType();
    output->SetOriginalShape(op::Shape{outputElementCount});

    auto outputInfo = ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get());
    ASSERT_NE(outputInfo, nullptr);
    EXPECT_EQ(outputInfo->GetViewShape(), op::Shape({1, 8, 1, 4, 4}));
    EXPECT_EQ(outputInfo->GetStorageShape(), outputInfo->GetViewShape());
    EXPECT_EQ(outputInfo->GetOriginalShape(), outputInfo->GetViewShape());
    EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetStorageFormat()), op::Format::FORMAT_NCDHW);
    EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetOriginalFormat()), op::Format::FORMAT_NCDHW);
    EXPECT_EQ(op::GetPrimaryFormat(outputInfo->GetViewFormat()), op::Format::FORMAT_NCDHW);
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_rejects_unrecognized_3d_output_meta)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const std::vector<int64_t> outputShape = {1, 8, 2, 4, 4};
    constexpr int64_t outputElementCount = 1 * 8 * 2 * 4 * 4;

    auto wrongOriginalRank = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_NCDHW, {}, 0, {outputElementCount})
                                 .ToAclType();
    wrongOriginalRank->SetOriginalShape(op::Shape{2, 128});
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(wrongOriginalRank.get(), executor.get()), nullptr);

    auto wrongOriginalSize = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_NCDHW, {}, 0, {outputElementCount})
                                 .ToAclType();
    wrongOriginalSize->SetOriginalShape(op::Shape{outputElementCount - 1});
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(wrongOriginalSize.get(), executor.get()), nullptr);

    auto wrongStorageShape = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_NCDHW, {}, 0, {2, 128}).ToAclType();
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(wrongStorageShape.get(), executor.get()), nullptr);

    auto wrongFormat = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_NDHWC).ToAclType();
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(wrongFormat.get(), executor.get()), nullptr);
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_rejects_unrecognized_2d_output_meta)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    const std::vector<int64_t> outputShape = {1, 8, 4, 4};
    constexpr int64_t outputElementCount = 1 * 8 * 4 * 4;
    auto output = TensorDesc(outputShape, ACL_FLOAT16, ACL_FORMAT_NCHW, {}, 0, {outputElementCount}).ToAclType();
    output->SetOriginalShape(op::Shape{outputElementCount + 1});

    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
}

TEST_F(convolution_extra_test, conv_transpose_vec_fallback_output_info_rejects_invalid_input)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(nullptr, executor.get()), nullptr);

    auto output = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), nullptr), nullptr);
}

// conv3d 转置 V2 支持性检查：pad >= kernel（1x1x1 kernel + pad 1）
TEST_F(convolution_extra_test, conv3d_transpose_pad_ge_kernel)
{
    vector<int64_t> inp = {1, 4, 4, 4, 4};
    vector<int64_t> weight = {4, 8, 1, 1, 1};
    vector<int64_t> output = {1, 8, 4, 4, 4};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置 V2 支持性检查：outputPadding > 0 且 dtype 为 fp32
TEST_F(convolution_extra_test, conv3d_transpose_output_padding_fp32)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 7, 7, 7};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置 V2 支持性检查：stride 与输出形状的模条件不满足
TEST_F(convolution_extra_test, conv3d_transpose_stride_modular)
{
    vector<int64_t> inp = {1, 4, 4, 4, 4};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 3, 3, 3};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置 V2 支持性检查：l1SizeLimit 超限
TEST_F(convolution_extra_test, conv3d_transpose_l1_limit)
{
    vector<int64_t> inp = {1, 4, 8, 8, 2048};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 4, 4, 1024};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2, 2, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv1d 转置：weight 的 L 维 != 1 且带 bias
TEST_F(convolution_extra_test, conv1d_transpose_l_not_one_with_bias)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 64};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置：1x1x1 kernel 被拒
TEST_F(convolution_extra_test, conv3d_transpose_kernel_one)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 1, 1, 1};
    vector<int64_t> output = {1, 8, 6, 6, 6};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置：FRACTAL_Z 权重在非 310P 平台被拒
TEST_F(convolution_extra_test, conv3d_transpose_fractal_z_weight)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 7, 7, 7};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_FRACTAL_Z).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

// conv3d 转置：输入 origin format 非 NCDHW 时走 V2 回退
TEST_F(convolution_extra_test, conv3d_transpose_ndhwc_input)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 7, 7, 7};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NDHWC).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    (void)ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(convolution_extra_test, dma_limits_2d_pad_branch)
{
    auto input = TensorDesc({2, 16, 32, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), padding.get(), dilation.get(),
                                                nullptr));
}

TEST_F(convolution_extra_test, dma_limits_orgwo_zero_guard)
{
    auto input = TensorDesc({2, 4, 2, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({8, 4, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{0, 0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 1}).ToAclType();
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), padding.get(), dilation.get(),
                                                nullptr));
}

TEST_F(convolution_extra_test, init_conv2d_split_w_info_other_pad_size)
{
    auto input = TensorDesc({2, 16, 32, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{1, 2, 1}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    ConvolutionUtil::Conv2DSplitWInfo info;
    info.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), padding.get(), dilation.get());
    EXPECT_EQ(info.padU, 0);
    EXPECT_EQ(info.padD, 0);
    EXPECT_EQ(info.padL, 0);
    EXPECT_EQ(info.padR, 0);
}

TEST_F(convolution_extra_test, init_conv2d_split_w_info_2d_pad)
{
    auto input = TensorDesc({2, 16, 32, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto weight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto stride = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    auto padding = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    auto dilation = IntArrayDesc(std::vector<int64_t>{1, 2}).ToAclType();
    ConvolutionUtil::Conv2DSplitWInfo info;
    info.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), padding.get(), dilation.get());
    EXPECT_EQ(info.padU, 1);
    EXPECT_EQ(info.padD, 1);
    EXPECT_EQ(info.padL, 2);
    EXPECT_EQ(info.padR, 2);
}

TEST_F(convolution_extra_test, output_plane_over_uint32_fail)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    vector<int64_t> inp = {1, 1, 430, 10000000};
    vector<int64_t> weight = {1, 1, 1, 1};
    vector<int64_t> bias = {1};
    vector<int64_t> output = {1, 1, 430, 10000000};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(convolution_extra_test, output_plane_3d_over_uint32_fail)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    vector<int64_t> inp = {1, 1, 2000, 2000, 2000};
    vector<int64_t> weight = {1, 1, 1, 1, 1};
    vector<int64_t> bias = {1};
    vector<int64_t> output = {1, 1, 2000, 2000, 2000};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
