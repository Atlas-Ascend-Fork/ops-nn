/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_api/aclnn_convolution_backward.h"
#include "op_api/op_api_def_nn.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
namespace {
class convolution_backward_cov_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "convolution_backward_cov_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "convolution_backward_cov_test TearDown" << std::endl; }
};

// cover convolutionbackward.cpp L288-L297: DAV_2201 CheckV2Functionality L1 size limit
// (fmapH * Wo * strideW > 4096 Conv3ddx v2 V1)
TEST_F(convolution_backward_cov_test, cov_v2_l1_limit_dav2201)
{
    auto input_tensor_desc = TensorDesc({1, 16, 1, 64, 1200}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 1, 3, 1}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 16, 1, 62, 1200}, ACL_BF16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({1, 16, 1, 64, 1200}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 16, 1, 3, 1}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L760-L846/L873-L905: 950 FP32 3D dw CheckPreNHTransposeEnable ,
// N2H transpose ; dx CheckN2HEnable/N2HOptimize/N2HChangeOutput L1156-L1157
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_full_pass)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L805-L813: 950 FP32 3D dw strideD != 1 NH transpose disable
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_stride_d)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{2, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L815-L825: 950 FP32 3D dw dilationW > 255 NH transpose disable
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_dilation_w)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 256});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L826-L832: 950 FP32 3D dw pad 0 NH transpose disable
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_pad)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 3, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L835-L844: 950 FP32 3D dw inputN < 1500 NH transpose disable
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_small_batch)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({100, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({100, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({100, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L873-L905: 950 FP32 3D transposed dw Conv3DBackpropFilterFp322Fp32
// CheckPreNHTransposeEnable transpose
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_transposed_conv)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = true;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1080-L1082: 950 3D dx batch < 1500 N2H disable
TEST_F(convolution_backward_cov_test, cov_n2h_dx_batch_limit)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({100, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({100, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({100, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1084-L1087: 950 3D dx inputD != 1 N2H disable (1D )
TEST_F(convolution_backward_cov_test, cov_n2h_dx_dh_not_one)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 2, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 2, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 64, 2, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1088-L1090 + L1156-L1158: 950 3D dx cin > 128 N2H disable;
// FP32 + 1x1x1 kernel CheckWeightPreTransposeEnable dk*hk*wk <= 1
TEST_F(convolution_backward_cov_test, cov_n2h_dx_cin_over_limit)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 200, 1, 1, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({40, 200, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 40, 1, 1, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{40});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 200, 1, 1, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({40, 200, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1057-L1059 + L1147-L1153: 950 3D dx wi >= 60 wi/ cin
// CheckN2HAttrCriteria ; FP16 dk <= 1 weight
TEST_F(convolution_backward_cov_test, cov_n2h_dx_criteria_wi_ge_60)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 40, 1, 1, 62}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({40, 40, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 40, 1, 1, 62}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{40});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 40, 1, 1, 62}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({40, 40, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({40}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1060-L1062: 950 3D dx 40 <= wi < 60 wi/ cin
// hits the disabled branch of CheckN2HAttrCriteria
TEST_F(convolution_backward_cov_test, cov_n2h_dx_criteria_wi_40_to_60)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 10, 1, 1, 50}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({10, 10, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 10, 1, 1, 50}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{10});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 10, 1, 1, 50}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({10, 10, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1023-L1031: 950 3D dx strideW > 63 CheckN2HAttrAvailable
TEST_F(convolution_backward_cov_test, cov_n2h_dx_stride_w_over)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 128}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 64});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 128}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1036-L1041: 950 3D dx pad 0 CheckN2HAttrAvailable
TEST_F(convolution_backward_cov_test, cov_n2h_dx_pad_nonzero)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 5, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 64, 3, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1046-L1051: 950 3D dx dilation != 1 CheckN2HAttrAvailable
TEST_F(convolution_backward_cov_test, cov_n2h_dx_dilation_nonone)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 2});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1183-L1194: 950 3D dx N2H weight N >= 64 && C >= 128,
// N2HOptimize weight
TEST_F(convolution_backward_cov_test, cov_n2h_dx_weight_transpose)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 128, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 128, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 128, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 128, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1098-L1100 + L1116-L1119: 950 3D dx groups > 1 // CheckN2HEnable
// CheckWeightPreTransposeEnable groups
TEST_F(convolution_backward_cov_test, cov_weight_pre_transpose_groups)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 32, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 32, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 16, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1159-L1161: 950 FP32 3D dx kernel 1x3x3 cin=200 // CheckWeightPreTransposeEnable cin
// (cin != 16 && cin < 256)
TEST_F(convolution_backward_cov_test, cov_weight_pre_transpose_cin)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 200, 2, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({40, 200, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 40, 2, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{40});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 200, 2, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({40, 200, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({40}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp L1162: 950 FP32 3D dx kernel 1x3x3 cin == 16 // CheckWeightPreTransposeEnable true,
// weight NCDHW->NDHWC
TEST_F(convolution_backward_cov_test, cov_weight_pre_transpose_enable)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 16, 2, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 16, 2, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({2048, 16, 2, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 16, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolution_backward_checker.cpp L50-L60: cubeMathType 4)
TEST_F(convolution_backward_cov_test, cov_checker_cubemathtype_invalid)
{
    auto input_tensor_desc = TensorDesc({512, 512, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({2048, 512, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({512, 2048, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{1});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({512, 512, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({2048, 512, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({2048}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 4;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp L699-L709: input weight cin
TEST_F(convolution_backward_cov_test, cov_checker_channel_not_divisible)
{
    auto input_tensor_desc = TensorDesc({2, 6, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({8, 4, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 8, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{8});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({2, 6, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({8, 4, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover GetSpatialPadSize fallback for 2D non-transposed convolution with spatial padding;
// the oversized filter is rejected by the checker before any L0 operator is dispatched.
TEST_F(convolution_backward_cov_test, cov_checker_non_transposed_2d_spatial_padding_invalid_kernel)
{
    auto input_tensor_desc = TensorDesc({2, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({4, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 4, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{4});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({2, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({4, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({4}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp L767-L770: 910B() 3D D kernel // CheckResolutionGEKernelShape
TEST_F(convolution_backward_cov_test, cov_checker_3d_resolution_2201)
{
    auto input_tensor_desc = TensorDesc({1, 4, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({8, 4, 3, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 8, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{8});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({1, 4, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({8, 4, 3, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp L146-L199 + L225-L237: 950 3D D kernel //
// GetExpectValueDHW_95/CheckResolutionGEKernelShape_95/GetInputShapeSize/GetWeightShapeSize
TEST_F(convolution_backward_cov_test, cov_checker_3d_resolution_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({1, 4, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({8, 4, 3, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 8, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{8});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({1, 4, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({8, 4, 3, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp L900-L903 + L926-L934(L929/L932) + L1012-L1022 + L978-L993:
// 950 tensor 2D + 4 padding/outputPadding, CheckParamsDim 4 padding tensor
TEST_F(convolution_backward_cov_test, cov_checker_empty_2d_pad4_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({0, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({0, 16, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 1, 0, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({0, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolution_backward_checker.cpp L958-L966(L961) + L1014-L1015: 950 tensor 3D
// inputC/weightCin groups CheckParamsGroup
TEST_F(convolution_backward_cov_test, cov_checker_empty_3d_groups_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({0, 8, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 8, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({0, 16, 2, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({0, 8, 2, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 8, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover aclnn_convolution_backward.cpp L2825-L2832/L2863: 950 3D 1x1x1 dw batchN matmul,
// bf16经ReduceSum放宽阈值(20M)判定放行(2*64*64未超阈值), 后被L2门禁拦截回退conv
TEST_F(convolution_backward_cov_test, cov_dw1x1_mm_reduce_sum_relaxed_bf16)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2, 64, 2, 2, 2}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 64, 1, 1, 1}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2, 64, 2, 2, 2}, ACL_BF16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2, 64, 2, 2, 2}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 64, 1, 1, 1}, ACL_BF16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover aclnn_convolution_backward.cpp L2825-L2832/L2863-L2865: 950 3D 1x1x1 dw batchN matmul,
// fp16维持原阈值(4M), N*Co*Cin(2*1600*1600=5.12M)超阈值被ReduceSum门禁拦截回退conv
TEST_F(convolution_backward_cov_test, cov_dw1x1_mm_reduce_sum_exceed_fp16)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2, 1600, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({1600, 1600, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2, 1600, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{1600});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2, 1600, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({1600, 1600, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({1600}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolution_backward_checker.cpp CheckDataTypeValidForGradWeight:
// 950 gradWeight dtype(fp32) != weight dtype(fp16) must return ACLNN_ERR_PARAM_INVALID
// without host coredump (FormatString must not receive raw DataType enum for %s)
TEST_F(convolution_backward_cov_test, cov_checker_grad_weight_dtype_mismatch_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({1, 4, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({8, 2, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 8, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{8});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({1, 4, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({8, 2, 3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 2;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp CheckDtypeValidFor8bit else branch (gradBias == nullptr):
// 950 dx path with output_mask=[1,0,0], gradWeight/gradBias passed as nullptr; the 8bit check is
// reached before the gradOutput format check (5D tensor with NCHW format stops execution there).
TEST_F(convolution_backward_cov_test, cov_checker_8bit_dx_null_gradbias_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto gradOutput = TensorDesc({1, 8, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto input = TensorDesc({1, 4, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight = TensorDesc({8, 2, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto gradInput = TensorDesc({1, 4, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto biasSizes = IntArrayDesc(vector<int64_t>{8}).ToAclType();
    auto stride = IntArrayDesc(vector<int64_t>{1, 1, 1}).ToAclType();
    auto padding = IntArrayDesc(vector<int64_t>{0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(vector<int64_t>{1, 1, 1}).ToAclType();
    auto outputPadding = IntArrayDesc(vector<int64_t>{0, 0, 0}).ToAclType();
    auto outputMask = BoolArrayDesc(vector<bool>{true, false, false}).ToAclType();

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = aclnnConvolutionBackwardGetWorkspaceSize(
        gradOutput.get(), input.get(), weight.get(), biasSizes.get(), stride.get(), padding.get(), dilation.get(),
        false, outputPadding.get(), 2, outputMask.get(), static_cast<int8_t>(2), gradInput.get(), nullptr, nullptr,
        &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp CheckDtypeValidForBpFilter8bit else branch (gradBias == nullptr):
// 950 dw path with output_mask=[0,1,0], gradInput/gradBias passed as nullptr; the 8bit check is
// reached before the gradOutput format check (5D tensor with NCHW format stops execution there).
TEST_F(convolution_backward_cov_test, cov_checker_8bit_dw_null_gradbias_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto gradOutput = TensorDesc({1, 8, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto input = TensorDesc({1, 4, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto weight = TensorDesc({8, 2, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto gradWeight = TensorDesc({8, 2, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW).ToAclType();
    auto biasSizes = IntArrayDesc(vector<int64_t>{8}).ToAclType();
    auto stride = IntArrayDesc(vector<int64_t>{1, 1, 1}).ToAclType();
    auto padding = IntArrayDesc(vector<int64_t>{0, 0, 0}).ToAclType();
    auto dilation = IntArrayDesc(vector<int64_t>{1, 1, 1}).ToAclType();
    auto outputPadding = IntArrayDesc(vector<int64_t>{0, 0, 0}).ToAclType();
    auto outputMask = BoolArrayDesc(vector<bool>{false, true, false}).ToAclType();

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = aclnnConvolutionBackwardGetWorkspaceSize(
        gradOutput.get(), input.get(), weight.get(), biasSizes.get(), stride.get(), padding.get(), dilation.get(),
        false, outputPadding.get(), 2, outputMask.get(), static_cast<int8_t>(2), nullptr, gradWeight.get(), nullptr,
        &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp CheckOutputPadding追加校验:
// 2D transposed, outputPadding为全维[n,c,pH,pW](Size==4)且pH不小于stride[0]和dilation[0]时,
// 修复前min(Size)循环仅比较占位元素[0][1]漏检pH/pW, 修复后追加段按i-CONV2D_ATTR_DIM映射
// 比较op[2]/op[3]对stride[0]/stride[1], 必须返回ACLNN_ERR_PARAM_INVALID
TEST_F(convolution_backward_cov_test, cov_checker_output_padding_full_dim_invalid_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = true;
    // 全维约定[n,c,pH,pW]: 占位[0][1]合法, pH=2 >= stride[0]=1且>= dilation[0]=1, 为漏检场景的非法值
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 2, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp CheckOutputPadding追加校验:
// 2D transposed, outputPadding全维(Size==4)且pH/pW均小于stride/dilation对应空间维元素时合法,
// 与上一用例互为对照, 确认追加校验不误伤合法全维入参。
// 采用空tensor(参照既有ascend950_test_ConvBackward_transposed_empty模式): checker阶段
// CheckOutputPadding在CheckConvParams内先于空tensor短路执行, 走到SUCCESS不进l0算子
TEST_F(convolution_backward_cov_test, cov_checker_output_padding_full_dim_valid_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({0, 16, 15, 15}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({0, 16, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{2, 2});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{2, 2});
    bool transposed = true;
    // 全维约定[n,c,pH,pW]: pH=1 < stride[0]=2, pW=1 < dilation[1]=2, 合法
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 1, 1});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({0, 16, 15, 15}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolution_backward_checker.cpp CheckOutputPadding既有min(Size)循环(回归保护):
// 2D transposed, stride/dilation/outputPadding均为空间维(Size==2)时, op[0]>=stride[0]且
// op[0]>=dilation[0]必须被既有正向循环拦截, 确认原min(Size)同位循环行为不变
TEST_F(convolution_backward_cov_test, cov_checker_output_padding_spatial_dim_invalid_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = true;
    // 空间维约定[sH,sW]: op[0]=2 >= stride[0]=1且>= dilation[0]=1, 既有循环必须拦截
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{2, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover convolution_backward_checker.cpp CheckOutputPadding 4维分支越界防护:
// 2D transposed, outputPadding为4维而stride/dilation仅为1维(非法入参)时, checkDim截断到
// min(opSize, 2*strideSize, 2*dilationSize)=2, 仅比较op[0][1]对stride[0], 不产生越界读;
// 该非法入参最终由后续CheckConvShape的stride size校验拦截(GetWorkspaceSize返回PARAM_INVALID)
TEST_F(convolution_backward_cov_test, cov_checker_output_padding_4d_short_stride_950)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({0, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({0, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1});
    bool transposed = true;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 2, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({0, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// cover aclnn_convolution_backward.cpp CalculateConv2DBp: transposed && outputPadding size == 2
// -> View2dAs3d branch OP_CHECK. On 950 the 2D backward is bridged through CalculateConv2DBp.
TEST_F(convolution_backward_cov_test, cov_conv2d_transpose_output_padding_2d)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2, 16, 16, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 16, 34, 34}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{2, 2});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = true;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{1, 1});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({2, 16, 16, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // The branch under test (View2dAs3d followed by the null check) runs either way; the follow-up 3D transpose
    // L0 op succeeds or returns nullptr depending on the UT stub environment, so both outcomes are accepted.
    EXPECT_TRUE(aclRet == ACLNN_SUCCESS || aclRet == ACLNN_ERR_INNER_NULLPTR);
}

// cover convolutionbackward.cpp CheckPreNHTransposePreconditions: groups > 1 NH transpose disable (950 FP32 3D dw)
TEST_F(convolution_backward_cov_test, cov_nh_transpose_dw_groups_gt1)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto input_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({64, 32, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{64});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2048, 64, 1, 1, 16}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({64, 32, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
// cover convolution_backward_checker.cpp CheckConv3DShapeWithoutOutputPadding: gradOutput shape mismatch
// (3D, non-transposed, no outputPadding extension) -> "shape of gradOutput should be equal to" branch
TEST_F(convolution_backward_cov_test, cov_checker_conv3d_grad_output_shape_mismatch)
{
    auto input_tensor_desc = TensorDesc({1, 16, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 16, 7, 7, 7}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, true, true});
    auto gradInput = TensorDesc({1, 16, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
// cover aclnn_convolution_backward.cpp OutputPostProcess needSpecialCast else-branch: for fp16/bf16 input the dw
// L0 result is always FP32 (Conv2DBackpropFilterFp162Fp32), while the output stays FP16; with groups > 1 and the
// result storage last dim == 16 (weight kW = 16), the result is cast to the output dtype directly.
TEST_F(convolution_backward_cov_test, cov_conv2d_dw_fp16_out_fp16_groups2_special_cast)
{
    auto input_tensor_desc = TensorDesc({2, 32, 34, 34}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({32, 16, 3, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 32, 32, 19}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{32});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2, 32, 34, 34}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({32, 16, 3, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover aclnn_convolution_backward.cpp OutputPostProcess needSpecialCast inner branch: fp16 input -> fp32 output,
// groups > 1, weight kW = 16 makes the FP32 L0 result storage last dim == 16, cast to fp16 then transdata
TEST_F(convolution_backward_cov_test, cov_conv2d_dw_fp16_out_fp32_groups2_special_cast)
{
    auto input_tensor_desc = TensorDesc({2, 32, 34, 34}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight_tensor_desc = TensorDesc({32, 16, 3, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto grad_output_tensor_desc = TensorDesc({2, 32, 32, 19}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{32});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0});
    int groups = 2;
    auto output_mask = BoolArrayDesc(vector<bool>{false, true, false});
    auto gradInput = TensorDesc({2, 32, 34, 34}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto gradWeight = TensorDesc({32, 16, 3, 16}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradBias = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cubeMathType = 0;

    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// cover convolutionbackward.cpp CheckV2Functionality: padding >= kernel is not supported by the 3D dx v2 path
// (the checker only requires in_dim + 2 * pad >= kernel), so the check rejects v2 and falls back to the v1 path
TEST_F(convolution_backward_cov_test, cov_v2_pad_ge_kernel_fallback)
{
    auto input_tensor_desc = TensorDesc({1, 16, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight_tensor_desc = TensorDesc({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto grad_output_tensor_desc = TensorDesc({1, 16, 12, 12, 12}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto bias_sizes_desc = IntArrayDesc(vector<int64_t>{16});
    auto stride_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    auto padding_desc = IntArrayDesc(vector<int64_t>{3, 3, 3});
    auto dilation_desc = IntArrayDesc(vector<int64_t>{1, 1, 1});
    bool transposed = false;
    auto output_padding_desc = IntArrayDesc(vector<int64_t>{0, 0, 0});
    int groups = 1;
    auto output_mask = BoolArrayDesc(vector<bool>{true, false, false});
    auto gradInput = TensorDesc({1, 16, 8, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradWeight = TensorDesc({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto gradBias = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(
        aclnnConvolutionBackward,
        INPUT(grad_output_tensor_desc, input_tensor_desc, weight_tensor_desc, bias_sizes_desc, stride_desc,
              padding_desc, dilation_desc, transposed, output_padding_desc, groups, output_mask, cubeMathType),
        OUTPUT(gradInput, gradWeight, gradBias));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
} // namespace
