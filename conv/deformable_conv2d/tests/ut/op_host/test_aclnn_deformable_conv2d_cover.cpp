/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_deformable_conv2d_cover.cpp
 * \brief aclnnDeformableConv2d 残余可达分支补测：
 *        bias / deformOut / offset 的 dtype 不一致校验；空 Tensor 提前返回（workspaceSize=0）。
 */

#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_deformable_conv2d.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

class l2DeformableConv2dCoverTest : public testing::Test {};

TEST_F(l2DeformableConv2dCoverTest, biasDtypeMismatchRejected)
{
    auto xDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto weightDesc = TensorDesc({2, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto offsetDesc = TensorDesc({2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto biasOptionalDesc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 1);

    vector<int64_t> kernelSize = {1, 1};
    auto kernelSizeArray = IntArrayDesc(kernelSize);
    vector<int64_t> strideSize = {1, 1, 1, 1};
    auto strideSizeArray = IntArrayDesc(strideSize);
    vector<int64_t> paddingSize = {0, 0, 0, 0};
    auto paddingSizeArray = IntArrayDesc(paddingSize);
    vector<int64_t> dilationSize = {1, 1, 1, 1};
    auto dilationSizeArray = IntArrayDesc(dilationSize);

    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto deformOutOptionalDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(
        aclnnDeformableConv2d,
        INPUT(xDesc, weightDesc, offsetDesc, biasOptionalDesc, kernelSizeArray, strideSizeArray, paddingSizeArray,
              dilationSizeArray, static_cast<int64_t>(1), static_cast<int64_t>(1), true),
        OUTPUT(outDesc, deformOutOptionalDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2DeformableConv2dCoverTest, deformOutDtypeMismatchRejected)
{
    auto xDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto weightDesc = TensorDesc({2, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto offsetDesc = TensorDesc({2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto biasOptionalDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 1);

    vector<int64_t> kernelSize = {1, 1};
    auto kernelSizeArray = IntArrayDesc(kernelSize);
    vector<int64_t> strideSize = {1, 1, 1, 1};
    auto strideSizeArray = IntArrayDesc(strideSize);
    vector<int64_t> paddingSize = {0, 0, 0, 0};
    auto paddingSizeArray = IntArrayDesc(paddingSize);
    vector<int64_t> dilationSize = {1, 1, 1, 1};
    auto dilationSizeArray = IntArrayDesc(dilationSize);

    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto deformOutOptionalDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(
        aclnnDeformableConv2d,
        INPUT(xDesc, weightDesc, offsetDesc, biasOptionalDesc, kernelSizeArray, strideSizeArray, paddingSizeArray,
              dilationSizeArray, static_cast<int64_t>(1), static_cast<int64_t>(1), true),
        OUTPUT(outDesc, deformOutOptionalDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2DeformableConv2dCoverTest, offsetDtypeMismatchRejected)
{
    auto xDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto weightDesc = TensorDesc({2, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto offsetDesc = TensorDesc({2, 3, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto biasOptionalDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 1);

    vector<int64_t> kernelSize = {1, 1};
    auto kernelSizeArray = IntArrayDesc(kernelSize);
    vector<int64_t> strideSize = {1, 1, 1, 1};
    auto strideSizeArray = IntArrayDesc(strideSize);
    vector<int64_t> paddingSize = {0, 0, 0, 0};
    auto paddingSizeArray = IntArrayDesc(paddingSize);
    vector<int64_t> dilationSize = {1, 1, 1, 1};
    auto dilationSizeArray = IntArrayDesc(dilationSize);

    auto outDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto deformOutOptionalDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(
        aclnnDeformableConv2d,
        INPUT(xDesc, weightDesc, offsetDesc, biasOptionalDesc, kernelSizeArray, strideSizeArray, paddingSizeArray,
              dilationSizeArray, static_cast<int64_t>(1), static_cast<int64_t>(1), true),
        OUTPUT(outDesc, deformOutOptionalDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2DeformableConv2dCoverTest, emptyTensorReturnsZeroWorkspace)
{
    auto xDesc = TensorDesc({0, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto weightDesc = TensorDesc({2, 2, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto offsetDesc = TensorDesc({0, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(1, 1);
    auto biasOptionalDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 1);

    vector<int64_t> kernelSize = {1, 1};
    auto kernelSizeArray = IntArrayDesc(kernelSize);
    vector<int64_t> strideSize = {1, 1, 1, 1};
    auto strideSizeArray = IntArrayDesc(strideSize);
    vector<int64_t> paddingSize = {0, 0, 0, 0};
    auto paddingSizeArray = IntArrayDesc(paddingSize);
    vector<int64_t> dilationSize = {1, 1, 1, 1};
    auto dilationSizeArray = IntArrayDesc(dilationSize);

    auto outDesc = TensorDesc({0, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto deformOutOptionalDesc = TensorDesc({0, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(
        aclnnDeformableConv2d,
        INPUT(xDesc, weightDesc, offsetDesc, biasOptionalDesc, kernelSizeArray, strideSizeArray, paddingSizeArray,
              dilationSizeArray, static_cast<int64_t>(1), static_cast<int64_t>(1), true),
        OUTPUT(outDesc, deformOutOptionalDesc));

    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}
