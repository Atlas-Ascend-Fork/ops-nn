/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include "aclnn/acl_meta.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"
#include "../../../op_api/aclnn_convolution.h"
#include "../../../op_api/depthwise_conv1d_dispatch.h"

namespace {
#if defined(OPS_MATH_DEV_TESTS_UT_OP_API_STUB_OPDEV_PLATFORM_H)
// The shared UT stub predates the SDK alias. Its ASCEND950 value is the alias value.
constexpr op::SocVersion kAscend91095Alias = static_cast<op::SocVersion>(static_cast<int>(op::SocVersion::ASCEND950));
#else
constexpr op::SocVersion kAscend91095Alias = op::SocVersion::ASCEND910_95;
#endif

using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using IntArray = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

Tensor MakeTensor(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides, aclFormat format, void* data)
{
    return Tensor(aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(), 0, format, shape.data(),
                                  shape.size(), data),
                  aclDestroyTensor);
}

struct DepthwiseCase {
    uint16_t xData[1024] = {};
    uint16_t wData[512] = {};
    uint16_t bData[128] = {};
    uint16_t yData[640] = {};
    int64_t one = 1;
    int64_t zero = 0;
    IntArray step{aclCreateIntArray(&one, 1), aclDestroyIntArray};
    IntArray pad{aclCreateIntArray(&zero, 1), aclDestroyIntArray};
    Tensor x = MakeTensor({1, 128, 8}, {1024, 1, 128}, ACL_FORMAT_NCL, xData);
    Tensor w = MakeTensor({128, 1, 4}, {4, 4, 1}, ACL_FORMAT_NCL, wData);
    Tensor b = MakeTensor({128}, {1}, ACL_FORMAT_ND, bData);
    Tensor y = MakeTensor({1, 128, 5}, {640, 5, 1}, ACL_FORMAT_NCL, yData);

    bool Direct(depthwise_conv1d::DepthwiseLayout& layout) const
    {
        return depthwise_conv1d::CanUseDepthwiseConv1d(x.get(), w.get(), b.get(), step.get(), pad.get(), step.get(),
                                                       false, 128, y.get(), layout);
    }

    aclnnStatus Workspace() const
    {
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnConvolutionGetWorkspaceSize(x.get(), w.get(), b.get(), step.get(), pad.get(), step.get(),
                                                       false, nullptr, 128, y.get(), 0, &bytes, &executor);
        std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> guard(executor, aclDestroyAclOpExecutor);
        return status;
    }
};

TEST(DepthwiseConv1dApi, SelectsPhysicalNlcOnlyOnAscend950)
{
    op::NpuArchManager arch(NpuArch::DAV_3510);
    DepthwiseCase args;
    depthwise_conv1d::DepthwiseLayout layout;
    ASSERT_TRUE(args.Direct(layout));
    EXPECT_TRUE(layout.nlc);
    EXPECT_EQ(args.Workspace(), ACLNN_SUCCESS);
    {
        op::SocVersionManager aliasVersion(kAscend91095Alias);
        EXPECT_TRUE(args.Direct(layout));
        EXPECT_EQ(args.Workspace(), ACLNN_SUCCESS);
    }
    for (auto soc : {op::SocVersion::ASCEND350, op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SocVersionManager version(soc);
        EXPECT_FALSE(args.Direct(layout));
    }
}

TEST(DepthwiseConv1dApi, RejectsMismatchedAndUnsupportedFormats)
{
    op::SocVersionManager version(op::SocVersion::ASCEND950);
    DepthwiseCase args;
    args.y = MakeTensor({1, 128, 5}, {640, 5, 1}, ACL_FORMAT_NCHW, args.yData);
    EXPECT_EQ(args.Workspace(), ACLNN_ERR_PARAM_INVALID);
    args.y = MakeTensor({1, 128, 5}, {640, 5, 1}, ACL_FORMAT_NCL, args.yData);
    args.w = MakeTensor({128, 1, 4}, {4, 4, 1}, ACL_FORMAT_NHWC, args.wData);
    EXPECT_EQ(args.Workspace(), ACLNN_ERR_PARAM_INVALID);
    args.w = MakeTensor({128, 1, 4}, {4, 4, 1}, ACL_FORMAT_NCL, args.wData);
    args.b = MakeTensor({128}, {1}, ACL_FORMAT_NDHWC, args.bData);
    EXPECT_EQ(args.Workspace(), ACLNN_ERR_PARAM_INVALID);
    args.b = MakeTensor({128}, {1}, ACL_FORMAT_ND, args.bData);
    args.x = MakeTensor({1, 128, 8}, {1024, 8, 1}, ACL_FORMAT_ND, args.xData);
    args.y = MakeTensor({1, 128, 5}, {640, 5, 1}, ACL_FORMAT_ND, args.yData);
    EXPECT_EQ(args.Workspace(), ACLNN_ERR_PARAM_INVALID);
}
} // namespace
