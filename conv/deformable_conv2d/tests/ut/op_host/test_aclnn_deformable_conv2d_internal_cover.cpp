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
 * \file test_aclnn_deformable_conv2d_internal_cover.cpp
 * \brief DeformableConv2d op_api 残余可达分支补测：
 *        - l0op::DeformableOffsetsNHWC 的非 NHWC 拒绝分支与 INFER_SHAPE 失败分支（白盒 include 源文件）；
 *        - aclnnDeformableConv2d 二段接口空 executor 分支。
 */

// 与生产侧编译宏保持一致（避免 OP_LOGD 风格冲突）；框架头先于被测源文件包含。
#define OP_LOG_LIBOPAPI_ONLY
#include "opdev/op_log.h"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "../../../op_host/op_api/aclnn_deformable_conv2d.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
// 白盒副本：直接包含被测源文件以获得 l0op 内部接口；不重命名/不导出其它生产符号。
#include "../../../op_host/op_api/deformable_conv2d.cpp"

using namespace op;

namespace {
using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
using ArrayPtr = std::unique_ptr<aclIntArray, void (*)(aclIntArray*)>;

TensorPtr MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, aclFormat format)
{
    return TensorDesc(shape, dtype, format).ToAclType();
}

ArrayPtr MakeArray(const std::vector<int64_t>& values) { return IntArrayDesc(values).ToAclType(); }
} // namespace

TEST(DeformableConv2dInternalCover, Phase2NullExecutorRejected)
{
    EXPECT_EQ(aclnnDeformableConv2d(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST(DeformableConv2dInternalCover, DeformableOffsetsNhwcRejectsNonNhwcFormat)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto x = MakeTensor({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto offset = MakeTensor({1, 9, 9, 27}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto kernelSize = MakeArray({3, 3});
    auto stride = MakeArray({1, 1, 1, 1});
    auto padding = MakeArray({0, 0, 0, 0});
    auto dilation = MakeArray({1, 1, 1, 1});
    EXPECT_EQ(l0op::DeformableOffsetsNHWC(x.get(), offset.get(), kernelSize.get(), DataType::DT_FLOAT16, stride.get(),
                                          padding.get(), dilation.get(), 1, true, executor.get()),
              nullptr);
}

TEST(DeformableConv2dInternalCover, DeformableOffsetsNhwcInferShapeFailure)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto x = MakeTensor({1, 8, 8, 4}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    auto offset = MakeTensor({1, 9, 9, 27}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    auto kernelSize = MakeArray({3, 3});
    auto stride = MakeArray({1, 1, 1, 1});
    auto padding = MakeArray({0, 0, 0, 0});
    auto dilation = MakeArray({1, 1}); // 长度非法（需 4）→ DeformableOffsets INFER_SHAPE 失败
    EXPECT_EQ(l0op::DeformableOffsetsNHWC(x.get(), offset.get(), kernelSize.get(), DataType::DT_FLOAT16, stride.get(),
                                          padding.get(), dilation.get(), 1, true, executor.get()),
              nullptr);
}
