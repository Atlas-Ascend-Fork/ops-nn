/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_sub_scalar_inplace.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {

// Phase-one tests do not execute kernels; inplace data checks require ST.
class L2ForeachSubScalarInplaceTest : public testing::TestWithParam<op::SocVersion> {
protected:
    void SetUp() override { versionManager_ = std::make_unique<op::SocVersionManager>(GetParam()); }

    void ExpectWorkspaceStatus(const TensorListDesc& xRef, const TensorDesc& scalar, aclnnStatus expected,
                               bool empty = false)
    {
        auto ut = OP_API_UT(aclnnForeachSubScalarInplace, INPUT(xRef, scalar), OUTPUT());
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
        if (empty) {
            EXPECT_EQ(workspaceSize, 0U);
        }
    }

    static aclnnStatus GetWorkspaceStatus(aclTensorList* xRef, const aclTensor* scalar, uint64_t* workspaceSize)
    {
        aclOpExecutor* executor = nullptr;
        auto status = aclnnForeachSubScalarInplaceGetWorkspaceSize(xRef, scalar, workspaceSize, &executor);
        std::unique_ptr<aclOpExecutor> executorGuard(executor);
        return status;
    }

    // 构造包含 n 个 {2,3} ND Tensor 的原始 TensorList；nullLast 为 true 时最后一个元素为空指针。
    static std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> MakeRawList(size_t n, bool nullLast = false)
    {
        std::vector<const aclTensor*> items;
        for (size_t i = 0; i < n; i++) {
            if (nullLast && i == n - 1) {
                items.push_back(nullptr);
            } else {
                items.push_back(TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr());
            }
        }
        return std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>(
            aclCreateTensorList(items.data(), items.size()), &aclDestroyTensorList);
    }

private:
    std::unique_ptr<op::SocVersionManager> versionManager_;
};

TEST_P(L2ForeachSubScalarInplaceTest, supported_dtype_combos)
{
    // def 中的 dtype 组合：(F32,F32)、(F16,F16)、(F16,F32)、(INT32,INT32)、(BF16,F32)
    const std::vector<std::pair<aclDataType, aclDataType>> combos = {{ACL_FLOAT, ACL_FLOAT},
                                                                     {ACL_FLOAT16, ACL_FLOAT16},
                                                                     {ACL_FLOAT16, ACL_FLOAT},
                                                                     {ACL_INT32, ACL_INT32},
                                                                     {ACL_BF16, ACL_FLOAT}};
    for (const auto& combo : combos) {
        SCOPED_TRACE(static_cast<int>(combo.first));
        auto x = TensorDesc({2, 3}, combo.first, ACL_FORMAT_ND);
        auto scalar = TensorDesc({1}, combo.second, ACL_FORMAT_ND);
        ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
    }
}

// support non-contiguous inplace input/output
TEST_P(L2ForeachSubScalarInplaceTest, transposed_view)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, strided_view_with_offset)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 2}, 1, {12});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, contiguous_view_in_larger_storage)
{
    // IsContiguous alone cannot identify a view backed by a fused parameter buffer.
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 5, {20});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, mixed_layouts_and_empty_view)
{
    auto contiguous = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto transposed = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    auto strided = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 2}, 1, {12});
    auto fused = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 5, {20});
    auto empty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 2, {16});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({contiguous, transposed, strided, fused, empty}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, scalar_view)
{
    auto x = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND, {}, 3, {8});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, non_contiguous_scalar)
{
    // scalar 为带 offset/stride 的视图，需在 aclnn 层转连续后再进 kernel
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND, {2}, 1, {4});
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, maximum_rank)
{
    auto x = TensorDesc(std::vector<int64_t>(8, 1), ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, empty_list_is_noop)
{
    auto xRef = MakeRawList(0);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(xRef.get(), nullptr);
    ASSERT_NE(scalar.get(), nullptr);
    uint64_t workspaceSize = 1;
    EXPECT_EQ(GetWorkspaceStatus(xRef.get(), scalar.get(), &workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_P(L2ForeachSubScalarInplaceTest, empty_views_succeed)
{
    auto empty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto emptySubview = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 2, {16});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({empty, emptySubview}), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, maximum_list_length)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc(256, x), scalar, ACLNN_SUCCESS);
}

TEST_P(L2ForeachSubScalarInplaceTest, null_list)
{
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(nullptr, scalar.get(), &workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachSubScalarInplaceTest, null_scalar)
{
    auto xRef = MakeRawList(1);
    ASSERT_NE(xRef.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(xRef.get(), nullptr, &workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachSubScalarInplaceTest, null_workspace_size)
{
    auto xRef = TensorListDesc({TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachSubScalarInplaceGetWorkspaceSize(xRef.get(), scalar.get(), nullptr, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachSubScalarInplaceTest, null_executor)
{
    auto xRef = TensorListDesc({TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(aclnnForeachSubScalarInplaceGetWorkspaceSize(xRef.get(), scalar.get(), &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachSubScalarInplaceTest, null_element_after_valid_tensor)
{
    auto xRef = MakeRawList(2, true);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(xRef.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(xRef.get(), scalar.get(), &workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, unsupported_dtype)
{
    auto x = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_DOUBLE, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, mixed_dtypes)
{
    auto x0 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x1 = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x0, x1}), scalar, ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, scalar_dtype_mismatch)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, scalar_count_not_one)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, private_format)
{
    auto x = TensorDesc({1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachSubScalarInplaceTest, excessive_rank)
{
    auto x = TensorDesc(std::vector<int64_t>(9, 1), ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), scalar, ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(Ascend950, L2ForeachSubScalarInplaceTest, testing::Values(op::SocVersion::ASCEND950));

} // namespace
