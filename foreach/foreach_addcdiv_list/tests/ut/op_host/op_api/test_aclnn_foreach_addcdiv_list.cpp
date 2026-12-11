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
#include <vector>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_addcdiv_list.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {

// Phase-one tests do not execute kernels; non-contiguous data checks require ST.
class L2ForeachAddcdivListTest : public testing::TestWithParam<op::SocVersion> {
protected:
    void SetUp() override { versionManager_ = std::make_unique<op::SocVersionManager>(GetParam()); }

    void ExpectWorkspaceStatus(const TensorListDesc& x1, const TensorListDesc& x2, const TensorListDesc& x3,
                               const TensorDesc& scalars, const TensorListDesc& out, aclnnStatus expected)
    {
        auto ut = OP_API_UT(aclnnForeachAddcdivList, INPUT(x1, x2, x3, scalars), OUTPUT(out));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    }

    static aclnnStatus GetWorkspaceStatus(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                          const aclTensor* scalars, aclTensorList* out, uint64_t* workspaceSize)
    {
        aclOpExecutor* executor = nullptr;
        auto status = aclnnForeachAddcdivListGetWorkspaceSize(x1, x2, x3, scalars, out, workspaceSize, &executor);
        std::unique_ptr<aclOpExecutor> executorGuard(executor);
        return status;
    }

    // 构造包含 n 个 {2,4} ND Tensor 的原始 TensorList；nullLast 为 true 时最后一个元素为空指针。
    static std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> MakeRawList(size_t n, bool nullLast = false)
    {
        std::vector<const aclTensor*> items;
        for (size_t i = 0; i < n; i++) {
            if (nullLast && i == n - 1) {
                items.push_back(nullptr);
            } else {
                items.push_back(TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr());
            }
        }
        return std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>(
            aclCreateTensorList(items.data(), items.size()), &aclDestroyTensorList);
    }

private:
    std::unique_ptr<op::SocVersionManager> versionManager_;
};

TEST_P(L2ForeachAddcdivListTest, supported_contiguous_dtypes)
{
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto x = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
        auto scalars = TensorDesc({1}, dtype, ACL_FORMAT_ND);
        ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars,
                              TensorListDesc({x}), ACLNN_SUCCESS);
    }
}

// support non-contiguous input and output
TEST_P(L2ForeachAddcdivListTest, non_contiguous_input_and_out)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, transposed_out)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, mixed_out_layouts_and_empty_view)
{
    auto contiguous = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto transposed = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto strided = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {8, 2}, 1, {16});
    auto fused = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 5, {20});
    auto empty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 2, {16});
    // 输入与输出逐项 view shape 一致即可，layout 允许不同
    auto in = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inEmpty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inList = TensorListDesc({in, in, in, in, inEmpty});
    ExpectWorkspaceStatus(inList, inList, inList, scalars,
                          TensorListDesc({contiguous, transposed, strided, fused, empty}), ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, non_contiguous_scalars)
{
    // scalars 为带 offset/stride 的视图，需在 aclnn 层转连续后再进 kernel
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND, {2}, 1, {4});
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, empty_list_is_noop)
{
    auto x1 = MakeRawList(0);
    auto x2 = MakeRawList(0);
    auto x3 = MakeRawList(0);
    auto out = MakeRawList(0);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x1.get(), nullptr);
    ASSERT_NE(scalars.get(), nullptr);
    uint64_t workspaceSize = 1;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_P(L2ForeachAddcdivListTest, maximum_list_length)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc(256, x), TensorListDesc(256, x), TensorListDesc(256, x), scalars,
                          TensorListDesc(256, x), ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, null_list)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(nullptr, nullptr, nullptr, nullptr, nullptr, &workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, null_workspace_size)
{
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto x1 = x.ToAclType();
    auto x2 = x.ToAclType();
    auto x3 = x.ToAclType();
    auto out = x.ToAclType();
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachAddcdivListGetWorkspaceSize(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), nullptr,
                                                      &executor),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, null_executor)
{
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto x1 = x.ToAclType();
    auto x2 = x.ToAclType();
    auto x3 = x.ToAclType();
    auto out = x.ToAclType();
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(aclnnForeachAddcdivListGetWorkspaceSize(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(),
                                                      &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, x1_null_element_after_valid_tensor)
{
    auto x1 = MakeRawList(2, true);
    auto x2 = MakeRawList(2);
    auto x3 = MakeRawList(2);
    auto out = MakeRawList(2);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x1.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x2_null_element_after_valid_tensor)
{
    auto x1 = MakeRawList(2);
    auto x2 = MakeRawList(2, true);
    auto x3 = MakeRawList(2);
    auto out = MakeRawList(2);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x2.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x3_null_element_after_valid_tensor)
{
    auto x1 = MakeRawList(2);
    auto x2 = MakeRawList(2);
    auto x3 = MakeRawList(2, true);
    auto out = MakeRawList(2);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x3.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, out_null_element_after_valid_tensor)
{
    auto x1 = MakeRawList(2);
    auto x2 = MakeRawList(2);
    auto x3 = MakeRawList(2);
    auto out = MakeRawList(2, true);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(out.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x1_exceeds_max_dim)
{
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x9 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x9}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x2_exceeds_max_dim)
{
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x9 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x9}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x3_exceeds_max_dim)
{
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x9 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x9}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, out_exceeds_max_dim)
{
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x9 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x9}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, scalars_exceeds_max_dim)
{
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, unsupported_dtype)
{
    auto x = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_DOUBLE, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, mixed_dtypes)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xFp16 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({xFp16}), TensorListDesc({x}), scalars,
                          TensorListDesc({x}), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, scalars_dtype_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, out_shape_smaller_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, scalars_count_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, list_size_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x, x}), TensorListDesc({x}), scalars,
                          TensorListDesc({x}), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, private_format)
{
    auto x = TensorDesc({1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

// out 的 shape size 可以大于 x1，只有小于 x1 时才拒绝。
TEST_P(L2ForeachAddcdivListTest, out_shape_larger_accepted)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_SUCCESS);
}

// 大于 x1 且非连续的 out；phase-one UT 仅校验接口放行。
TEST_P(L2ForeachAddcdivListTest, out_shape_larger_non_contiguous_accepted)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {8, 2});
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_SUCCESS);
}

// 接口按 shape size 判断 out，不要求 shape 完全一致。
TEST_P(L2ForeachAddcdivListTest, out_shape_same_size_different_shape_accepted)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_SUCCESS);
}

// x2/x3 仍须与 x1 的 shape size 严格一致。
TEST_P(L2ForeachAddcdivListTest, x2_shape_larger_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x2}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, x3_shape_larger_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x3 = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x3}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(A2A3And950, L2ForeachAddcdivListTest,
                         testing::Values(op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93,
                                         op::SocVersion::ASCEND950));

} // namespace
