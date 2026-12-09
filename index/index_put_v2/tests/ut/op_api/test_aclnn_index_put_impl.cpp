/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_index_put_impl.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "acl/acl_rt.h"
#include <dlfcn.h>

using namespace std;
class l2_index_put_impl_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_index_put_impl_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_index_put_impl_test TearDown" << std::endl; }
};

static aclnnStatus GetMixedIndexWorkspaceStatus(const std::vector<int64_t>& selfShape,
                                                const std::vector<int64_t>& valuesShape, const TensorDesc& firstIndex,
                                                const TensorDesc& secondIndex)
{
    auto self = TensorDesc(selfShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto indices = TensorListDesc({firstIndex, secondIndex});
    auto values = TensorDesc(valuesShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexPutImpl, INPUT(self, indices, values, false, false), OUTPUT());

    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(l2_index_put_impl_test, contiguous_slices_with_storage_offsets)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    for (const auto& offsets :
         {std::pair<int64_t, int64_t>{1, 0}, {0, 1}, {4, 2}, {8, 8}, {32, 16}, {33, 0}, {0, 17}, {4097, 4097}}) {
        for (const bool broadcast : {false, true}) {
            SCOPED_TRACE(offsets.first);
            SCOPED_TRACE(offsets.second);
            SCOPED_TRACE(broadcast);
            const int64_t valueRows = broadcast ? 1 : 2;
            auto self = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {8, 1}, offsets.first, {offsets.first + 4 * 8});
            auto value = TensorDesc({valueRows, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {8, 1}, offsets.second,
                                    {offsets.second + valueRows * 8});
            auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 2});
            auto indices = TensorListDesc({index});
            auto ut = OP_API_UT(aclnnIndexPutImpl, INPUT(self, indices, value, false, false), OUTPUT());
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        }
    }
}

TEST_F(l2_index_put_impl_test, noncontiguous_values_with_storage_offset)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    for (int64_t rowStride : {0, 16}) {
        for (bool accumulate : {false, true}) {
            SCOPED_TRACE(rowStride);
            SCOPED_TRACE(accumulate);
            auto self = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
            auto value = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {rowStride, 1}, 1, {4, 8});
            auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 2});
            auto indices = TensorListDesc({index});
            auto ut = OP_API_UT(aclnnIndexPutImpl, INPUT(self, indices, value, accumulate, false), OUTPUT());
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        }
    }
}

TEST_F(l2_index_put_impl_test, bool_mask_before_integer_index)
{
    const auto mask = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND);
    const auto integerIndex = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    for (const auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND950}) {
        SCOPED_TRACE(static_cast<int>(soc));
        op::SocVersionManager versionManager(soc);
        const auto expected = soc == op::SocVersion::ASCEND950 ? ACLNN_ERR_PARAM_INVALID : ACLNN_SUCCESS;
        EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3}, {1}, mask, integerIndex), expected);
    }
}

TEST_F(l2_index_put_impl_test, two_dimensional_integer_index_before_bool_mask)
{
    EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3}, {1, 2}, TensorDesc({1, 1}, ACL_INT32, ACL_FORMAT_ND),
                                           TensorDesc({3}, ACL_BOOL, ACL_FORMAT_ND)),
              ACLNN_SUCCESS);
}

TEST_F(l2_index_put_impl_test, integer_index_before_bool_mask)
{
    EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3}, {2}, TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND),
                                           TensorDesc({3}, ACL_BOOL, ACL_FORMAT_ND)),
              ACLNN_SUCCESS);
}

TEST_F(l2_index_put_impl_test, two_dimensional_bool_mask_before_integer_index)
{
    EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3, 5}, {1}, TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND),
                                           TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND)),
              ACLNN_SUCCESS);
}

TEST_F(l2_index_put_impl_test, mixed_index_rejects_mismatched_bool_mask_shape)
{
    EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3}, {1}, TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND),
                                           TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND)),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_put_impl_test, mixed_index_rejects_too_many_indexed_axes)
{
    EXPECT_EQ(GetMixedIndexWorkspaceStatus({2, 3}, {1}, TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND),
                                           TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND)),
              ACLNN_ERR_PARAM_INVALID);
}

// 空tensor
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_001)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {1, 1, 0, 0};
    vector<int64_t> value = {2, 2};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {1, 1, 0, 0};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，float32
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_002)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，float16
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_fp16)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，broadcast
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_broadcast)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {100, 1};
    vector<int64_t> indices = {100};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，float32aicpu
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_003)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，float64aicpu
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_004)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 200};
    vector<int64_t> value = {3, 200};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 200}};

    auto self_desc = TensorDesc(self, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_BOOL, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，indices=0
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_008)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {0};
    vector<int64_t> indices = {0};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_009)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30, 40};
    vector<int64_t> value = {3, 30, 40};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30, 40}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// CheckDtypeEqual
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_dtype)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// CheckNotNull_1
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_nullptr_self)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = nullptr;
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_1
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_nullptr_value)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = nullptr;
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_dtype_valid)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_COMPLEX64, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// CheckDtypeValid
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_dtype_valid_value)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// indices=0
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_none_indices)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {300, 3};
    vector<int64_t> indices = {0};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// indices_1 is 0
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_none_indices_2)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30};
    vector<int64_t> value = {300, 3};
    vector<int64_t> indices = {3};
    vector<int64_t> indices_null = {0};
    vector<int64_t> out = {{300, 30}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_null_desc = TensorDesc(indices_null, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({indices_desc, indices_null_desc});
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// // 正常路径
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_013)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 90};
    vector<int64_t> value = {60, 90};
    vector<int64_t> indices = {60};
    vector<int64_t> out = {{300, 90}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(l2_index_put_impl_test, l2_index_put_unsupport_dtype_for_self)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30, 40};
    vector<int64_t> value = {3, 40};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30, 40}};

    auto self_desc = TensorDesc(self, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_INT16, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_desc2 = TensorDesc(indices, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc2,
    });
    auto output_desc = TensorDesc(out, ACL_INT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_put_impl_test, l2_index_put_unsupport_dtype_for_value)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 30, 40};
    vector<int64_t> value = {3, 40};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 30, 40}};

    auto self_desc = TensorDesc(self, ACL_INT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_desc2 = TensorDesc(indices, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc2,
    });
    auto output_desc = TensorDesc(out, ACL_INT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 正常路径
TEST_F(l2_index_put_impl_test, ascend910B2_l2_index_put__non_head_broadcast)
{
    bool unsafe = false;
    bool accumulate = false;
    vector<int64_t> self = {1, 4, 16, 32, 48};
    vector<int64_t> value = {4, 1, 32, 48};
    vector<int64_t> indices_null = {0};
    vector<int64_t> indices = {1};
    vector<int64_t> out = {{1, 4, 16, 32, 48}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc_null = TensorDesc(indices_null, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc_null,
        indices_desc_null,
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int32
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_int64_idx_int32)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_int64_idx_int64)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64
TEST_F(l2_index_put_impl_test, DAV_3510_9589_case_001)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64
TEST_F(l2_index_put_impl_test, DAV_3510_9589_case_003_accFalse)
{
    bool unsafe = false;
    bool accumulate = false;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64
TEST_F(l2_index_put_impl_test, DAV_3510_9589_case_006_accFalse)
{
    bool unsafe = false;
    bool accumulate = false;
    vector<int64_t> self = {300, 300};
    vector<int64_t> value = {1, 1};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc0 = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc0,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64
TEST_F(l2_index_put_impl_test, DAV_3510_9589_case_007_accTrue)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 300};
    vector<int64_t> value = {1, 1};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 300}};

    auto self_desc = TensorDesc(self, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc0 = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
        indices_desc0,
    });
    auto output_desc = TensorDesc(out, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// // 正常路径，int64，索引int64, 部分索引
TEST_F(l2_index_put_impl_test, DAV_3510_9589_case_008_accTrue)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300, 300};
    vector<int64_t> value = {3, 300};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300, 300}};

    auto self_desc = TensorDesc(self, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_BOOL, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
// 正常路径，bf16 accumulate=true，覆盖disDeterministicHighPrecision bf16→fp32 cast路径
// 该路径内部调用aclrtCtxGetSysParamOpt(ACL_OPT_DETERMINISTIC, ...)获取确定性值
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_bf16_acc)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_BF16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，int8 accumulate=true，覆盖disDeterministicHighPrecision int8→int32 cast路径
// 该路径内部调用aclrtCtxGetSysParamOpt(ACL_OPT_DETERMINISTIC, ...)获取确定性值
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_int8_acc)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，uint8 accumulate=true，覆盖disDeterministicHighPrecision uint8→int32 cast路径
// 该路径内部调用aclrtCtxGetSysParamOpt(ACL_OPT_DETERMINISTIC, ...)获取确定性值
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_uint8_acc)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_UINT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_UINT8, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，fp16 accumulate=false，验证disDeterministicHighPrecision为false时不走cast分支
// 该路径内部调用aclrtCtxGetSysParamOpt(ACL_OPT_DETERMINISTIC, ...)获取确定性值
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_fp16_noacc)
{
    bool unsafe = false;
    bool accumulate = false;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，int32 accumulate=false，覆盖deterministic检查后非高精度非cast分支
TEST_F(l2_index_put_impl_test, l2_index_put_impl_test_int32_noacc)
{
    bool unsafe = false;
    bool accumulate = false;
    vector<int64_t> self = {300};
    vector<int64_t> value = {3};
    vector<int64_t> indices = {3};
    vector<int64_t> out = {{300}};

    auto self_desc = TensorDesc(self, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(1, 1);
    auto tensor_list_desc = TensorListDesc({
        indices_desc,
    });
    auto output_desc = TensorDesc(out, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 确定性模式（ACL_OPT_DETERMINISTIC >= 1）下 IsUseSortedV2OptScene 恒为 false，regbase 平台的
// IndexPutProcessArch3510 因而进入 SortedIndexPutProcess，并由非空索引生成 definedStride / definedValueSize。
// 进程级确定性开关经 dlsym 运行时解析后设置，用例结束后恢复为 0，避免污染同进程的其他用例。
// 索引只含 1 个元素，使 ProcessIndicesArch3510 走 row == 1 分支（不调用 Sort）。
TEST_F(l2_index_put_impl_test, deterministic_mode_enters_sorted_index_put_process)
{
    bool unsafe = false;
    bool accumulate = true;
    vector<int64_t> self = {4, 8};
    vector<int64_t> value = {1, 8};
    vector<int64_t> indices = {1};

    auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto value_desc = TensorDesc(value, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 3);
    auto indices_desc = TensorDesc(indices, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto tensor_list_desc = TensorListDesc({indices_desc});

    using SetSysParamOptFn = aclError (*)(aclSysParamOpt, int64_t);
    auto setSysParamOpt = reinterpret_cast<SetSysParamOptFn>(dlsym(RTLD_DEFAULT, "aclrtSetSysParamOpt"));
    ASSERT_NE(setSysParamOpt, nullptr);

    op::NpuArchManager archManager(NpuArch::DAV_3510);
    aclError setRet = setSysParamOpt(ACL_OPT_DETERMINISTIC, 1);

    auto ut = OP_API_UT(aclnnIndexPutImpl,
                        INPUT(self_desc, tensor_list_desc, value_desc, accumulate, unsafe), // host api输入
                        OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    // 先恢复进程级确定性开关再断言，保证用例无论通过与否都不遗留全局状态
    (void)setSysParamOpt(ACL_OPT_DETERMINISTIC, 0);
    ASSERT_EQ(setRet, ACL_SUCCESS);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
