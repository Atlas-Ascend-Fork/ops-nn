/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \\file test_index_copy.cpp
 * \\brief
 */
#include <algorithm>
#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "../../../op_api/aclnn_index_copy.h"
#include "index/index_put_v2/op_api/index_put_v2.h"
#include "op_host/op_const_def_nn.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include <cstdlib>
#include <ctime>

using namespace op;
using namespace std;

class l2_index_copy_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "index_copy_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "index_copy_test TearDown" << std::endl; }
};

// 基础用例
TEST_F(l2_index_copy_test, Ascend950PR_9598_aclnnIndexCopy_base_case_1)
{
    // self input
    const vector<int64_t>& selfShape = {5, 3};
    aclDataType selfDtype = ACL_INT32;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {3};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = {3, 3};
    aclDataType sourceDtype = selfDtype;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                              .Value(vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{0, 4, 2});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat)
                                .Value(vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto outTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                             .Value(vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 0, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

TEST_F(l2_index_copy_test, aclnnIndexCopy_base_case_2)
{
    // self input
    const vector<int64_t>& selfShape = {3, 5};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {3};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = {3, 3};
    aclDataType sourceDtype = ACL_FLOAT;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                              .Value(vector<float>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                   0.0});
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{0, 4, 2});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat)
                                .Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
    auto outTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                             .Value(vector<float>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                  0.0});

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 1, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

// self类型和out不一致
TEST_F(l2_index_copy_test, aclnnIndexCopy_self_and_out_dtype_non_consistent)
{
    // self input
    const vector<int64_t>& selfShape = {2, 4};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {4};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = selfShape;
    aclDataType sourceDtype = ACL_FLOAT16;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    aclDataType outDtype = ACL_FLOAT16;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{3, 2, 1, 0});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat);
    auto outTensorDesc = TensorDesc(selfShape, outDtype, selfFormat);

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 1, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self形状和out不一致
TEST_F(l2_index_copy_test, aclnnIndexCopy_self_and_out_shape_non_consistent)
{
    // self input
    const vector<int64_t>& selfShape = {2, 4};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {4};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = selfShape;
    aclDataType sourceDtype = ACL_FLOAT16;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    const vector<int64_t>& outShape = {4, 4};

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{3, 2, 1, 0});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat);
    auto outTensorDesc = TensorDesc(outShape, selfDtype, selfFormat);

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 1, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, Ascend950PR_9598_aclnnIndexCopy_base_case_2)
{
    // self input
    const vector<int64_t>& selfShape = {3, 5};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {3};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = {3, 3};
    aclDataType sourceDtype = ACL_FLOAT;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                              .Value(vector<float>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                   0.0});
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{0, 4, 2});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat)
                                .Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
    auto outTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                             .Value(vector<float>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                  0.0});

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 1, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}
TEST_F(l2_index_copy_test, aclnnIndexCopy_self_source_view_offset)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    const vector<int64_t>& selfShape = {5, 3};
    const vector<int64_t>& selfStorageShape = {6, 3};
    aclDataType selfDtype = ACL_INT32;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& indexShape = {3};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    const vector<int64_t>& sourceShape = {3, 3};
    const vector<int64_t>& sourceStorageShape = {4, 3};
    aclDataType sourceDtype = selfDtype;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat, {}, 3, selfStorageShape);
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat).Value(vector<int32_t>{0, 4, 2});
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat, {}, 1, sourceStorageShape);
    auto outTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 0, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空 index 且非原地（issue #8184/#9132）：语义为 outRef = selfRef 的拷贝，
// 第一段接口需成功并正常编排拷贝（不得静默跳过输出写入）。
TEST_F(l2_index_copy_test, aclnnIndexCopy_empty_index_out_of_place)
{
    // self input
    const vector<int64_t>& selfShape = {6, 4};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // index input
    const vector<int64_t>& indexShape = {0};
    aclDataType indexDtype = ACL_INT64;
    aclFormat indexFormat = ACL_FORMAT_ND;
    // source input
    const vector<int64_t>& sourceShape = {0, 4};
    aclDataType sourceDtype = ACL_FLOAT;
    aclFormat sourceFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<float>{1,  2,  3,  4,  5,  6,
                                                                                           7,  8,  9,  10, 11, 12,
                                                                                           13, 14, 15, 16, 17, 18,
                                                                                           19, 20, 21, 22, 23, 24});
    auto indexTensorDesc = TensorDesc(indexShape, indexDtype, indexFormat);
    auto sourceTensorDesc = TensorDesc(sourceShape, sourceDtype, sourceFormat);
    auto outTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<float>{1,  2,  3,  4,  5,  6,
                                                                                          7,  8,  9,  10, 11, 12,
                                                                                          13, 14, 15, 16, 17, 18,
                                                                                          19, 20, 21, 22, 23, 24});

    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(selfTensorDesc, 0, indexTensorDesc, sourceTensorDesc),
                        OUTPUT(outTensorDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // 空 index/out-of-place 走 Contiguous + ViewCopy 拷贝路径，期望输出 outRef = selfRef（1..24）；
    // TestPrecision 当前为框架占位实现，数值级验证由 ST 在 NPU 上覆盖
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    ut.TestPrecision();
}

TEST_F(l2_index_copy_test, scalar_source_requires_exactly_one_index)
{
    const auto self = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND);
    const auto source = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(self));
    auto& manager = ErrorManager::GetInstance();
    manager.GenWorkStreamIdDefault();
    (void)manager.GetRawErrorMessages();

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    const auto reports = manager.GetRawErrorMessages();
    const auto firstOpReport = std::find_if(reports.begin(), reports.end(),
                                            [](const auto& item) { return item.error_id.compare(0, 2, "EZ") == 0; });
    ASSERT_NE(firstOpReport, reports.end());
    EXPECT_EQ(firstOpReport->error_id, "EZ1001");
    EXPECT_NE(firstOpReport->error_message.find("A scalar source requires one index, but got 2"), std::string::npos);
}

// 覆盖率补齐：960DT/老SoC dtype 列表、format 校验、hifloat4 连续/非连续/维度校验、
// 维度越界、标量 index reshape、regbase IndexPutV2 分支及第二段接口/l0op 分支
TEST_F(l2_index_copy_test, arch960dt_dtype_list_branch)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    auto self = TensorDesc({4, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, old_soc_dtype_list_branch)
{
    op::SocVersionManager socManager(op::SocVersion::ASCEND910);
    auto self = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, self_and_out_format_mismatch)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, hifloat4_contiguous_even_last_axis)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    auto self = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, hifloat4_nonzero_dim_rejected)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    auto self = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 2}, dtype, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{1}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, hifloat4_odd_last_axis_rejected)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    auto self = TensorDesc({2, 3}, dtype, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 3}, dtype, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, hifloat4_noncontiguous_rejected)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    auto self = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND, {8, 1}, 0, {4, 4});
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, hifloat4_scalar_treated_as_contiguous)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    auto self = TensorDesc({}, dtype, ACL_FORMAT_ND);
    auto index = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto source = TensorDesc({}, dtype, ACL_FORMAT_ND);
    auto out = TensorDesc({}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, scalar_self_dim_out_of_range)
{
    auto self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto source = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{2}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, non_scalar_self_dim_out_of_range)
{
    auto self = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({3}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2});
    auto source = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{2}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_copy_test, scalar_index_reshaped_to_row_vector)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({}, ACL_INT64, ACL_FORMAT_ND);
    auto source = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{0}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, regbase_index_put_v2_float_branch)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto self = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{1}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, regbase_index_put_v2_dtype_conversion_branch)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto self = TensorDesc({4, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1});
    auto source = TensorDesc({4, 2}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexCopy, INPUT(self, int64_t{1}, index, source), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_index_copy_test, launch_wrappers_with_null_executor)
{
    EXPECT_EQ(aclnnIndexCopy(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnInplaceIndexCopy(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}
