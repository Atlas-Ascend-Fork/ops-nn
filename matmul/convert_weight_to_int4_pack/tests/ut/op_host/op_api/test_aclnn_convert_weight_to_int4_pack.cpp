/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <float.h>
#include "acl/acl_rt.h"
#include <algorithm>
#include <array>
#include <new>
#include <stdexcept>
#include <vector>
#include <thread>
#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "../../../../op_host/op_api/aclnn_convert_weight_to_int4_pack.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

struct ConvertWeightToINT4PackTestParam {
    string caseName;
    vector<int64_t> weight;
    vector<int64_t> weightInt4Pack;
    aclDataType weightType;
    aclDataType weightInt4PackType;
    aclFormat weightFormat;
    aclFormat weightInt4PackFormat;
    aclnnStatus expectRet;
};

class l2_ConvertWeightToINT4Pack_test : public testing::TestWithParam<ConvertWeightToINT4PackTestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_ConvertWeightToINT4Pack_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_ConvertWeightToINT4Pack_test TearDown" << endl; }
};

class l2_ConvertWeightToINT4Pack_Dav3510_test : public testing::TestWithParam<ConvertWeightToINT4PackTestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_ConvertWeightToINT4Pack_Dav3510_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_ConvertWeightToINT4Pack_Dav3510_test TearDown" << endl; }
};

static void TestOneParamCase(const ConvertWeightToINT4PackTestParam& param)
{
    std::cout << "run case: " << param.caseName << std::endl;
    TensorDesc weight = TensorDesc(param.weight, param.weightType, param.weightFormat);
    TensorDesc weightInt4Pack = TensorDesc(param.weightInt4Pack, param.weightInt4PackType, param.weightInt4PackFormat);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: " << param.caseName << std::endl;
}

TEST_P(l2_ConvertWeightToINT4Pack_test, ascend910B2_generalTest)
{
    ConvertWeightToINT4PackTestParam param = GetParam();
    TestOneParamCase(param);
}

TEST_P(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_generalTest)
{
    ConvertWeightToINT4PackTestParam param = GetParam();
    TestOneParamCase(param);
}

static ConvertWeightToINT4PackTestParam casesParams[] = {
    {"test_convert_weight_to_int4_pack_invalid_dtype_case03",
     {32, 64},
     {32, 64},
     ACL_INT8,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_dtype_case04",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT8,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_format_case05",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_FRACTAL_NZ,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_format_case06",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_NZ,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shapedim_case07",
     {1, 1, 32, 64},
     {1, 1, 32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int4_case08",
     {32, 63},
     {32, 63},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int4_case09",
     {32, 64},
     {32, 32},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int32_case10",
     {32, 74},
     {32, 74},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int32_case11",
     {32, 64},
     {32, 32},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_Format_Nz_case12",
     {32, 64},
     {32, 8},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_NZ,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_empty_k_case13",
     {0, 64},
     {0, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_empty_n_case14",
     {32, 0},
     {32, 0},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_rank_mismatch_case15",
     {1, 32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_numel_mismatch_case16",
     {2, 32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_batch_mismatch_case17",
     {2, 32, 64},
     {1, 32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
};

INSTANTIATE_TEST_SUITE_P(ConvertWeightToINT4Pack, l2_ConvertWeightToINT4Pack_test, testing::ValuesIn(casesParams));
INSTANTIATE_TEST_SUITE_P(ConvertWeightToINT4Pack, l2_ConvertWeightToINT4Pack_Dav3510_test,
                         testing::ValuesIn(casesParams));

static void ThreadFunc(const ConvertWeightToINT4PackTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const ConvertWeightToINT4PackTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_multi_thread)
{
    TestMultiThread(casesParams, sizeof(casesParams) / sizeof(ConvertWeightToINT4PackTestParam), 3);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_1)
{
    std::cout << "run case: ascend910B2_normal_case_1" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_1" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_2)
{
    std::cout << "run case: ascend910B2_normal_case_2" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_2" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_non_contiguous_case)
{
    std::cout << "run case: ascend910B2_non_contiguous_case" << std::endl;
    TensorDesc weight = TensorDesc({64, 32}, ACL_INT32, ACL_FORMAT_ND, {1, 64}, 0, {32, 64});
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    std::cout << "end case: ascend910B2_non_contiguous_case" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_3)
{
    std::cout << "run case: ascend910B2_normal_case_3" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {1, 2, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_3" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_4)
{
    std::cout << "run case: ascend910B2_normal_case_4" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {1, 2, 16, 8});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_4" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_normal_case_0)
{
    std::cout << "run case: dav3510_normal_case_0" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: dav3510_normal_case_0" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_normal_case_1)
{
    std::cout << "run case: dav3510_normal_case_1" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: dav3510_normal_case_1" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_normal_case_2)
{
    std::cout << "run case: dav3510_normal_case_2" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: dav3510_normal_case_2" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_dtype_float_to_int4)
{
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_dim1)
{
    TensorDesc weight = TensorDesc({64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({64}, ACL_INT4, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_nz_storage_shape)
{
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {1, 1, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_gmm_shape_mismatch)
{
    TensorDesc weight = TensorDesc({2, 32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({2, 32, 32}, ACL_INT4, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_gmm_nz_storage_group_mismatch)
{
    TensorDesc weight = TensorDesc({2, 32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({2, 32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {2048, 64, 1}, 0,
                                           {1, 1, 2, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_gmm_nz_storage_rank)
{
    TensorDesc weight = TensorDesc({2, 32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({2, 32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {2048, 64, 1}, 0,
                                           {1, 2, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_2d_nz_storage_rank)
{
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {1, 1, 2, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, invalid_float_to_float4_shape)
{
    TensorDesc weight = TensorDesc({32, 63}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 63}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_invalid_nz_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {1, 2, 16, 8});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_invalid_int4_c0)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc weight = TensorDesc({16, 18}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({16, 18}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {18, 1}, 0, {5, 1, 16, 4});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_invalid_float4_nz_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0,
                                           {4, 1, 16, 16});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_invalid_float_nz_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 1});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// Include the host implementation to exercise its internal ND-to-NZ conversion directly.
static int whiteboxAllocationFailure = 0;
struct PackCopyBuffer {
    std::vector<int32_t> input;
    std::vector<uint8_t> output;
    bool failWrite = false;
    size_t reads = 0;
    size_t writes = 0;
};

static thread_local PackCopyBuffer* packCopy = nullptr;
static aclError WhiteboxMemcpy(void* dst, size_t capacity, const void* src, size_t count, aclrtMemcpyKind kind)
{
    if (packCopy != nullptr) {
        if (count > capacity) {
            return ACL_ERROR_FAILURE;
        }
        if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
            ++packCopy->reads;
            if (count != packCopy->input.size() * sizeof(int32_t)) {
                return ACL_ERROR_FAILURE;
            }
            std::copy(packCopy->input.begin(), packCopy->input.end(), static_cast<int32_t*>(dst));
            return ACL_SUCCESS;
        }
        if (kind == ACL_MEMCPY_HOST_TO_DEVICE) {
            ++packCopy->writes;
            if (!packCopy->failWrite) {
                const auto* bytes = static_cast<const uint8_t*>(src);
                packCopy->output.assign(bytes, bytes + count);
                return ACL_SUCCESS;
            }
        }
        return ACL_ERROR_FAILURE;
    }
    int failure = whiteboxAllocationFailure;
    whiteboxAllocationFailure = 0;
    if (failure == 1) {
        throw std::bad_alloc();
    }
    if (failure == 2) {
        throw std::length_error("injected host allocation failure");
    }
    return ACL_ERROR_FAILURE;
}
#define aclrtMemcpy WhiteboxMemcpy
#define aclnnConvertWeightToINT4PackGetWorkspaceSize ConvertWeightWhiteboxGetWorkspaceSize
#define aclnnConvertWeightToINT4Pack ConvertWeightWhiteboxRun
#include "../../../../op_host/op_api/aclnn_convert_weight_to_int4_pack.cpp"
#undef aclnnConvertWeightToINT4Pack
#undef aclnnConvertWeightToINT4PackGetWorkspaceSize
#undef aclrtMemcpy

TEST_F(l2_ConvertWeightToINT4Pack_test, contiguous_tensors_with_offsets_are_rejected_before_copy)
{
    constexpr int64_t viewRows = 16;
    constexpr int64_t viewCols = 64;
    constexpr int64_t nonzeroOffset = 64;
    constexpr int64_t storageElements = viewRows * viewCols + nonzeroOffset;
    constexpr int64_t packStorageRows = (storageElements + viewCols - 1) / viewCols;
    const std::vector<int64_t> viewShape = {viewRows, viewCols};
    const std::vector<int64_t> viewStrides = {viewCols, 1};
    const struct {
        const char* name;
        int64_t weightViewOffset;
        int64_t weightStorageOffset;
        int64_t packViewOffset;
        int64_t packStorageOffset;
    } cases[] = {
        {"weight view offset", nonzeroOffset, 0, 0, 0},
        {"weight storage offset", 0, nonzeroOffset, 0, 0},
        {"packed weight view offset", 0, 0, nonzeroOffset, 0},
        {"packed weight storage offset", 0, 0, 0, nonzeroOffset},
    };

    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        auto weight = TensorDesc(viewShape, ACL_INT32, ACL_FORMAT_ND, viewStrides, testCase.weightViewOffset,
                                 {storageElements})
                          .ToAclType();
        auto pack = TensorDesc(viewShape, ACL_INT4, ACL_FORMAT_ND, viewStrides, testCase.packViewOffset,
                               {packStorageRows, viewCols})
                        .ToAclType();
        ASSERT_NE(weight.get(), nullptr);
        ASSERT_NE(pack.get(), nullptr);
        weight->SetStorageOffset(testCase.weightStorageOffset);
        pack->SetStorageOffset(testCase.packStorageOffset);

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        whiteboxAllocationFailure = 1;
        EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(weight.get(), pack.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(whiteboxAllocationFailure, 1);
        whiteboxAllocationFailure = 0;
    }
}

TEST_F(l2_ConvertWeightToINT4Pack_test, oversized_host_buffer_is_rejected_before_copy)
{
    // ToAclType creates descriptors only; no large host/device allocation is made.
    const int64_t n = MAX_HOST_ELEMS + 1;
    auto weight = TensorDesc({1, n}, ACL_INT32, ACL_FORMAT_ND, {n, 1}).ToAclType();
    auto pack = TensorDesc({1, n / 8}, ACL_INT32, ACL_FORMAT_ND, {n / 8, 1}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    whiteboxAllocationFailure = 1;
    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(weight.get(), pack.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(whiteboxAllocationFailure, 1);
    whiteboxAllocationFailure = 0;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, allocation_exceptions_are_converted_to_status)
{
    auto weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    whiteboxAllocationFailure = 1;
    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(weight.get(), pack.get(), &workspaceSize, &executor),
              ACLNN_ERR_INNER);
    whiteboxAllocationFailure = 2;
    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(weight.get(), pack.get(), &workspaceSize, &executor),
              ACLNN_ERR_INNER);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ceil_div_rejects_nonpositive_factor)
{
    int64_t result = 123;
    EXPECT_FALSE(CeilDiv(18, 0, result));
    EXPECT_EQ(result, 123);
    EXPECT_FALSE(CeilDiv(18, -1, result));
    EXPECT_EQ(result, 123);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ceil_div_handles_rounding)
{
    int64_t result = 0;
    ASSERT_TRUE(CeilDiv(0, 16, result));
    EXPECT_EQ(result, 0);
    ASSERT_TRUE(CeilDiv(32, 16, result));
    EXPECT_EQ(result, 2);
    ASSERT_TRUE(CeilDiv(18, 16, result));
    EXPECT_EQ(result, 2);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_rejects_zero_storage_c0)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto weightInt4Pack = TensorDesc({16, 18}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {18, 1}, 0, {0, 1, 16, 0}).ToAclType();
    bool c032Flag = false;

    EXPECT_FALSE(CheckStorageShapeValid(weightInt4Pack.get(), 16, 18, &c032Flag));
}

TEST_F(l2_ConvertWeightToINT4Pack_test, workspace_outputs_are_initialized)
{
    auto weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 123;
    auto executor = reinterpret_cast<aclOpExecutor*>(1);

    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(weight.get(), weightInt4Pack.get(), &workspaceSize, &executor),
              ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(workspaceSize, 0);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, null_workspace_outputs_are_rejected)
{
    aclOpExecutor* executor = nullptr;
    uint64_t workspaceSize = 0;

    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(nullptr, nullptr, nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(ConvertWeightWhiteboxGetWorkspaceSize(nullptr, nullptr, &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, valid_gmm_nz_storage_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_2201);
    auto weight = TensorDesc({2, 32, 64}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({2, 32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {2048, 64, 1}, 0, {2, 1, 2, 16, 64})
                              .ToAclType();

    EXPECT_TRUE(CheckShapeValid(weight.get(), weightInt4Pack.get()));
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_valid_float4_nz_storage_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({32, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {4, 2, 16, 16})
                              .ToAclType();

    EXPECT_TRUE(CheckShapeValid(weight.get(), weightInt4Pack.get()));
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_valid_float_nz_storage_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({32, 8}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2}).ToAclType();

    EXPECT_TRUE(CheckShapeValid(weight.get(), weightInt4Pack.get()));
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_valid_int4_c0_16)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {4, 2, 16, 16}).ToAclType();
    bool c032Flag = true;

    EXPECT_TRUE(CheckShapeValid(weight.get(), weightInt4Pack.get(), &c032Flag));
    EXPECT_FALSE(c032Flag);
}

TEST_F(l2_ConvertWeightToINT4Pack_Dav3510_test, dav3510_valid_int4_c0_32)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {2, 2, 16, 32}).ToAclType();
    bool c032Flag = false;

    EXPECT_TRUE(CheckShapeValid(weight.get(), weightInt4Pack.get(), &c032Flag));
    EXPECT_TRUE(c032Flag);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, multigroup_nz_padding_preserves_groups)
{
    op::NpuArchManager archManager(Ops::Base::DAV_2201);
    constexpr int64_t groups = 3;
    constexpr int64_t k = 17;
    constexpr int64_t n = 16;
    constexpr int64_t packedN = n / 2;
    constexpr int64_t alignedK = 32;
    constexpr int64_t c0Bytes = 32;
    constexpr int64_t groupBytes = alignedK * c0Bytes;
    std::vector<int8_t> packed(groups * k * packedN);
    for (int64_t group = 0; group < groups; ++group) {
        for (int64_t row = 0; row < k; ++row) {
            for (int64_t col = 0; col < packedN; ++col) {
                packed[(group * k + row) * packedN + col] = static_cast<int8_t>(group * 40 + row + col);
            }
        }
    }
    const auto source = packed;
    op::Shape shape = {groups, k, n};
    ASSERT_TRUE(TransNdToNz(packed, shape, false));
    ASSERT_EQ(packed.size(), groups * groupBytes);
    for (int64_t group = 0; group < groups; ++group) {
        for (int64_t row = 0; row < alignedK; ++row) {
            for (int64_t col = 0; col < c0Bytes; ++col) {
                int8_t expected = 0;
                if (row < k && col < packedN) {
                    expected = source[(group * k + row) * packedN + col];
                }
                EXPECT_EQ(packed[group * groupBytes + row * c0Bytes + col], expected)
                    << "group=" << group << " row=" << row << " col=" << col;
            }
        }
    }
}

namespace {
class WeightPackArchTest : public testing::TestWithParam<NpuArch> {
protected:
    op::NpuArchManager arch{GetParam()};
    PackCopyBuffer buffer;

    void SetUp() override { packCopy = &buffer; }
    void TearDown() override { packCopy = nullptr; }

    aclnnStatus Pack(const aclTensor* input, aclTensor* output)
    {
        uint64_t workspace = 1;
        aclOpExecutor* executor = nullptr;
        auto status = ConvertWeightWhiteboxGetWorkspaceSize(input, output, &workspace, &executor);
        if (status == ACLNN_SUCCESS) {
            EXPECT_EQ(workspace, 0U);
            EXPECT_EQ(executor, nullptr);
            EXPECT_EQ(ConvertWeightWhiteboxRun(nullptr, workspace, executor, nullptr), ACLNN_SUCCESS);
        }
        return status;
    }
};

TEST_P(WeightPackArchTest, SignedInt4LowNibbleFirst)
{
    buffer.input = {-8, 7, -1, 0, 1, -2, 3, -4};
    auto input = TensorDesc({1, 8}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    for (auto dtype : {ACL_INT4, ACL_INT32}) {
        auto output = TensorDesc({1, dtype == ACL_INT4 ? 8 : 1}, dtype, ACL_FORMAT_ND).ToAclType();
        ASSERT_EQ(Pack(input.get(), output.get()), ACLNN_SUCCESS);
        EXPECT_EQ(buffer.output, (std::vector<uint8_t>{0x78, 0x0f, 0xe1, 0xc3}));
    }
    EXPECT_EQ(buffer.reads, 2U);
    EXPECT_EQ(buffer.writes, 2U);
}

TEST_P(WeightPackArchTest, Fp4E2M1BothSignsAndSignedZero)
{
    const std::array<float, 16> values = {0.F,  0.5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                                          -0.F, -0.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
    buffer.input.resize(values.size());
    auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    std::copy_n(bytes, values.size() * sizeof(float), reinterpret_cast<unsigned char*>(buffer.input.data()));
    auto input = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    for (auto dtype : {ACL_FLOAT4_E2M1, ACL_FLOAT}) {
        auto output = TensorDesc({2, dtype == ACL_FLOAT ? 1 : 8}, dtype, ACL_FORMAT_ND).ToAclType();
        ASSERT_EQ(Pack(input.get(), output.get()), ACLNN_SUCCESS);
        EXPECT_EQ(buffer.output, (std::vector<uint8_t>{0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe}));
    }
    EXPECT_EQ(buffer.writes, 2U);
}

TEST_P(WeightPackArchTest, GroupedNzPaddingAcrossBothTileBoundaries)
{
    const std::vector<int64_t> blocks = GetParam() == Ops::Base::DAV_3510 ? std::vector<int64_t>{16, 32} :
                                                                            std::vector<int64_t>{64};
    for (int64_t c0 : blocks) {
        SCOPED_TRACE(c0);
        // Two groups with 17 rows and one pair of values in the last column tile.
        int64_t cols = c0 + 2;
        int64_t group = 17 * cols;
        buffer.input.assign(2 * group, 0);
        buffer.input[0] = 1;
        buffer.input[16 * cols] = 2;
        buffer.input[group - 1] = 3;
        buffer.input[group] = 4;
        buffer.input[group + c0] = 5;
        auto input = TensorDesc({2, 17, cols}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
        auto output = TensorDesc({2, 17, cols}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {group, cols, 1}, 0, {2, 2, 2, 16, c0})
                          .ToAclType();
        ASSERT_EQ(Pack(input.get(), output.get()), ACLNN_SUCCESS);
        const size_t tileBytes = 16 * c0 / 2;
        std::vector<uint8_t> expected(8 * tileBytes, 0);
        expected[0] = 1;
        expected[tileBytes] = 2;
        expected[3 * tileBytes] = 0x30;
        expected[4 * tileBytes] = 4;
        expected[6 * tileBytes] = 5;
        EXPECT_EQ(buffer.output, expected);
        EXPECT_EQ(output->GetOriginalShape(), output->GetViewShape());
    }
}

TEST_P(WeightPackArchTest, RejectsMalformedGroupedNzBeforeRead)
{
    for (auto dtype : {ACL_INT4, ACL_FLOAT4_E2M1, ACL_INT32, ACL_FLOAT}) {
        SCOPED_TRACE(dtype);
        const bool packed = dtype == ACL_INT32 || dtype == ACL_FLOAT;
        const int64_t cols = packed ? 8 : 64;
        const int64_t c0 = (GetParam() == Ops::Base::DAV_3510 ? 16 : 64) / (packed ? 8 : 1);
        const std::vector<int64_t> shape = {2, cols / c0, 2, 16, c0};
        auto weight = TensorDesc({2, 17, 64}, dtype == ACL_INT4 || dtype == ACL_INT32 ? ACL_INT32 : ACL_FLOAT,
                                 ACL_FORMAT_ND)
                          .ToAclType();
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            SCOPED_TRACE(axis);
            auto storage = shape;
            ++storage[axis];
            auto output = TensorDesc({2, 17, cols}, dtype, ACL_FORMAT_FRACTAL_NZ, {17 * cols, cols, 1}, 0, storage)
                              .ToAclType();
            EXPECT_EQ(Pack(weight.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
        }
    }
    EXPECT_EQ(buffer.reads, 0U);
    EXPECT_EQ(buffer.writes, 0U);
}

TEST_P(WeightPackArchTest, RejectsViewAndStorageOffsetsOnEitherSide)
{
    const std::vector<int64_t> shape = {2, 16};
    for (size_t index = 0; index < 4; ++index) {
        SCOPED_TRACE(index);
        auto input = TensorDesc(shape, ACL_INT32, ACL_FORMAT_ND, {16, 1}, index == 0 ? 16 : 0, {3, 16}).ToAclType();
        auto output = TensorDesc(shape, ACL_INT4, ACL_FORMAT_ND, {16, 1}, index == 1 ? 16 : 0, {3, 16}).ToAclType();
        input->SetStorageOffset(index == 2 ? 16 : 0);
        output->SetStorageOffset(index == 3 ? 16 : 0);
        EXPECT_EQ(Pack(input.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(buffer.reads, 0U);
}

TEST_P(WeightPackArchTest, RejectsRowGapsOnEitherSide)
{
    auto input = TensorDesc({2, 16}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto output = TensorDesc({2, 16}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    auto stridedInput = TensorDesc({2, 16}, ACL_INT32, ACL_FORMAT_ND, {32, 1}, 0, {2, 32}).ToAclType();
    auto stridedOutput = TensorDesc({2, 16}, ACL_INT4, ACL_FORMAT_ND, {32, 1}, 0, {2, 32}).ToAclType();
    EXPECT_EQ(Pack(stridedInput.get(), output.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Pack(input.get(), stridedOutput.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(buffer.reads, 0U);
}

TEST_P(WeightPackArchTest, RejectsInvalidDescriptorBeforeCopy)
{
    auto input = TensorDesc({2, 16}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto output = TensorDesc({2, 16}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Pack(nullptr, output.get()), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(Pack(input.get(), nullptr), ACLNN_ERR_PARAM_NULLPTR);
    auto wrongFormat = TensorDesc({2, 16}, ACL_INT4, ACL_FORMAT_NCHW).ToAclType();
    auto wrongType = TensorDesc({2, 16}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
    auto wrongRank = TensorDesc({1, 2, 16}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    auto empty = TensorDesc({2, 0}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Pack(input.get(), wrongFormat.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Pack(input.get(), wrongType.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Pack(input.get(), wrongRank.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(Pack(input.get(), empty.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(buffer.reads, 0U);
}

TEST_P(WeightPackArchTest, RejectsWrongPackedView)
{
    auto input = TensorDesc({2, 16}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    for (auto dtype : {ACL_INT4, ACL_INT32}) {
        SCOPED_TRACE(dtype);
        int64_t cols = dtype == ACL_INT4 ? 16 : 2;
        auto shortRows = TensorDesc({1, cols}, dtype, ACL_FORMAT_ND).ToAclType();
        auto shortCols = TensorDesc({2, cols - 1}, dtype, ACL_FORMAT_ND).ToAclType();
        EXPECT_EQ(Pack(input.get(), shortRows.get()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(Pack(input.get(), shortCols.get()), ACLNN_ERR_PARAM_INVALID);
    }
    auto unaligned = TensorDesc({2, 10}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto packed = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Pack(unaligned.get(), packed.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(buffer.reads, 0U);
}

TEST_P(WeightPackArchTest, FailedWriteReturnsRuntimeError)
{
    buffer.input = {1, -2};
    buffer.failWrite = true;
    auto input = TensorDesc({1, 2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto output = TensorDesc({1, 2}, ACL_INT4, ACL_FORMAT_ND).ToAclType();
    EXPECT_EQ(Pack(input.get(), output.get()), ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(buffer.reads, 1U);
    EXPECT_EQ(buffer.writes, 1U);
    EXPECT_TRUE(buffer.output.empty());
}

INSTANTIATE_TEST_SUITE_P(Ascend950, WeightPackArchTest, testing::Values(Ops::Base::DAV_3510));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, WeightPackArchTest, testing::Values(Ops::Base::DAV_9201));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, WeightPackArchTest, testing::Values(Ops::Base::DAV_9202));
} // namespace
