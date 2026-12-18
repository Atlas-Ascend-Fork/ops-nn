/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <acl/acl.h>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_sparse4to2quant_matmul_weight_nz.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

class l2_Sparse4to2QuantMatmul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_Sparse4to2QuantMatmul_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_Sparse4to2QuantMatmul_test TearDown" << endl; }

    static void FillSparse42Weight(std::vector<int8_t>& weight)
    {
        // Pattern 0b0011 has two leading zeros in each group of four.
        for (size_t i = 0; i + 3 < weight.size(); i += 4) {
            weight[i] = 0;
            weight[i + 1] = 0;
            weight[i + 2] = 1;
            weight[i + 3] = 1;
        }
    }

    static auto MakeDescriptor(const std::vector<int64_t>& dims, aclDataType dtype, aclFormat format,
                               const std::vector<int64_t>& storage)
    {
        // These tests return before the launcher, so only descriptors are needed.
        static uint64_t dummy = 0;
        std::vector<int64_t> strides(dims.size(), 1);
        for (size_t i = dims.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * dims[i - 1];
        }
        return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
            aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, format, storage.data(), storage.size(),
                            &dummy),
            aclDestroyTensor);
    }

    static void CheckIndexDescriptor(const TensorDesc& indexDesc, aclnnStatus expected)
    {
        TensorDesc xDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weightDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
        TensorDesc xScaleDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScaleDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc outDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                            INPUT(xDesc, weightDesc, indexDesc, xScaleDesc, weightScaleDesc, nullptr), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    }
};

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_test_normal_case_01)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x_desc = TensorDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({256}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnSparse4to2QuantMatmulWeightNz,
        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, bias_desc),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_test_normal_no_bias)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x_desc = TensorDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, nullptr),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_dtype_x)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x_desc = TensorDesc({64, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, nullptr),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_empty_x)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x_desc = TensorDesc({0, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, nullptr),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_bias_dtype)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x_desc = TensorDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnSparse4to2QuantMatmulWeightNz,
        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, bias_desc),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, validates_weight_format_before_creating_nz_view)
{
    auto check = [](aclFormat format, const std::vector<int64_t>& storage, aclnnStatus expected) {
        SCOPED_TRACE(testing::Message() << format << " " << testing::PrintToString(storage));
        TensorDesc x({64, 512}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weight({256, 256}, ACL_INT8, format, {}, 0, storage);
        TensorDesc index({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
        TensorDesc xScale({64}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScale({256}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out({64, 256}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz, INPUT(x, weight, index, xScale, weightScale, nullptr),
                            OUTPUT(out));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    };
    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        SocVersionManager versionManager(soc);
        const std::vector<int64_t> nzShape{8, 16, 16, 32};
        check(ACL_FORMAT_FRACTAL_NZ, nzShape, ACLNN_SUCCESS);
        check(ACL_FORMAT_ND, nzShape, ACLNN_ERR_PARAM_INVALID);
        check(ACL_FORMAT_NCHW, nzShape, ACLNN_ERR_PARAM_INVALID);
        check(ACL_FORMAT_FRACTAL_NZ, {256, 256}, ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, unsupported_soc)
{
    SocVersionManager versionManager(SocVersion::ASCEND310P);
    TensorDesc x_desc = TensorDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc sparse_weight_desc = TensorDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc index_desc = TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc x_scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc sparse_weight_scale_desc = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                        INPUT(x_desc, sparse_weight_desc, index_desc, x_scale_desc, sparse_weight_scale_desc, nullptr),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_success)
{
    const int64_t n = 128;
    const int64_t k = 512;
    std::vector<int64_t> shapeVec = {n, k};
    std::vector<int8_t> weight(static_cast<size_t>(n * k), 0);
    FillSparse42Weight(weight);
    aclIntArray* shape = aclCreateIntArray(shapeVec.data(), shapeVec.size());
    int8_t* sparseWeight = nullptr;
    int64_t* sparseWeightDims = nullptr;
    uint64_t sparseWeightDimsNum = 0;
    uint8_t* index = nullptr;
    int64_t* indexDims = nullptr;
    uint64_t indexDimsNum = 0;

    EXPECT_EQ(aclnnTransSparse4to2Para(weight.data(), shape, &sparseWeight, &sparseWeightDims, &sparseWeightDimsNum,
                                       &index, &indexDims, &indexDimsNum),
              ACLNN_SUCCESS);
    EXPECT_EQ(sparseWeightDimsNum, 4u);
    EXPECT_EQ(sparseWeightDims[0], 8);
    EXPECT_EQ(sparseWeightDims[1], 8);
    EXPECT_EQ(sparseWeightDims[2], 16);
    EXPECT_EQ(sparseWeightDims[3], 32);
    EXPECT_EQ(indexDimsNum, 4u);
    EXPECT_EQ(indexDims[0], 8);
    EXPECT_EQ(indexDims[1], 8);
    EXPECT_EQ(indexDims[2], 16);
    EXPECT_EQ(indexDims[3], 8);
    free(sparseWeight);
    free(sparseWeightDims);
    free(index);
    free(indexDims);
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_success_small)
{
    const int64_t n = 16;
    const int64_t k = 64;
    std::vector<int64_t> shapeVec = {n, k};
    std::vector<int8_t> weight(static_cast<size_t>(n * k), 0);
    FillSparse42Weight(weight);
    aclIntArray* shape = aclCreateIntArray(shapeVec.data(), shapeVec.size());
    int8_t* sparseWeight = nullptr;
    int64_t* sparseWeightDims = nullptr;
    uint64_t sparseWeightDimsNum = 0;
    uint8_t* index = nullptr;
    int64_t* indexDims = nullptr;
    uint64_t indexDimsNum = 0;

    EXPECT_EQ(aclnnTransSparse4to2Para(weight.data(), shape, &sparseWeight, &sparseWeightDims, &sparseWeightDimsNum,
                                       &index, &indexDims, &indexDimsNum),
              ACLNN_SUCCESS);
    // CeilDiv(CeilDiv(64,32),2)=1, CeilDiv(16,16)=1 → {1,1,16,32}
    EXPECT_EQ(sparseWeightDims[0], 1);
    EXPECT_EQ(sparseWeightDims[1], 1);
    free(sparseWeight);
    free(sparseWeightDims);
    free(index);
    free(indexDims);
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_pads_only_the_tail_of_each_row)
{
    // The final group may be full, partial, or in a new 64-element block.
    for (int64_t k : {8, 10, 64, 65}) {
        SCOPED_TRACE(k);
        const int64_t dims[] = {2, k};
        std::vector<int8_t> weight(2 * k, 0);
        weight[k - 1] = 5;
        weight[k] = 6;
        weight[2 * k - 1] = 7;
        auto* shape = aclCreateIntArray(dims, 2);
        ASSERT_NE(shape, nullptr);
        int8_t* packed = nullptr;
        uint8_t* index = nullptr;
        int64_t* packedDims = nullptr;
        int64_t* indexDims = nullptr;
        uint64_t packedRank = 0;
        uint64_t indexRank = 0;
        const auto ret = aclnnTransSparse4to2Para(weight.data(), shape, &packed, &packedDims, &packedRank, &index,
                                                  &indexDims, &indexRank);
        aclDestroyIntArray(shape);
        ASSERT_EQ(ret, ACLNN_SUCCESS);
        const size_t blocks = (k + 63) / 64;
        std::vector<int8_t> expectedWeight(blocks * 16 * 32, 0);
        std::vector<uint8_t> expectedIndex(blocks * 16 * 8, 0);
        expectedWeight[32] = 6;
        for (size_t row = 0; row < 2; ++row) {
            const size_t lastRow = (blocks - 1) * 16 + row;
            const size_t lastGroup = lastRow * 8 + ((k - 1) % 64) / 8;
            // K=8/64 ends at position 7, K=10 at position 1, K=65 at position 0.
            const bool endOfGroup = k % 8 == 0;
            expectedWeight[lastGroup * 4 + (endOfGroup ? 3 : 0)] = row == 0 ? 5 : 7;
            expectedIndex[lastGroup] = endOfGroup ? 0x80 : (k == 10 ? 0x01 : 0x00);
        }
        EXPECT_TRUE(std::equal(expectedWeight.begin(), expectedWeight.end(), packed));
        EXPECT_TRUE(std::equal(expectedIndex.begin(), expectedIndex.end(), index));
        free(packed);
        free(packedDims);
        free(index);
        free(indexDims);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_null_shape)
{
    int8_t w[8] = {0};
    int8_t* sw = nullptr;
    int64_t* swd = nullptr;
    uint64_t swdn = 0;
    uint8_t* idx = nullptr;
    int64_t* id = nullptr;
    uint64_t idn = 0;
    EXPECT_EQ(aclnnTransSparse4to2Para(w, nullptr, &sw, &swd, &swdn, &idx, &id, &idn), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_null_weight)
{
    std::vector<int64_t> shapeVec = {16, 64};
    aclIntArray* shape = aclCreateIntArray(shapeVec.data(), shapeVec.size());
    int8_t* sw = nullptr;
    int64_t* swd = nullptr;
    uint64_t swdn = 0;
    uint8_t* idx = nullptr;
    int64_t* id = nullptr;
    uint64_t idn = 0;
    EXPECT_EQ(aclnnTransSparse4to2Para(nullptr, shape, &sw, &swd, &swdn, &idx, &id, &idn), ACLNN_ERR_PARAM_NULLPTR);
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_shape_dim)
{
    std::vector<int64_t> shapeVec = {16, 64, 1};
    aclIntArray* shape = aclCreateIntArray(shapeVec.data(), shapeVec.size());
    std::vector<int8_t> weight(16 * 64, 0);
    FillSparse42Weight(weight);
    int8_t* sw = nullptr;
    int64_t* swd = nullptr;
    uint64_t swdn = 0;
    uint8_t* idx = nullptr;
    int64_t* id = nullptr;
    uint64_t idn = 0;
    EXPECT_EQ(aclnnTransSparse4to2Para(weight.data(), shape, &sw, &swd, &swdn, &idx, &id, &idn),
              ACLNN_ERR_PARAM_INVALID);
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_sparsity)
{
    const int64_t n = 16;
    const int64_t k = 64;
    std::vector<int64_t> shapeVec = {n, k};
    std::vector<int8_t> weight(static_cast<size_t>(n * k), 1); // dense → fails SPARSE_MAP
    aclIntArray* shape = aclCreateIntArray(shapeVec.data(), shapeVec.size());
    int8_t* sw = nullptr;
    int64_t* swd = nullptr;
    uint64_t swdn = 0;
    uint8_t* idx = nullptr;
    int64_t* id = nullptr;
    uint64_t idn = 0;
    EXPECT_EQ(aclnnTransSparse4to2Para(weight.data(), shape, &sw, &swd, &swdn, &idx, &id, &idn),
              ACLNN_ERR_PARAM_INVALID);
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_nonpositive_shape)
{
    const std::vector<std::array<int64_t, 2>> invalidShapes = {{-1, 4},
                                                               {-15, 4},
                                                               {-16, 64},
                                                               {16, -1},
                                                               {16, -32},
                                                               {16, -64},
                                                               {0, 8},
                                                               {8, 0},
                                                               {std::numeric_limits<int64_t>::min(), 64},
                                                               {16, std::numeric_limits<int64_t>::min()}};
    for (const auto& dims : invalidShapes) {
        SCOPED_TRACE(::testing::PrintToString(dims));
        aclIntArray* shape = aclCreateIntArray(dims.data(), dims.size());
        ASSERT_NE(shape, nullptr);
        int8_t weight[64] = {0};
        int8_t* sparseWeight = nullptr;
        uint8_t* index = nullptr;
        int64_t* sparseWeightDims = nullptr;
        int64_t* indexDims = nullptr;
        uint64_t sparseWeightDimsNum = 0;
        uint64_t indexDimsNum = 0;
        EXPECT_EQ(aclnnTransSparse4to2Para(weight, shape, &sparseWeight, &sparseWeightDims, &sparseWeightDimsNum,
                                           &index, &indexDims, &indexDimsNum),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(sparseWeight, nullptr);
        EXPECT_EQ(index, nullptr);
        free(sparseWeight);
        free(sparseWeightDims);
        free(index);
        free(indexDims);
        aclDestroyIntArray(shape);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_shape_overflow)
{
    const auto maxDim = std::numeric_limits<int64_t>::max();
    const std::vector<std::array<int64_t, 2>> invalidShapes = {{maxDim, 1}, {1, maxDim}, {1LL << 32, 1LL << 32}};
    for (const auto& dims : invalidShapes) {
        SCOPED_TRACE(::testing::PrintToString(dims));
        aclIntArray* shape = aclCreateIntArray(dims.data(), dims.size());
        ASSERT_NE(shape, nullptr);
        int8_t weight[8] = {0};
        int8_t* sparseWeight = nullptr;
        uint8_t* index = nullptr;
        int64_t* sparseWeightDims = nullptr;
        int64_t* indexDims = nullptr;
        uint64_t sparseWeightDimsNum = 0;
        uint64_t indexDimsNum = 0;
        EXPECT_EQ(aclnnTransSparse4to2Para(weight, shape, &sparseWeight, &sparseWeightDims, &sparseWeightDimsNum,
                                           &index, &indexDims, &indexDimsNum),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(sparseWeight, nullptr);
        EXPECT_EQ(index, nullptr);
        aclDestroyIntArray(shape);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, trans_sparse4to2_para_invalid_null_outputs)
{
    const std::array<int64_t, 2> dims = {16, 64};
    aclIntArray* shape = aclCreateIntArray(dims.data(), dims.size());
    ASSERT_NE(shape, nullptr);
    int8_t weight[8] = {0};
    for (size_t nullArg = 0; nullArg < 6; ++nullArg) {
        SCOPED_TRACE(nullArg);
        int8_t* sparseWeight = nullptr;
        uint8_t* index = nullptr;
        int64_t* sparseWeightDims = nullptr;
        int64_t* indexDims = nullptr;
        uint64_t sparseWeightDimsNum = 0;
        uint64_t indexDimsNum = 0;
        EXPECT_EQ(aclnnTransSparse4to2Para(
                      weight, shape, nullArg == 0 ? nullptr : &sparseWeight, nullArg == 1 ? nullptr : &sparseWeightDims,
                      nullArg == 2 ? nullptr : &sparseWeightDimsNum, nullArg == 3 ? nullptr : &index,
                      nullArg == 4 ? nullptr : &indexDims, nullArg == 5 ? nullptr : &indexDimsNum),
                  ACLNN_ERR_PARAM_NULLPTR);
    }
    aclDestroyIntArray(shape);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_index_view_shape)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    const std::vector<std::vector<int64_t>> invalidShapes = {{256, 32}, {256, 512}, {256, 0},    {256, 1},
                                                             {128, 64}, {64},       {1, 256, 64}};
    for (const auto& dims : invalidShapes) {
        SCOPED_TRACE(::testing::PrintToString(dims));
        CheckIndexDescriptor(TensorDesc(dims, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8}),
                             ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_index_storage_shape)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    const std::vector<std::vector<int64_t>> invalidShapes = {
        {256, 64}, {8, 16, 16}, {8, 16, 16, 8, 1}, {7, 16, 16, 8}, {8, 15, 16, 8}, {8, 16, 15, 8}, {8, 16, 16, 7}};
    for (const auto& dims : invalidShapes) {
        SCOPED_TRACE(::testing::PrintToString(dims));
        CheckIndexDescriptor(TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, dims), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, validates_x_layout_before_launch)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    auto checkX = [](int64_t m, int64_t k, const std::vector<int64_t>& strides, const std::vector<int64_t>& storage,
                     int64_t offset, aclnnStatus expected) {
        SCOPED_TRACE(testing::Message() << "m=" << m << ", k=" << k << ", strides=" << testing::PrintToString(strides)
                                        << ", storage=" << testing::PrintToString(storage) << ", offset=" << offset);
        const int64_t indexK = (k + 7) / 8;
        const int64_t kBlocks = (k + 63) / 64;
        TensorDesc xDesc({m, k}, ACL_INT8, ACL_FORMAT_ND, strides, offset, storage);
        TensorDesc weightDesc({32, indexK * 4}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {kBlocks, 2, 16, 32});
        TensorDesc indexDesc({32, indexK}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {kBlocks, 2, 16, 8});
        TensorDesc xScaleDesc({m}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScaleDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc outDesc({m, 32}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                            INPUT(xDesc, weightDesc, indexDesc, xScaleDesc, weightScaleDesc, nullptr), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    };

    checkX(1, 65535, {65535, 1}, {1, 65535}, 0, ACLNN_SUCCESS);
    checkX(1, 65536, {65536, 1}, {1, 65536}, 0, ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {257, 1}, {16, 257}, 0, ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {512, 2}, {16, 512}, 0, ACLNN_ERR_PARAM_INVALID);
    checkX(63, 4, {8, 2}, {63, 8}, 0, ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {1, 16}, {256, 16}, 0, ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {0, 1}, {1, 256}, 0, ACLNN_ERR_PARAM_INVALID);

    // Extra capacity and an in-bounds offset do not introduce gaps between rows.
    checkX(16, 256, {256, 1}, {17, 256}, 0, ACLNN_SUCCESS);
    checkX(16, 256, {256, 1}, {17, 256}, 256, ACLNN_SUCCESS);
    checkX(16, 256, {256, 1}, {17, 256}, 257, ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {256, 1}, {16, 256}, std::numeric_limits<int64_t>::max(), ACLNN_ERR_PARAM_INVALID);
    checkX(16, 256, {256, 1}, {4096}, 0, ACLNN_SUCCESS);
    checkX(1, 256, {0, 1}, {1, 256}, 0, ACLNN_SUCCESS);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, validates_weight_and_index_views)
{
    auto getStatus = [](int64_t n, const std::vector<int64_t>& strides, int64_t weightOffset = 0,
                        int64_t indexOffset = 0) {
        const int64_t nBlocks = (n + 15) / 16;
        TensorDesc x({64, 65}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weight({n, 36}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, strides, weightOffset, {2, nBlocks, 16, 32});
        TensorDesc index({n, 9}, ACL_UINT8, ACL_FORMAT_ND, {}, indexOffset, {2, nBlocks, 16, 8});
        TensorDesc xScale({64}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScale({n}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out({64, n}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz, INPUT(x, weight, index, xScale, weightScale, nullptr),
                            OUTPUT(out));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        SocVersionManager versionManager(soc);
        // NZ padding leaves room for a row gap without exceeding the required storage shape.
        EXPECT_EQ(getStatus(17, {36, 1}), ACLNN_SUCCESS);
        EXPECT_EQ(getStatus(17, {37, 1}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus(17, {1, 17}), ACLNN_ERR_PARAM_INVALID);
        // Only the inner stride matters for a single row.
        EXPECT_EQ(getStatus(1, {0, 1}), ACLNN_SUCCESS);
        EXPECT_EQ(getStatus(1, {36, 2}), ACLNN_ERR_PARAM_INVALID);
        // A shifted logical view can fit in the padding, but the full packed buffer cannot.
        for (int64_t offset : {-1, 1}) {
            SCOPED_TRACE(offset);
            EXPECT_EQ(getStatus(17, {36, 1}, offset, 0), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(getStatus(17, {36, 1}, 0, offset), ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, validates_scale_and_bias_views)
{
    auto getStatus = [](const TensorDesc& xScale, const TensorDesc& weightScale, const TensorDesc& bias) {
        TensorDesc x({64, 65}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weight({17, 36}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, 16, 32});
        TensorDesc index({17, 9}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {2, 2, 16, 8});
        TensorDesc out({64, 17}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz, INPUT(x, weight, index, xScale, weightScale, bias),
                            OUTPUT(out));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    const TensorDesc xScale({64}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc stridedXScale({64}, ACL_FLOAT, ACL_FORMAT_ND, {2}, 0, {128});
    const TensorDesc weightScale({17}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc stridedWeightScale({17}, ACL_FLOAT, ACL_FORMAT_ND, {2}, 0, {34});
    const TensorDesc bias({17}, ACL_BF16, ACL_FORMAT_ND);
    const TensorDesc stridedBias({17}, ACL_BF16, ACL_FORMAT_ND, {2}, 0, {34});
    const TensorDesc broadcastBias({17}, ACL_BF16, ACL_FORMAT_ND, {0}, 0, {17});

    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        SocVersionManager versionManager(soc);
        EXPECT_EQ(getStatus(xScale, weightScale, bias), ACLNN_SUCCESS);
        EXPECT_EQ(getStatus(stridedXScale, weightScale, bias), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus(xScale, stridedWeightScale, bias), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus(xScale, weightScale, stridedBias), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus(xScale, weightScale, broadcastBias), ACLNN_ERR_PARAM_INVALID);

        // These subviews end exactly at the storage boundary.
        const TensorDesc xScaleView({64}, ACL_FLOAT, ACL_FORMAT_ND, {1}, 1, {65});
        const TensorDesc weightScaleView({17}, ACL_FLOAT, ACL_FORMAT_ND, {1}, 2, {19});
        const TensorDesc biasView({17}, ACL_BF16, ACL_FORMAT_ND, {1}, 3, {20});
        EXPECT_EQ(getStatus(xScaleView, weightScaleView, biasView), ACLNN_SUCCESS);

        for (int64_t offset : std::array<int64_t, 3>{-1, 1, std::numeric_limits<int64_t>::max()}) {
            SCOPED_TRACE(offset);
            const TensorDesc invalidXScale({64}, ACL_FLOAT, ACL_FORMAT_ND, {1}, offset, {64});
            const TensorDesc invalidWeightScale({17}, ACL_FLOAT, ACL_FORMAT_ND, {1}, offset, {17});
            const TensorDesc invalidBias({17}, ACL_BF16, ACL_FORMAT_ND, {1}, offset, {17});
            EXPECT_EQ(getStatus(invalidXScale, weightScale, bias), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(getStatus(xScale, invalidWeightScale, bias), ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(getStatus(xScale, weightScale, invalidBias), ACLNN_ERR_PARAM_INVALID);
        }
        const TensorDesc shortXScale({64}, ACL_FLOAT, ACL_FORMAT_ND, {1}, 0, {63});
        EXPECT_EQ(getStatus(shortXScale, weightScale, bias), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, validates_output_view_before_launch)
{
    auto getStatus = [](const std::vector<int64_t>& strides, int64_t offset, const std::vector<int64_t>& storage,
                        int64_t m = 64) {
        TensorDesc x({m, 65}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weight({17, 36}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, 16, 32});
        TensorDesc index({17, 9}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {2, 2, 16, 8});
        TensorDesc xScale({m}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScale({17}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out({m, 17}, ACL_BF16, ACL_FORMAT_ND, strides, offset, storage);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz, INPUT(x, weight, index, xScale, weightScale, nullptr),
                            OUTPUT(out));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    for (auto soc : {SocVersion::ASCEND910B, SocVersion::ASCEND910_93}) {
        SCOPED_TRACE(static_cast<int>(soc));
        SocVersionManager versionManager(soc);
        EXPECT_EQ(getStatus({17, 1}, 0, {64, 17}), ACLNN_SUCCESS);

        // The stride of a size-one dimension does not affect contiguity.
        EXPECT_EQ(getStatus({0, 1}, 1, {18}, 1), ACLNN_SUCCESS);

        // Reject non-contiguous views even when the storage covers every element.
        EXPECT_EQ(getStatus({18, 1}, 1, {64, 18}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({34, 2}, 0, {64, 34}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({1, 64}, 0, {17, 64}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({17, 2}, 1, {1152}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({0, 2}, 1, {35}, 1), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({18, 1}, 2, {64, 18}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({0, 1}, 0, {64, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({16, 1}, 0, {64, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({17, 0}, 0, {64, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({32, 2}, 0, {64, 34}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({-17, 1}, 0, {64, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({INT64_MAX, 1}, 0, {64, 17}), ACLNN_ERR_PARAM_INVALID);

        // A one-row offset fits exactly. One more element would exceed the allocation.
        EXPECT_EQ(getStatus({17, 1}, 17, {65, 17}), ACLNN_SUCCESS);
        EXPECT_EQ(getStatus({17, 1}, 18, {65, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({17, 1}, -1, {64, 17}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({17, 1}, 0, {64, 16}), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(getStatus({17, 1}, std::numeric_limits<int64_t>::max(), {64, 17}), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_noncontiguous_index)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    CheckIndexDescriptor(TensorDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {128, 2}, 0, {8, 16, 16, 8}),
                         ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_valid_padded_index)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc xDesc({64, 65}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc weightDesc({17, 36}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, 16, 32});
    TensorDesc indexDesc({17, 9}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {2, 2, 16, 8});
    TensorDesc xScaleDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightScaleDesc({17}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc outDesc({64, 17}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                        INPUT(xDesc, weightDesc, indexDesc, xScaleDesc, weightScaleDesc, nullptr), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_null_scales)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc xDesc({64, 512}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc weightDesc({256, 256}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 16, 16, 32});
    TensorDesc indexDesc({256, 64}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {8, 16, 16, 8});
    TensorDesc xScaleDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightScaleDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc outDesc({64, 256}, ACL_BF16, ACL_FORMAT_ND);
    auto noXScale = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                              INPUT(xDesc, weightDesc, indexDesc, nullptr, weightScaleDesc, nullptr), OUTPUT(outDesc));
    auto noWeightScale = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                                   INPUT(xDesc, weightDesc, indexDesc, xScaleDesc, nullptr, nullptr), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(noXScale.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(noWeightScale.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, ascend910B2_invalid_empty_weight)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    const std::vector<std::array<int64_t, 2>> emptyShapes = {{0, 512}, {256, 0}};
    for (const auto& dims : emptyShapes) {
        SCOPED_TRACE(::testing::PrintToString(dims));
        const int64_t n = dims[0];
        const int64_t k = dims[1];
        TensorDesc xDesc({64, k}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc weightDesc({n, k / 2}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {k / 64, n / 16, 16, 32});
        TensorDesc indexDesc({n, k / 8}, ACL_UINT8, ACL_FORMAT_ND, {}, 0, {k / 64, n / 16, 16, 8});
        TensorDesc xScaleDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc weightScaleDesc({n}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc outDesc({64, n}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSparse4to2QuantMatmulWeightNz,
                            INPUT(xDesc, weightDesc, indexDesc, xScaleDesc, weightScaleDesc, nullptr), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_Sparse4to2QuantMatmul_test, rejects_null_workspace_size_or_executor)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    auto x = MakeDescriptor({1, 8}, ACL_INT8, ACL_FORMAT_ND, {1, 8});
    auto weight = MakeDescriptor({1, 4}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1, 16, 32});
    auto index = MakeDescriptor({1, 1}, ACL_UINT8, ACL_FORMAT_ND, {1, 1, 16, 8});
    auto scale = MakeDescriptor({1}, ACL_FLOAT, ACL_FORMAT_ND, {1});
    auto out = MakeDescriptor({1, 1}, ACL_BF16, ACL_FORMAT_ND, {1, 1});
    ASSERT_TRUE(x && weight && index && scale && out);
    auto getStatus = [&](uint64_t* size, aclOpExecutor** executor) {
        return aclnnSparse4to2QuantMatmulWeightNzGetWorkspaceSize(x.get(), weight.get(), index.get(), scale.get(),
                                                                  scale.get(), nullptr, out.get(), size, executor);
    };
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(getStatus(nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(getStatus(&workspaceSize, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_Sparse4to2QuantMatmul_test, rejects_dimensions_outside_supported_ranges)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    for (const auto& dims : std::vector<std::array<int64_t, 4>>{{2147483648LL, 1, 8, 4},
                                                                {1, 2147483648LL, 8, 4},
                                                                {4294967296LL, 1, 8, 4},
                                                                {1, 4294967296LL, 8, 4},
                                                                {1, 1, 65536, 32768},
                                                                {1, 1, 8, 65536},
                                                                {1, 1, std::numeric_limits<int64_t>::max(), 4},
                                                                {1, 1, 8, std::numeric_limits<int64_t>::max()}}) {
        const int64_t m = dims[0];
        const int64_t n = dims[1];
        const int64_t k = dims[2];
        const int64_t weightK = dims[3];
        const int64_t kBlocks = weightK <= 65535 ? (weightK + 31) / 32 : 1;
        SCOPED_TRACE(testing::PrintToString(dims));
        auto x = MakeDescriptor({m, k}, ACL_INT8, ACL_FORMAT_ND, {m, k});
        auto weight = MakeDescriptor({n, weightK}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {kBlocks, (n + 15) / 16, 16, 32});
        auto index = MakeDescriptor({n, 1}, ACL_UINT8, ACL_FORMAT_ND, {kBlocks, (n + 15) / 16, 16, 8});
        auto xScale = MakeDescriptor({m}, ACL_FLOAT, ACL_FORMAT_ND, {m});
        auto weightScale = MakeDescriptor({n}, ACL_FLOAT, ACL_FORMAT_ND, {n});
        auto out = MakeDescriptor({m, n}, ACL_BF16, ACL_FORMAT_ND, {m, n});
        ASSERT_NE(x.get(), nullptr);
        ASSERT_NE(weight.get(), nullptr);
        ASSERT_NE(index.get(), nullptr);
        ASSERT_NE(xScale.get(), nullptr);
        ASSERT_NE(weightScale.get(), nullptr);
        ASSERT_NE(out.get(), nullptr);
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnSparse4to2QuantMatmulWeightNzGetWorkspaceSize(x.get(), weight.get(), index.get(), xScale.get(),
                                                                     weightScale.get(), nullptr, out.get(),
                                                                     &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
}
