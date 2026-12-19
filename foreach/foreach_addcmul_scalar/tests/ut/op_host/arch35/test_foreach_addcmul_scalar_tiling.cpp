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
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {
constexpr uint64_t kFp16 = 10001;
constexpr uint64_t kFp32 = 10002;
constexpr uint64_t kInt32 = 10003;
constexpr uint64_t kBf16 = 10004;
using TensorDesc = gert::TilingContextPara::TensorDescription;

TensorDesc Desc(std::initializer_list<int64_t> dims, ge::DataType dtype)
{
    return {gert::StorageShape(dims, dims), dtype, ge::FORMAT_ND};
}

int compileInfo = 0;

void ExpectOk(const gert::TilingContextPara& para, uint64_t key)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, key);
}

void ExpectFail(const gert::TilingContextPara& para)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

gert::TilingContextPara MakeSingleTensorPara(const char* opName, size_t tensorCount, ge::DataType x1Dtype,
                                             ge::DataType x2Dtype, ge::DataType x3Dtype, ge::DataType scalarDtype,
                                             ge::DataType outDtype, std::initializer_list<int64_t> x1Dims,
                                             std::initializer_list<int64_t> x2Dims,
                                             std::initializer_list<int64_t> x3Dims,
                                             std::initializer_list<int64_t> scalarDims,
                                             std::initializer_list<int64_t> outDims, uint32_t x2Count = 0,
                                             uint32_t x3Count = 0)
{
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;
    for (size_t i = 0; i < tensorCount; ++i) {
        inputs.push_back(Desc(x1Dims, x1Dtype));
    }
    const uint32_t x1Count = static_cast<uint32_t>(tensorCount);
    const uint32_t actualX2 = x2Count == 0 ? x1Count : x2Count;
    const uint32_t actualX3 = x3Count == 0 ? x1Count : x3Count;
    for (uint32_t i = 0; i < actualX2; ++i) {
        inputs.push_back(Desc(x2Dims, x2Dtype));
    }
    for (uint32_t i = 0; i < actualX3; ++i) {
        inputs.push_back(Desc(x3Dims, x3Dtype));
    }
    inputs.push_back(Desc(scalarDims, scalarDtype));
    for (size_t i = 0; i < tensorCount; ++i) {
        outputs.push_back(Desc(outDims, outDtype));
    }
    return gert::TilingContextPara(opName, inputs, outputs, {x1Count, actualX2, actualX3, 1U}, {x1Count}, &compileInfo);
}
} // namespace

class ForeachAddcmulScalarArch35TilingTest : public testing::Test {};

TEST_F(ForeachAddcmulScalarArch35TilingTest, fp32_success)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectOk(para, kFp32);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, fp16_success)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                     ge::DT_FLOAT16, ge::DT_FLOAT16, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectOk(para, kFp16);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, bf16_success)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT,
                                     ge::DT_BF16, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectOk(para, kBf16);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, int32_success)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                     ge::DT_INT32, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectOk(para, kInt32);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, multi_tensor_success)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 2, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectOk(para, kFp32);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x2_count_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 2, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4}, 1U);
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x3_count_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 2, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4}, 0U, 1U);
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x2_dtype_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT,
                                     ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x3_dtype_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16,
                                     ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x2_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 16};
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, dims, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, x3_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 16};
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, dims, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, input_shape_size_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {2, 4}, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, scalar_dtype_comb_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT16, ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, scalar_shape_size_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {2}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, scalar_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, dims, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, negative_dim_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {-1, 4}, {-1, 4}, {-1, 4}, {1}, {-1, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, output_dtype_mismatch_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT16, {4, 4}, {4, 4}, {4, 4}, {1}, {4, 4});
    ExpectFail(para);
}

TEST_F(ForeachAddcmulScalarArch35TilingTest, output_smaller_than_input_rejected)
{
    auto para = MakeSingleTensorPara("ForeachAddcmulScalar", 1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                     ge::DT_FLOAT, {4, 4}, {4, 4}, {4, 4}, {1}, {2, 2});
    ExpectFail(para);
}
