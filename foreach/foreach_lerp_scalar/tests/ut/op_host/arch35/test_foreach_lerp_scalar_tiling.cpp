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

gert::TilingContextPara MakePara(size_t tensorCount, ge::DataType x1Dtype, ge::DataType x2Dtype,
                                 ge::DataType weightDtype, ge::DataType outDtype, std::initializer_list<int64_t> x1Dims,
                                 std::initializer_list<int64_t> x2Dims, std::initializer_list<int64_t> weightDims,
                                 std::initializer_list<int64_t> outDims, uint32_t x2Count = 0)
{
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;
    const uint32_t x1Count = static_cast<uint32_t>(tensorCount);
    const uint32_t actualX2 = x2Count == 0 ? x1Count : x2Count;
    for (size_t i = 0; i < tensorCount; ++i) {
        inputs.push_back(Desc(x1Dims, x1Dtype));
    }
    for (uint32_t i = 0; i < actualX2; ++i) {
        inputs.push_back(Desc(x2Dims, x2Dtype));
    }
    inputs.push_back(Desc(weightDims, weightDtype));
    for (size_t i = 0; i < tensorCount; ++i) {
        outputs.push_back(Desc(outDims, outDtype));
    }
    return gert::TilingContextPara("ForeachLerpScalar", inputs, outputs, {x1Count, actualX2, 1U}, {x1Count},
                                   &compileInfo);
}
} // namespace

class ForeachLerpScalarArch35TilingTest : public testing::Test {};

TEST_F(ForeachLerpScalarArch35TilingTest, fp32_success)
{
    ExpectOk(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {4, 4}), kFp32);
}

TEST_F(ForeachLerpScalarArch35TilingTest, fp16_success)
{
    ExpectOk(MakePara(1, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, {4, 4}, {4, 4}, {1}, {4, 4}),
             kFp16);
}

TEST_F(ForeachLerpScalarArch35TilingTest, bf16_success)
{
    ExpectOk(MakePara(1, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, {4, 4}, {4, 4}, {1}, {4, 4}), kBf16);
}

TEST_F(ForeachLerpScalarArch35TilingTest, multi_tensor_success)
{
    ExpectOk(MakePara(2, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {4, 4}), kFp32);
}

TEST_F(ForeachLerpScalarArch35TilingTest, x2_count_mismatch_rejected)
{
    ExpectFail(MakePara(2, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {4, 4}, 1U));
}

TEST_F(ForeachLerpScalarArch35TilingTest, x2_dtype_mismatch_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, unsupported_x_dtype_rejected)
{
    ExpectFail(MakePara(1, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, {4, 4}, {4, 4}, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, x2_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 16};
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, dims, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, input_shape_size_mismatch_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {2, 4}, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, weight_dtype_mismatch_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, weight_shape_size_mismatch_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {2}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, weight_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, dims, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, output_dtype_mismatch_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, {4, 4}, {4, 4}, {1}, {4, 4}));
}

TEST_F(ForeachLerpScalarArch35TilingTest, output_smaller_than_input_rejected)
{
    ExpectFail(MakePara(1, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {4, 4}, {4, 4}, {1}, {2, 2}));
}
