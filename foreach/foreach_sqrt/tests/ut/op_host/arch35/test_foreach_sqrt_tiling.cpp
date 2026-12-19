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
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
}

void ExpectFail(const gert::TilingContextPara& para)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
} // namespace

class ForeachSqrtArch35TilingTest : public testing::Test {};

TEST_F(ForeachSqrtArch35TilingTest, float32_success)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT)}, {Desc({4, 4}, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachSqrtArch35TilingTest, float16_multi_tensor_success)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({2, 3}, ge::DT_FLOAT16), Desc({4, 5}, ge::DT_FLOAT16)},
                                 {Desc({2, 3}, ge::DT_FLOAT16), Desc({4, 5}, ge::DT_FLOAT16)}, {2}, {2}, &compileInfo);
    ExpectOk(para, kFp16);
}

TEST_F(ForeachSqrtArch35TilingTest, bfloat16_success)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_BF16)}, {Desc({4, 4}, ge::DT_BF16)}, {1}, {1},
                                 &compileInfo);
    ExpectOk(para, kBf16);
}

TEST_F(ForeachSqrtArch35TilingTest, zero_element_success)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({0}, ge::DT_FLOAT)}, {Desc({0}, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachSqrtArch35TilingTest, multi_core_split_success)
{
    constexpr uint32_t tensorCount = 70;
    std::vector<TensorDesc> inputs(tensorCount, Desc({1024}, ge::DT_FLOAT));
    std::vector<TensorDesc> outputs(tensorCount, Desc({1024}, ge::DT_FLOAT));
    gert::TilingContextPara para("ForeachSqrt", inputs, outputs, {tensorCount}, {tensorCount}, &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachSqrtArch35TilingTest, output_larger_shape_accepted)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT)}, {Desc({4, 8}, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachSqrtArch35TilingTest, negative_dim_rejected)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({-1, 4}, ge::DT_FLOAT)}, {Desc({-1, 4}, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 4};
    gert::TilingContextPara para("ForeachSqrt", {Desc(dims, ge::DT_FLOAT)}, {Desc(dims, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, mixed_input_dtype_rejected)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT), Desc({4, 4}, ge::DT_FLOAT16)},
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({4, 4}, ge::DT_FLOAT)}, {2}, {2}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, output_dtype_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT)}, {Desc({4, 4}, ge::DT_FLOAT16)}, {1}, {1},
                                 &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, output_count_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT), Desc({4, 4}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT)}, {2}, {1}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, output_rank_over_limit_rejected)
{
    const std::initializer_list<int64_t> dims = {1, 1, 1, 1, 1, 1, 1, 1, 16};
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT)}, {Desc(dims, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachSqrtArch35TilingTest, output_smaller_than_input_rejected)
{
    gert::TilingContextPara para("ForeachSqrt", {Desc({4, 4}, ge::DT_FLOAT)}, {Desc({2, 2}, ge::DT_FLOAT)}, {1}, {1},
                                 &compileInfo);
    ExpectFail(para);
}
