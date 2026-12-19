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
} // namespace

class ForeachMulScalarListArch35TilingTest : public testing::Test {};

TEST_F(ForeachMulScalarListArch35TilingTest, fp32_success)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_FLOAT), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT)}, {1, 1}, {1}, &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachMulScalarListArch35TilingTest, fp16_success)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_FLOAT16), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT16)}, {1, 1}, {1}, &compileInfo);
    ExpectOk(para, kFp16);
}

TEST_F(ForeachMulScalarListArch35TilingTest, bf16_success)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_BF16), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_BF16)}, {1, 1}, {1}, &compileInfo);
    ExpectOk(para, kBf16);
}

TEST_F(ForeachMulScalarListArch35TilingTest, int32_success)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_INT32), Desc({1}, ge::DT_INT64)},
                                 {Desc({4, 4}, ge::DT_INT32)}, {1, 1}, {1}, &compileInfo);
    ExpectOk(para, kInt32);
}

TEST_F(ForeachMulScalarListArch35TilingTest, multi_tensor_success)
{
    gert::TilingContextPara para("ForeachMulScalarList",
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({8, 8}, ge::DT_FLOAT), Desc({2}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({8, 8}, ge::DT_FLOAT)}, {2, 1}, {2}, &compileInfo);
    ExpectOk(para, kFp32);
}

TEST_F(ForeachMulScalarListArch35TilingTest, fp32_scalar_dtype_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_FLOAT), Desc({1}, ge::DT_FLOAT16)},
                                 {Desc({4, 4}, ge::DT_FLOAT)}, {1, 1}, {1}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachMulScalarListArch35TilingTest, fp16_scalar_dtype_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_FLOAT16), Desc({1}, ge::DT_INT64)},
                                 {Desc({4, 4}, ge::DT_FLOAT16)}, {1, 1}, {1}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachMulScalarListArch35TilingTest, int32_scalar_dtype_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_INT32), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_INT32)}, {1, 1}, {1}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachMulScalarListArch35TilingTest, scalar_size_mismatch_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList",
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({8, 8}, ge::DT_FLOAT), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({8, 8}, ge::DT_FLOAT)}, {2, 1}, {2}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachMulScalarListArch35TilingTest, mixed_input_dtype_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList",
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({4, 4}, ge::DT_FLOAT16), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({4, 4}, ge::DT_FLOAT), Desc({4, 4}, ge::DT_FLOAT)}, {2, 1}, {2}, &compileInfo);
    ExpectFail(para);
}

TEST_F(ForeachMulScalarListArch35TilingTest, output_smaller_than_input_rejected)
{
    gert::TilingContextPara para("ForeachMulScalarList", {Desc({4, 4}, ge::DT_FLOAT), Desc({1}, ge::DT_FLOAT)},
                                 {Desc({2, 2}, ge::DT_FLOAT)}, {1, 1}, {1}, &compileInfo);
    ExpectFail(para);
}
