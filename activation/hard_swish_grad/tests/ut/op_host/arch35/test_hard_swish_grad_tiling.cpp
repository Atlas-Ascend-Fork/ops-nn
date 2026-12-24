/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/hard_swish_grad_tiling_arch35.h"
#include "../../../../op_kernel/arch35/hard_swish_grad_tiling_data.h"

using namespace ge;
using namespace gert;
using optiling::HardSwishGradCompileInfo;

namespace {
gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::TilingContextPara MakeTilingPara(const std::vector<int64_t>& dims, ge::DataType dtype,
                                       HardSwishGradCompileInfo* compileInfo, uint64_t coreNum = 64,
                                       uint64_t ubSize = 262144)
{
    auto shape = MakeStorageShape(dims);
    return gert::TilingContextPara("HardSwishGrad",
                                   {
                                       {shape, dtype, ge::FORMAT_ND},
                                       {shape, dtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {shape, dtype, ge::FORMAT_ND},
                                   },
                                   compileInfo, coreNum, ubSize);
}

const HardSwishGradTilingData* GetTilingData(const TilingInfo& info)
{
    if (info.tilingData == nullptr || info.tilingDataSize < sizeof(HardSwishGradTilingData)) {
        return nullptr;
    }
    return reinterpret_cast<const HardSwishGradTilingData*>(info.tilingData.get());
}
} // namespace

class HardSwishGradTilingArch35Test : public testing::Test {
protected:
    HardSwishGradCompileInfo compileInfo_;
};

TEST_F(HardSwishGradTilingArch35Test, fp32_single_buffer)
{
    auto para = MakeTilingPara({2, 3}, ge::DT_FLOAT, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 6U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 6);
    EXPECT_EQ(tiling->blockFactor, 1);
    EXPECT_EQ(tiling->ubFactor, 13056);
}

TEST_F(HardSwishGradTilingArch35Test, fp32_double_buffer)
{
    auto para = MakeTilingPara({2048}, ge::DT_FLOAT, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 64U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 2048);
    EXPECT_EQ(tiling->blockFactor, 32);
    EXPECT_EQ(tiling->ubFactor, 8192);
}

TEST_F(HardSwishGradTilingArch35Test, fp16_single_buffer)
{
    auto para = MakeTilingPara({2, 3}, ge::DT_FLOAT16, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 6U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 6);
    EXPECT_EQ(tiling->blockFactor, 1);
    EXPECT_EQ(tiling->ubFactor, 16384);
}

TEST_F(HardSwishGradTilingArch35Test, bf16_double_buffer)
{
    auto para = MakeTilingPara({2048}, ge::DT_BF16, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 64U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 2048);
    EXPECT_EQ(tiling->blockFactor, 32);
    EXPECT_EQ(tiling->ubFactor, 11904);
}

TEST_F(HardSwishGradTilingArch35Test, scalar_input_uses_vector_one_shape)
{
    auto para = MakeTilingPara({}, ge::DT_FLOAT, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 1U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 1);
    EXPECT_EQ(tiling->blockFactor, 1);
}

TEST_F(HardSwishGradTilingArch35Test, zero_element_input_keeps_valid_block_dim)
{
    auto para = MakeTilingPara({0, 3}, ge::DT_FLOAT, &compileInfo_);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));

    EXPECT_EQ(info.blockNum, 1U);
    auto tiling = GetTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalNum, 0);
    EXPECT_EQ(tiling->blockFactor, 0);
    EXPECT_EQ(tiling->ubFactor, 0);
}

TEST_F(HardSwishGradTilingArch35Test, shape_mismatch_rejected)
{
    auto gradShape = MakeStorageShape({2, 3});
    auto selfShape = MakeStorageShape({2, 4});
    auto outShape = MakeStorageShape({2, 3});
    gert::TilingContextPara para("HardSwishGrad",
                                 {
                                     {gradShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {selfShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {outShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 &compileInfo_);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(HardSwishGradTilingArch35Test, unsupported_dtype_rejected)
{
    auto para = MakeTilingPara({2, 3}, ge::DT_INT32, &compileInfo_);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(HardSwishGradTilingArch35Test, zero_core_num_rejected)
{
    auto para = MakeTilingPara({2, 3}, ge::DT_FLOAT, &compileInfo_, 0);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(HardSwishGradTilingArch35Test, zero_ub_size_rejected)
{
    auto para = MakeTilingPara({2, 3}, ge::DT_FLOAT, &compileInfo_, 64, 0);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
