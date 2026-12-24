/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_foreach_copy_tiling.cpp
 * \brief arch35 (Ascend 950) tiling UT for ForeachCopy.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "ut_op_util.h"
#include "../../../../../foreach_utils/op_kernel/arch35/foreach_flat_tiling_data.h"

using namespace ut_util;

class ForeachCopyArch35TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachCopyArch35TilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachCopyArch35TilingTest TearDown" << std::endl; }
};

static void RunCopyTilingCase(std::initializer_list<int64_t> xShape, ge::DataType xDtype, ge::DataType yDtype,
                              uint64_t expectKey, uint32_t expectBlockDim)
{
    struct ForeachCopyCompileInfo {
    } ci;
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    std::vector<gert::TilingContextPara::TensorDescription> outputs;
    gert::StorageShape shape = {xShape, xShape};
    inputs.emplace_back(shape, xDtype, ge::FORMAT_ND);
    outputs.emplace_back(shape, yDtype, ge::FORMAT_ND);
    gert::TilingContextPara para("ForeachCopy", inputs, outputs, {1}, {1}, &ci, 80, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, expectKey);
    EXPECT_EQ(info.blockNum, expectBlockDim);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 32U);
    ASSERT_GE(info.tilingDataSize, sizeof(ForeachFlatTilingData));
    const auto* tilingData = reinterpret_cast<const ForeachFlatTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_GT(tilingData->tileElems, 0U);
    auto dtypeBytes = [](ge::DataType dtype) { return (dtype == ge::DT_FLOAT) ? 4U : 2U; };
    EXPECT_EQ((static_cast<uint64_t>(tilingData->tileElems) * dtypeBytes(xDtype)) % 32ULL, 0ULL);
    EXPECT_EQ((static_cast<uint64_t>(tilingData->tileElems) * dtypeBytes(yDtype)) % 32ULL, 0ULL);
    EXPECT_EQ(tilingData->tensorDataCountList[0], shape.GetStorageShape().GetShapeSize());
}

TEST_F(ForeachCopyArch35TilingTest, uses_all_80_cores_on_ascend950)
{
    RunCopyTilingCase({100, 640}, ge::DT_FLOAT16, ge::DT_FLOAT16, 1U, 80U);
}

TEST_F(ForeachCopyArch35TilingTest, cast_uses_all_80_cores_on_ascend950)
{
    RunCopyTilingCase({100, 640}, ge::DT_FLOAT, ge::DT_FLOAT16, 13U, 80U);
}

TEST_F(ForeachCopyArch35TilingTest, distributes_256_tensors_across_cores)
{
    struct ForeachCopyCompileInfo {
    } ci;
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    std::vector<gert::TilingContextPara::TensorDescription> outputs;
    for (uint32_t i = 0; i < 256U; ++i) {
        gert::StorageShape shape = {{1}, {1}};
        inputs.emplace_back(shape, ge::DT_FLOAT16, ge::FORMAT_ND);
        outputs.emplace_back(shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    }
    gert::TilingContextPara para("ForeachCopy", inputs, outputs, {256U}, {256U}, &ci, 80, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 1U);
    EXPECT_EQ(info.blockNum, 16U);
    ASSERT_GE(info.tilingDataSize, sizeof(ForeachFlatTilingData));
    const auto* tilingData = reinterpret_cast<const ForeachFlatTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tensorDataCountList[255], 1);
}

TEST_F(ForeachCopyArch35TilingTest, rejects_257_tensors)
{
    struct ForeachCopyCompileInfo {
    } ci;
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    std::vector<gert::TilingContextPara::TensorDescription> outputs;
    for (uint32_t i = 0; i < 257U; ++i) {
        gert::StorageShape shape = {{1}, {1}};
        inputs.emplace_back(shape, ge::DT_FLOAT16, ge::FORMAT_ND);
        outputs.emplace_back(shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    }
    gert::TilingContextPara para("ForeachCopy", inputs, outputs, {257U}, {257U}, &ci, 80, 262144, 4096);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
