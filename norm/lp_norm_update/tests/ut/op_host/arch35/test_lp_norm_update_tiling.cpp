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
 * \file test_lp_norm_update_tiling.cpp
 * \brief LpNormUpdate arch35 Tiling UT（标准 Host UT runner）
 *
 * 通过 TilingContextPara 调用注册的 LpNormUpdateTilingFunc，覆盖：
 *   - p 分派：0/1/±inf → identity，2 → sqrt，-1 → reciprocal，-2 → rsqrt，其他 → power
 *   - epsEff 自适应：FP16 小 epsilon 提升到 1e-7，FP32 保持原值
 *   - 空 tensor：blockDim=1、totalNum=0
 *   - 非法输入：缺 p、epsilon<0、dtype/format/rank/numel 不合法
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../../../tests/ut/common/any_value.h"
#include "norm/lp_norm_update/op_kernel/arch35/lp_norm_update_tiling_data.h"
#include "norm/lp_norm_update/op_kernel/arch35/lp_norm_update_tiling_key.h"

namespace {

struct LpNormUpdateUtCompileInfo {
    int64_t placeholder = 0;
};
LpNormUpdateUtCompileInfo g_compileInfo;

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

using OpAttr = gert::TilingContextPara::OpAttr;
using TensorDescription = gert::TilingContextPara::TensorDescription;

std::vector<OpAttr> DefaultAttrs(int64_t p = 2, float epsilon = 1e-12f)
{
    return {OpAttr("p", Ops::NN::AnyValue::CreateFrom<int64_t>(p)),
            OpAttr("epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon))};
}

gert::TilingContextPara MakePara(const std::vector<int64_t>& xDims, const std::vector<int64_t>& yDims,
                                 ge::DataType dtype, std::vector<OpAttr> attrs)
{
    return gert::TilingContextPara("LpNormUpdate", {{MakeShape(xDims), dtype, ge::FORMAT_ND}},
                                   {{MakeShape(yDims), dtype, ge::FORMAT_ND}}, std::move(attrs), &g_compileInfo, 64U,
                                   262144U);
}

gert::TilingContextPara MakeParaWithFormat(const std::vector<int64_t>& xDims, const std::vector<int64_t>& yDims,
                                           ge::DataType dtype, ge::Format format, std::vector<OpAttr> attrs)
{
    return gert::TilingContextPara("LpNormUpdate",
                                   {TensorDescription(MakeShape(xDims), dtype, format, false, nullptr, format)},
                                   {TensorDescription(MakeShape(yDims), dtype, format, false, nullptr, format)},
                                   std::move(attrs), &g_compileInfo, 64U, 262144U);
}

class LpNormUpdateTiling : public testing::Test {};

} // namespace

TEST_F(LpNormUpdateTiling, P2Fp32UsesSqrtPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({1024, 1024}, {1024, 1024}, ge::DT_FLOAT, DefaultAttrs(2)), info));

    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0U);
    EXPECT_GE(info.blockNum, 1U);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_SQRT));

    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->totalNum, 1024 * 1024);
    EXPECT_FLOAT_EQ(tilingData->invP, 0.5f);
    EXPECT_FLOAT_EQ(tilingData->epsEff, 1e-12f);
    EXPECT_GT(tilingData->blockFactor, 0);
    EXPECT_GT(tilingData->ubFactor, 0);
}

TEST_F(LpNormUpdateTiling, P1Fp16UsesIdentityPathAndRaisesEpsEff)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({1024, 1024}, {1024, 1024}, ge::DT_FLOAT16, DefaultAttrs(1, 1e-12f)), info));

    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_IDENTITY));
    EXPECT_FLOAT_EQ(tilingData->invP, 0.0f);
    // FP16 下 epsilon=1e-12 非零但 <=1e-7，自适应为 1e-7
    EXPECT_FLOAT_EQ(tilingData->epsEff, 1e-7f);
}

TEST_F(LpNormUpdateTiling, P0UsesIdentityPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(0)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_IDENTITY));
    EXPECT_FLOAT_EQ(tilingData->invP, 0.0f);
}

TEST_F(LpNormUpdateTiling, PPosInfUsesIdentityPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(2147483647)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_IDENTITY));
    EXPECT_FLOAT_EQ(tilingData->invP, 0.0f);
}

TEST_F(LpNormUpdateTiling, PNegInfUsesIdentityPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(-2147483648LL)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_IDENTITY));
    EXPECT_FLOAT_EQ(tilingData->invP, 0.0f);
}

TEST_F(LpNormUpdateTiling, PMinusOneUsesReciprocalPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(-1)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_RECIPROCAL));
    EXPECT_FLOAT_EQ(tilingData->invP, -1.0f);
}

TEST_F(LpNormUpdateTiling, PMinusTwoUsesRsqrtPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(-2)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_RSQRT));
    EXPECT_FLOAT_EQ(tilingData->invP, -0.5f);
}

TEST_F(LpNormUpdateTiling, POtherFiniteUsesPowerPath)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(3)), info));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_POWER));
    EXPECT_FLOAT_EQ(tilingData->invP, 1.0f / 3.0f);
}

TEST_F(LpNormUpdateTiling, EmptyTensorSetsBlockDimOne)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({0}, {0}, ge::DT_FLOAT, DefaultAttrs(2)), info));
    EXPECT_EQ(info.blockNum, 1U);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(TILING_KEY_SQRT));
    const auto* tilingData = reinterpret_cast<const LpNormUpdateTilingData*>(info.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->totalNum, 0);
}

TEST_F(LpNormUpdateTiling, MissingPAttrFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, {}), info));
}

TEST_F(LpNormUpdateTiling, NegativeEpsilonFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_FLOAT, DefaultAttrs(2, -1.0f)), info));
}

TEST_F(LpNormUpdateTiling, UnsupportedDtypeFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({256, 8}, {256, 8}, ge::DT_BF16, DefaultAttrs(2)), info));
}

TEST_F(LpNormUpdateTiling, NonNdFormatFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(
        MakeParaWithFormat({2, 3, 4, 5}, {2, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW, DefaultAttrs(2)), info));
}

TEST_F(LpNormUpdateTiling, RankAboveLimitFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(
        MakePara({1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT, DefaultAttrs(2)), info));
}

TEST_F(LpNormUpdateTiling, InputOutputNumelMismatchFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, 3}, {5}, ge::DT_FLOAT, DefaultAttrs(2)), info));
}
