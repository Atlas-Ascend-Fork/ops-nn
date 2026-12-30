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
 * \file test_lp_norm_reduce_tiling.cpp
 * \brief LpNormReduce arch35 Tiling UT（标准 Host UT runner）
 *
 * 通过 TilingContextPara 调用注册的 TilingFuncLpNormReduce，覆盖：
 *   - axes 归一化：负轴、重复轴、空 axes（全归约）
 *   - keepdim 对输出 shape 的影响
 *   - ±inf 哨兵：非空归约域放行、空归约域拒绝
 *   - 空 tensor 分类：EMPTY_A / EMPTY_R 均走 tilingKey=2，并用 usedCoreNum/aTotal 区分
 *   - isSimtPower 路由：p ∈ [256, 2^31) → simt 实例（base=4 / group=5），边界
 *     含 256 不含 2^31-1 哨兵；区间外（255 / 2^31 / ±inf）走干净实例
 *   - group 分支：大 R（多块分核）isGroup=1 → key=1，叠 simt → key=5
 *   - 非法输入：负 p、axes 越界、rank>8、动态维、输出 dtype 不一致
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../../../tests/ut/common/any_value.h"
#include "norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.h"

namespace {

struct LpNormReduceUtCompileInfo {
    uint64_t coreNum = 64;
    uint64_t ubSize = 262144;
};
LpNormReduceUtCompileInfo g_compileInfo;

constexpr int64_t kPosInf = 2147483647LL;
constexpr int64_t kNegInf = -2147483648LL;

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

std::vector<OpAttr> MakeAttrs(int64_t p, const std::vector<int64_t>& axes, bool keepdim)
{
    return {OpAttr("p", Ops::NN::AnyValue::CreateFrom<int64_t>(p)),
            OpAttr("axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axes)),
            OpAttr("keepdim", Ops::NN::AnyValue::CreateFrom<bool>(keepdim)),
            OpAttr("epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-12f))};
}

gert::TilingContextPara MakePara(const std::vector<int64_t>& xDims, const std::vector<int64_t>& yDims,
                                 ge::DataType xDtype, ge::DataType yDtype, std::vector<OpAttr> attrs)
{
    return gert::TilingContextPara("LpNormReduce", {{MakeShape(xDims), xDtype, ge::FORMAT_ND}},
                                   {{MakeShape(yDims), yDtype, ge::FORMAT_ND}}, std::move(attrs), &g_compileInfo, 64U,
                                   262144U);
}

gert::TilingContextPara MakePara(const std::vector<int64_t>& xDims, const std::vector<int64_t>& yDims,
                                 ge::DataType dtype, std::vector<OpAttr> attrs)
{
    return MakePara(xDims, yDims, dtype, dtype, std::move(attrs));
}

class LpNormReduceTiling : public testing::Test {};

} // namespace

TEST_F(LpNormReduceTiling, ReduceLastAxis)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(2, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_GE(info.blockNum, 1U);
    EXPECT_FALSE(info.workspaceSizes.empty());
}

TEST_F(LpNormReduceTiling, EmptyAxesMeansFullReduce)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {}, ge::DT_FLOAT, MakeAttrs(2, {}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, KeepdimRetainsUnitDim)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 1, 4}, ge::DT_FLOAT, MakeAttrs(2, {1}, true)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, DuplicateAxesAreDeduplicated)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(2, {-1, -1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, PositiveInfinityOnNonEmptyAxisSucceeds)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3}, {2}, ge::DT_FLOAT, MakeAttrs(kPosInf, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, NegativeInfinityOnNonEmptyAxisSucceeds)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3}, {2}, ge::DT_FLOAT, MakeAttrs(kNegInf, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

// ---------------------------------------------------------------------------
// isSimtPower 路由（tilingKey bit2）：p ∈ [256, INF_POS_SENTINEL) 走 simt 专用
// 实例（base→4 / group→5），区间外走干净实例（base→0 / group→1）。
// 与 kernel 侧 IntegerPowerTile 触发区间、HUGE_FINITE_P_THRESHOLD(2^31) 降级
// 判定严格一致（arch35/lp_norm_reduce_base.h PreElewiseVf）。
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceTiling, SimtPowerRoutesToSimtEntry)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(512, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 4U);
}

TEST_F(LpNormReduceTiling, SimtPowerLowerBoundaryIncluded)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(256, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 4U);
}

TEST_F(LpNormReduceTiling, SimtPowerBelowLowerBoundaryStaysClean)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(255, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, SimtPowerUpperBoundaryExcluded)
{
    // 2^31-2 = 区间内最大值；再大一步（kPosInf 哨兵 / 2^31）都落回干净实例
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(2147483646LL, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 4U);
}

TEST_F(LpNormReduceTiling, HugeFinitePAboveSimtRangeStaysClean)
{
    // p=2^31（HUGE_FINITE_P_THRESHOLD）：套件 p≥2^31 用例的实际路径——比较分类
    // 降级，不走 simt 实例
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 3, 4}, {2, 3}, ge::DT_FLOAT, MakeAttrs(2147483648LL, {-1}, false)), info));
    EXPECT_EQ(info.tilingKey, 0U);
}

TEST_F(LpNormReduceTiling, GroupLargeRUsesGroupKey)
{
    // R=64×224=14336 需多块分核 → isGroup=1（group 分支 key=1，SyncAll 2D 分核）
    TilingInfo info;
    ASSERT_TRUE(
        ExecuteTiling(MakePara({2, 64, 224, 224}, {2, 1, 1, 224}, ge::DT_FLOAT, MakeAttrs(2, {1, 2}, true)), info));
    EXPECT_EQ(info.tilingKey, 1U);
}

TEST_F(LpNormReduceTiling, GroupLargeRWithSimtPowerUsesSimtGroupKey)
{
    // 同一 group 几何 + p ∈ [256, 2^31) → group+simt 实例（key=5）
    TilingInfo info;
    ASSERT_TRUE(
        ExecuteTiling(MakePara({2, 64, 224, 224}, {2, 1, 1, 224}, ge::DT_FLOAT, MakeAttrs(512, {1, 2}, true)), info));
    EXPECT_EQ(info.tilingKey, 5U);
}

TEST_F(LpNormReduceTiling, EmptyAReducesToEmptyOutput)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({0, 3}, {0}, ge::DT_FLOAT, MakeAttrs(2, {1}, false)), info));
    EXPECT_EQ(info.tilingKey, 2U);
    const auto* emptyTilingData = reinterpret_cast<const LpNormReduceEmptyTilingData*>(info.tilingData.get());
    ASSERT_NE(emptyTilingData, nullptr);
    // EMPTY_A 无需写出：usedCoreNum=0，kernel 全核早退。
    EXPECT_EQ(emptyTilingData->usedCoreNum, 0);
    EXPECT_EQ(emptyTilingData->aTotal, 0);
}

TEST_F(LpNormReduceTiling, EmptyRReducesToEmptyReduction)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakePara({2, 0}, {2}, ge::DT_FLOAT, MakeAttrs(2, {1}, false)), info));
    EXPECT_EQ(info.tilingKey, 2U);
    const auto* emptyTilingData = reinterpret_cast<const LpNormReduceEmptyTilingData*>(info.tilingData.get());
    ASSERT_NE(emptyTilingData, nullptr);
    // EMPTY_R 需要向非空输出写归约初值：aTotal 为 A 轴元素数，usedCoreNum>0。
    EXPECT_EQ(emptyTilingData->aTotal, 2);
    EXPECT_GT(emptyTilingData->usedCoreNum, 0);
}

TEST_F(LpNormReduceTiling, NegativePFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, 3}, {2}, ge::DT_FLOAT, MakeAttrs(-1, {-1}, false)), info));
}

TEST_F(LpNormReduceTiling, AxisOutOfRangeFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, 3}, {2}, ge::DT_FLOAT, MakeAttrs(2, {2}, false)), info));
}

TEST_F(LpNormReduceTiling, InfinityOnEmptyReductionAxisFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, 0, 4}, {2, 4}, ge::DT_FLOAT, MakeAttrs(kPosInf, {1}, false)), info));
}

TEST_F(LpNormReduceTiling, OutputDtypeMismatchFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, 3}, {2}, ge::DT_FLOAT, ge::DT_FLOAT16, MakeAttrs(2, {-1}, false)), info));
}

TEST_F(LpNormReduceTiling, RankAboveLimitFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(
        MakePara({1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT, MakeAttrs(2, {0}, false)), info));
}

TEST_F(LpNormReduceTiling, DynamicDimFails)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakePara({2, -1}, {2}, ge::DT_FLOAT, MakeAttrs(2, {1}, false)), info));
}
