/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <gtest/gtest.h>

#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/unique_sort_tiling.h"
#include "../../../../op_kernel/arch35/unique_with_counts_and_sorting_tiling_data.h"
#include "../../../../op_kernel/arch35/unique_with_counts_and_sorting_tiling_key.h"

namespace {
constexpr uint64_t CORE_COUNT = 64;
constexpr uint64_t UB_BYTES = 262144;
constexpr int64_t SIMT_RESERVE_BYTES = 32768;
constexpr int64_t SINGLE_CORE_LIMIT = 8192;
constexpr int64_t COMPACT_MIN_ELEMENTS = 65536;
constexpr int64_t LARGE_COUNT = 1000000;
constexpr int64_t VALUE_BUFFER_COUNT = 2;
constexpr int64_t COUNT_BUFFER_COUNT = 2;
constexpr int64_t RADIX_BINS = 256;
constexpr int64_t SHAPE_ELEMENTS = 27;
constexpr size_t VALUES_OUTPUT = 0;
// Fixed AscendC all-core-sync reservation that must no longer be added to the workspace.
constexpr uint64_t LEGACY_SYSTEM_WORKSPACE_BYTES = 16UL * 1024UL * 1024UL;
struct CompileInfo {};
CompileInfo g_compileInfo;

class UniqueWithCountsAndSortingTilingTest : public testing::Test {
protected:
    void SetUp() override
    {
        previousPlatform_ = platform_ascendc::PlatformAscendCManager::platformInfo;
        ASSERT_EQ(fe::PlatformInfoManager::GeInstance().InitializePlatformInfo(), ge::GRAPH_SUCCESS);
        platformInfo_.Init();
        fe::OptionalInfos optionalInfo;
        optionalInfo.Init();
        ASSERT_EQ(
            fe::PlatformInfoManager::GeInstance().GetPlatformInfos("Ascend950DT_9574", platformInfo_, optionalInfo),
            ge::GRAPH_SUCCESS);
        ASSERT_EQ(platform_.GetCurNpuArch(), NpuArch::DAV_3510);
        // Use the repository UT's -fno-access-control to scope the external API platform to this test.
        // GetInstance initialization may already have cached failure in a preceding suite.
        platform_ascendc::PlatformAscendCManager::platformInfo = &platform_;
        ASSERT_EQ(platform_ascendc::PlatformAscendCManager::GetInstance(), &platform_);
    }

    void TearDown() override { platform_ascendc::PlatformAscendCManager::platformInfo = previousPlatform_; }

private:
    fe::PlatFormInfos platformInfo_;
    platform_ascendc::PlatformAscendC platform_{&platformInfo_};
    platform_ascendc::PlatformAscendC* previousPlatform_ = nullptr;
};

gert::TilingContextPara MakeContext(int64_t count, ge::DataType dtype, uint64_t ub = UB_BYTES)
{
    const gert::StorageShape input{{count}, {count}};
    const gert::StorageShape placeholder{{0}, {0}};
    return gert::TilingContextPara("UniqueWithCountsAndSorting", {{input, dtype, ge::FORMAT_ND}},
                                   {{input, dtype, ge::FORMAT_ND},
                                    {placeholder, ge::DT_INT64, ge::FORMAT_ND},
                                    {placeholder, ge::DT_INT64, ge::FORMAT_ND}},
                                   {{"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                    {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                    {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                    {"out_idx", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT64)}},
                                   &g_compileInfo, CORE_COUNT, ub);
}

TEST_F(UniqueWithCountsAndSortingTilingTest, KeepBuffersWithinBudgetAcrossPlanBoundaries)
{
    for (int64_t count :
         {SINGLE_CORE_LIMIT, SINGLE_CORE_LIMIT + 1, COMPACT_MIN_ELEMENTS, COMPACT_MIN_ELEMENTS + 1, LARGE_COUNT}) {
        for (auto dtype : {ge::DT_UINT8, ge::DT_FLOAT, ge::DT_INT64}) {
            SCOPED_TRACE(count);
            SCOPED_TRACE(dtype);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(MakeContext(count, dtype), info));
            ASSERT_GE(info.tilingDataSize, sizeof(UniqueWithCountsAndSortingTilingData));
            const auto& data = *reinterpret_cast<const UniqueWithCountsAndSortingTilingData*>(info.tilingData.get());
            const auto& unique = data.unique;
            EXPECT_EQ(unique.totalSize, count);
            EXPECT_GT(unique.tileLengthTailCore, 0);
            EXPECT_LE(unique.useCoreNums, static_cast<int64_t>(CORE_COUNT));
            EXPECT_GE(unique.shapeBufSize, SHAPE_ELEMENTS * static_cast<int64_t>(sizeof(uint64_t)));
            EXPECT_GT(unique.adjUbTileLength, 1);
            const int64_t bytes = unique.collectingCntBufSize + unique.offsetCntBufSize + unique.prevIdxBufSize +
                                  unique.shapeBufSize + unique.valueQueueSize * VALUE_BUFFER_COUNT +
                                  unique.countQueueSize * COUNT_BUFFER_COUNT;
            EXPECT_LE(bytes, static_cast<int64_t>(UB_BYTES));
            EXPECT_LE(unique.idxQueueSize, unique.countQueueSize);
            if (count >= COMPACT_MIN_ELEMENTS) {
                EXPECT_LE(bytes, static_cast<int64_t>(UB_BYTES) - SIMT_RESERVE_BYTES);
                EXPECT_GT(data.sort.numTileDataSize, 0);
                EXPECT_EQ(data.sort.numTileDataSize % RADIX_BINS, 0);
            }
            ASSERT_EQ(info.workspaceSizes.size(), 1);
            // The workspace always covers at least the values staging region. UB-only
            // schedules (axis-one-copy / radix-one-core / small-axis) legitimately add no
            // extra GM scratch, so a strict "> 0 extra" would be wrong after dropping the
            // fixed 16 MiB reservation.
            EXPECT_GE(info.workspaceSizes[VALUES_OUTPUT], data.valuesBytes);
            if (count <= COMPACT_MIN_ELEMENTS + 1) {
                // Small inputs only need the values/scratch regions; the legacy 16 MiB
                // system reservation must be gone from both the generic and compact paths.
                EXPECT_LT(info.workspaceSizes[VALUES_OUTPUT], LEGACY_SYSTEM_WORKSPACE_BYTES);
            }
        }
    }
}

// Small-axis-batched schedules (2 <= lastAxis <= 512, count >= cores) add no GM scratch
// beyond the values region and must not carry the legacy 16 MiB system reservation.
// (count must be >= cores because PlanUniqueConsecutive rejects under-filled grids, so
// the axis-one-copy schedule for count==1 is only exercised by the device ST.)
TEST_F(UniqueWithCountsAndSortingTilingTest, SmallAxisScheduleDropsSystemReservation)
{
    for (int64_t count : {128, 256}) {
        SCOPED_TRACE(count);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(MakeContext(count, ge::DT_FLOAT), info));
        ASSERT_EQ(info.workspaceSizes.size(), 1);
        const auto& data = *reinterpret_cast<const UniqueWithCountsAndSortingTilingData*>(info.tilingData.get());
        EXPECT_GE(info.workspaceSizes[VALUES_OUTPUT], data.valuesBytes);
        EXPECT_LT(info.workspaceSizes[VALUES_OUTPUT], LEGACY_SYSTEM_WORKSPACE_BYTES);
    }
}

TEST_F(UniqueWithCountsAndSortingTilingTest, RejectTileCountBeyondKernelRange)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakeContext(std::numeric_limits<int64_t>::max(), ge::DT_INT64), info));
}

TEST_F(UniqueWithCountsAndSortingTilingTest, RejectInsufficientUbBeforeBufferSubtraction)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakeContext(COMPACT_MIN_ELEMENTS, ge::DT_FLOAT, SIMT_RESERVE_BYTES), info));
    EXPECT_FALSE(ExecuteTiling(MakeContext(COMPACT_MIN_ELEMENTS, ge::DT_FLOAT, SIMT_RESERVE_BYTES + 1), info));
}

// The flattened 1-D Unique entry reaches two tiny-input planner branches that the
// large-count cases never execute: axis-one-copy (lastAxis == 1) and small-axis
// insertion (int64 with a tiny axis, whose insertion tier minSegs == 1). The later
// consecutive-grid check rejects such tiny counts, so assert the planner directly
// instead of returning early and silently skipping assertions.
TEST_F(UniqueWithCountsAndSortingTilingTest, ExplicitPlannerCoversAxisOneAndInsertion)
{
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(64);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    gert::StorageShape inShape{{8}, {8}};
    std::vector<std::unique_ptr<gert::Tensor>> tensorsKeepAlive;
    tensorsKeepAlive.push_back(std::make_unique<gert::Tensor>(
        inShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_INT64, nullptr));
    std::vector<gert::Tensor*> inputs{tensorsKeepAlive.back().get()};
    std::vector<gert::Tensor*> outputs;
    for (int i = 0; i < 3; ++i) {
        tensorsKeepAlive.push_back(std::make_unique<gert::Tensor>(
            inShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
            gert::TensorPlacement::kOnHost, ge::DT_INT64, nullptr));
        outputs.push_back(tensorsKeepAlive.back().get());
    }

    gert::TilingContextFaker faker;
    faker.NodeIoNum(1, 3).InputTensors(inputs).OutputTensors(outputs);
    auto holder = faker.SetOpType("UniqueWithCountsAndSorting")
                      .CompileInfo(&g_compileInfo)
                      .PlatformInfo(reinterpret_cast<const char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<const gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    unique_with_counts_and_sorting_sort::UniqueSortPlan plan;
    // count == 1, lastAxis == 1: axis-one-copy schedule, no GM scratch.
    ASSERT_EQ(unique_with_counts_and_sorting_sort::PlanUniqueSort(context, 1, ge::DT_FLOAT, UB_BYTES, CORE_COUNT, plan,
                                                                  UNIQUE_SORT_AXIS_ONE_COPY),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(plan.schedule, UNIQUE_SORT_AXIS_ONE_COPY);
    EXPECT_EQ(plan.workspaceBytes, 0U);

    // Tiny int64 axis: small-axis insertion schedule, planner adds no GM scratch itself.
    for (int64_t count : {2, 4, 8}) {
        SCOPED_TRACE(count);
        ASSERT_EQ(unique_with_counts_and_sorting_sort::PlanUniqueSort(
                      context, count, ge::DT_INT64, UB_BYTES, CORE_COUNT, plan, UNIQUE_SORT_SMALL_AXIS_INSERTION),
                  ge::GRAPH_SUCCESS);
        EXPECT_EQ(plan.schedule, UNIQUE_SORT_SMALL_AXIS_INSERTION);
        EXPECT_EQ(plan.workspaceBytes, 0U);
    }
}

// unique stages values/indices/scratch starting at GetSysWorkSpacePtr(); tiling must
// reserve at least the value+index staging region so the kernel write range stays inside
// the allocation. Cover a large input whose valuesBytes exceeds the 16 MiB system reserve.
TEST_F(UniqueWithCountsAndSortingTilingTest, WorkspaceCoversValueAndIndexStagingForLargeInput)
{
    for (int64_t count : {COMPACT_MIN_ELEMENTS, static_cast<int64_t>(1048576), static_cast<int64_t>(5000000)}) {
        SCOPED_TRACE(count);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(MakeContext(count, ge::DT_FLOAT), info));
        ASSERT_EQ(info.workspaceSizes.size(), 1);
        const auto& data = *reinterpret_cast<const UniqueWithCountsAndSortingTilingData*>(info.tilingData.get());
        EXPECT_GE(info.workspaceSizes[VALUES_OUTPUT], data.valuesBytes);
        if (data.indicesBytes > 0) {
            EXPECT_GE(info.workspaceSizes[VALUES_OUTPUT], data.valuesBytes + data.indicesBytes);
        }
    }
}
} // namespace
