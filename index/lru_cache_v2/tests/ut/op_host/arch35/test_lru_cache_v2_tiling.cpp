/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../../../tests/ut/common/any_value.h"
#include "../../../../op_host/arch35/lru_cache_v2_tiling_arch35.h"

using namespace ge;
using namespace ut_util;

namespace {
class LRUCacheV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LRUCacheV2 Tiling Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LRUCacheV2 Tiling Test TearDown" << std::endl; }
};

struct TilingResult {
    ge::graphStatus status;
    uint32_t tilingKey;
    uint32_t blockDim;
    size_t workspaceBytes;
    int64_t wordsPerSet;
    int64_t useBitmap;
    int64_t useWinner;
    int64_t useHitLocal;
    int64_t useHitSlot;
    int64_t useWordOverflow;
    int64_t useMissLocal;
};

// Builds a well-formed context (every shape constraint satisfied) for the
// given index dtype / tag_num / embedding_dim and runs the tiling.
// cacheSizeOverride < 0 means "consistent" (tag_num * embedding_dim); any
// other value is used verbatim as the cache tensor's element count.
TilingResult RunTiling(ge::DataType indexDtype, int64_t tagNum, int64_t embeddingDim, int64_t rows, int64_t indexLen,
                       int64_t cacheSizeOverride = -1)
{
    const int64_t cacheSize = cacheSizeOverride >= 0 ? cacheSizeOverride : tagNum * embeddingDim;
    std::string compileInfoString = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 40}
                         })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    std::string opType("LRUCacheV2");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return TilingResult{};
    }
    auto tilingFunc = opImpl->tiling;

    // The tiling context builder requires a non-null compile info (without it
    // Build() silently yields a null context). The tiling itself never reads it.
    optiling::LRUCacheV2CompileInfo compileInfo{};
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return TilingResult{};
    }

    gert::StorageShape indexListShape = {{indexLen}, {indexLen}};
    gert::StorageShape dataShape = {{rows, embeddingDim}, {rows, embeddingDim}};
    gert::StorageShape cacheShape = {{cacheSize}, {cacheSize}};
    gert::StorageShape tagShape = {{tagNum}, {tagNum}};
    gert::StorageShape lastCallShape = {{1}, {1}};
    // output shapes follow the inputs (in-place data/cache/tag, index-list
    // shaped lists, scalar count); explicit shapes keep the context build valid
    gert::StorageShape outDataShape = {{rows, embeddingDim}, {rows, embeddingDim}};
    gert::StorageShape outCacheShape = {{cacheSize}, {cacheSize}};
    gert::StorageShape outTagShape = {{tagNum}, {tagNum}};
    gert::StorageShape outOffsetShape = {{indexLen}, {indexLen}};
    gert::StorageShape outNotInCacheShape = {{indexLen}, {indexLen}};
    gert::StorageShape outNumShape = {{1}, {1}};

    // The faker object owns the context memory (Build() only hands out a
    // holder), so it must stay alive for as long as the context is used:
    // never chain Build() on a temporary.
    gert::TilingContextFaker faker;
    faker.SetOpType("LRUCacheV2")
        .NodeIoNum(5, 6)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&indexListShape, &dataShape, &cacheShape, &tagShape, &lastCallShape})
        .OutputShapes({&outDataShape, &outCacheShape, &outTagShape, &outOffsetShape, &outNotInCacheShape, &outNumShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(5, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"pre_route_count", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
        .TilingData(param.get())
        .Workspace(workspaceSize);
    auto holder = faker.Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext, nullptr);
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return TilingResult{};
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    TilingResult result{};
    result.status = tilingFunc(tilingContext);
    result.tilingKey = tilingContext->GetTilingKey();
    result.blockDim = tilingContext->GetBlockDim();
    auto actualWorkspaceSizes = tilingContext->GetWorkspaceSizes(1);
    EXPECT_NE(actualWorkspaceSizes, nullptr);
    result.workspaceBytes = actualWorkspaceSizes != nullptr ? actualWorkspaceSizes[0] : 0;
    // fields 8 and 9 of LRUCacheV2TilingData (all fields are int64)
    const int64_t* raw = reinterpret_cast<const int64_t*>(tilingContext->GetRawTilingData()->GetData());
    result.wordsPerSet = raw[8];
    result.useBitmap = raw[9];
    result.useWinner = raw[10];
    result.useHitLocal = raw[11];
    result.useHitSlot = raw[12];
    result.useMissLocal = raw[13];
    result.useWordOverflow = raw[14];
    return result;
}
} // namespace

TEST_F(LRUCacheV2TilingTest, tiling_succeed)
{
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 0);
    EXPECT_EQ(r.blockDim, 1);
    constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
    EXPECT_GE(r.workspaceBytes, ASCENDC_TOOLS_WORKSPACE);
}

// index_offset_list holds a flattened-cache element offset up to
// (tag_num - 1) * embedding_dim, written back as int32 on the int32 path.
TEST_F(LRUCacheV2TilingTest, int32_offset_beyond_int32_max_rejected)
{
    constexpr int64_t tagNum = 1 << 20; // the largest allowed tag_num
    // (2^20 - 1) * 2049 = 2148530175 > INT32_MAX
    auto r = RunTiling(ge::DT_INT32, tagNum, /*embeddingDim=*/2049, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, int32_offset_at_boundary_accepted)
{
    constexpr int64_t tagNum = 1 << 20;
    // (2^20 - 1) * 2048 = INT32_MAX - 2047: the largest product that fits
    auto r = RunTiling(ge::DT_INT32, tagNum, /*embeddingDim=*/2048, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

TEST_F(LRUCacheV2TilingTest, int64_path_has_no_offset_limit)
{
    constexpr int64_t tagNum = 1 << 20;
    // the same shape the int32 path rejects
    auto r = RunTiling(ge::DT_INT64, tagNum, /*embeddingDim=*/2049, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

// The miss bitmap rounds the index_list length up to whole words
// (indexListLen + 31): on the int64 path the length must be bounded before
// that addition, otherwise the signed sum overflows.
TEST_F(LRUCacheV2TilingTest, int64_index_list_length_beyond_bitmap_rounding_rejected)
{
    // INT64_MAX - 30 + 31 overflows int64
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/1, /*indexLen=*/INT64_MAX - 30);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, int64_index_list_length_at_bitmap_boundary_accepted)
{
    // (INT64_MAX - 31 + 31) / 32 = INT64_MAX / 32: the largest length that rounds without overflow
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/1, /*indexLen=*/INT64_MAX - 31);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.wordsPerSet, INT64_MAX / 32);
    EXPECT_EQ(r.useBitmap, 0); // far beyond the bitmap budget: the scan fallback
}

// Per-lane hit counters replace the contended atomic add per hit while the
// array (set_num * 512 lanes * 8 bytes) fits its 16 MB budget; beyond it the
// kernel falls back to atomic adds.
TEST_F(LRUCacheV2TilingTest, per_lane_hit_counters_selected_within_budget)
{
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.useHitLocal, 1);
    // the largest allowed tag_num (16384 sets) would need 64 MB
    auto beyond = RunTiling(ge::DT_INT32, /*tagNum=*/1 << 20, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(beyond.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(beyond.useHitLocal, 0);
}

// The tag lookup table replaces 64 tag loads per index_list position with
// one load; it is used only when building it (about one access per row and
// per tag) is clearly cheaper, and while it fits its 64 MB budget.
TEST_F(LRUCacheV2TilingTest, tag_lookup_table_selected_when_cheaper_than_the_search)
{
    // 128 rows + 512 tags <= 16 * 4096 positions
    auto cheap = RunTiling(ge::DT_INT32, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/4096);
    EXPECT_EQ(cheap.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(cheap.useHitSlot, 1);
    // 1 << 20 rows + 64 tags > 16 * 128 positions: the search is cheaper
    auto expensive = RunTiling(ge::DT_INT32, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/1 << 20, /*indexLen=*/128);
    EXPECT_EQ(expensive.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(expensive.useHitSlot, 0);
    // 8 M rows * 8 bytes = 64 MB: the largest table that fits (and cheap enough here)
    auto atLimit = RunTiling(ge::DT_INT32, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/1 << 23, /*indexLen=*/1 << 21);
    EXPECT_EQ(atLimit.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(atLimit.useHitSlot, 1);
}

// Every check that involves a product is written in division form and the
// tag_num cap runs before any multiplication, so no input can overflow int64.
TEST_F(LRUCacheV2TilingTest, absurd_tag_size_rejected_before_any_product)
{
    // 2^40 * 2^30 = 2^70 would overflow int64 in a naive product
    auto r = RunTiling(ge::DT_INT32, int64_t(1) << 40, int64_t(1) << 30, /*rows=*/1, /*indexLen=*/1, /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, absurd_embedding_dim_rejected)
{
    // 64 * 2^58 = 2^64 wraps to 0, so an empty cache would "match" a naive
    // consistency check; (tag_num - 1) * emb would wrap negative and slip past
    // a naive int32-offset check. Must be rejected outright.
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/64, int64_t(1) << 58, /*rows=*/1, /*indexLen=*/1, /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// The kernel turns slot / row indices into int64 GM byte offsets
// (index * embedding_dim * dtype size); the tiling must refuse shapes whose
// total cache or data byte size would wrap, in int64 form as well.
TEST_F(LRUCacheV2TilingTest, cache_bytes_overflow_rejected_int64_path)
{
    // reviewer witness: tag 64, embedding_dim 2^57-1, float data -> the
    // per-slot byte offset 63 * embedding_dim * 4 wraps int64
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/64, (int64_t(1) << 57) - 1, /*rows=*/1, /*indexLen=*/1,
                       /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, cache_bytes_overflow_rejected_large_tag)
{
    // tag 2^20 * embedding_dim 2^43 elements -> 2^63 elements, wraps in bytes
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/1 << 20, int64_t(1) << 43, /*rows=*/1, /*indexLen=*/1,
                       /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, data_bytes_overflow_rejected_int64_path)
{
    // rows 2^62 * embedding_dim 8 * 4 bytes wraps int64
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/int64_t(1) << 62,
                       /*indexLen=*/1, /*cacheSize=*/512 * 8);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, large_but_representable_sizes_accepted)
{
    // just under the data byte bound: rows 2^57 * 8 * 4 bytes = 2^62
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/int64_t(1) << 57,
                       /*indexLen=*/1, /*cacheSize=*/512 * 8);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

TEST_F(LRUCacheV2TilingTest, cache_size_off_by_one_rejected)
{
    constexpr int64_t tagNum = 512;
    constexpr int64_t emb = 8;
    auto r = RunTiling(ge::DT_INT32, tagNum, emb, /*rows=*/128, /*indexLen=*/128, tagNum * emb - 1);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, cache_size_multiple_of_tag_but_wrong_dim_rejected)
{
    // divisible by tag_num, yet the quotient is not embedding_dim
    constexpr int64_t tagNum = 512;
    constexpr int64_t emb = 8;
    auto r = RunTiling(ge::DT_INT32, tagNum, emb, /*rows=*/128, /*indexLen=*/128, tagNum * emb * 2);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// The miss bitmap covers every index_list position for every set.
TEST_F(LRUCacheV2TilingTest, miss_bitmap_selected_when_it_fits)
{
    // 8 sets, 1000 positions -> 32 words per set. 20000 rows keep the tag
    // lookup table out of both runs ((20000 + 512) / 16 > 1000), so the two
    // workspaces differ by the bitmap only.
    auto r = RunTiling(ge::DT_INT64, 8 * 64, 8, 20000, 1000);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.wordsPerSet, 32);
    EXPECT_EQ(r.useBitmap, 1);
    // A 1-word-per-set case reserves (32 - 1) * 8 words of bitmap and
    // (32 - 1) per-word overflow counts less, up to the workspace alignment
    // padding.
    auto oneWord = RunTiling(ge::DT_INT64, 8 * 64, 8, 20000, 32);
    EXPECT_EQ(oneWord.wordsPerSet, 1);
    const int64_t diff = static_cast<int64_t>(r.workspaceBytes) - static_cast<int64_t>(oneWord.workspaceBytes);
    const int64_t expected = (32 - 1) * 8 * static_cast<int64_t>(sizeof(uint32_t)) +
                             (32 - 1) * static_cast<int64_t>(sizeof(int32_t));
    EXPECT_GE(diff, expected - 511);
    EXPECT_LE(diff, expected);
}

// Above the 256 MB budget the bitmap is dropped: no bitmap bytes in the
// workspace and the kernel falls back to scanning index_list.
TEST_F(LRUCacheV2TilingTest, miss_bitmap_dropped_when_too_large)
{
    // 1024 sets * ceil(2^24 / 32) words * 4 B = 2 GB > 256 MB. 2^29 rows
    // keep the tag lookup table out of both runs ((2^29 + 65536) / 16 > 2^24).
    const int64_t indexLen = int64_t{1} << 24;
    const int64_t rows = int64_t{1} << 29;
    auto r = RunTiling(ge::DT_INT64, 1024 * 64, 8, rows, indexLen);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.useBitmap, 0);
    // The same shapes with a short index_list keep the bitmap and reserve more.
    auto small = RunTiling(ge::DT_INT64, 1024 * 64, 8, rows, 32);
    EXPECT_EQ(small.useBitmap, 1);
    // Without the per-word overflow counts (which grow with the index_list:
    // 4 bytes here, 2 MB for the long index_list) the run with the bitmap
    // reserves more.
    EXPECT_GT(small.workspaceBytes - 1 * static_cast<int64_t>(sizeof(int32_t)),
              r.workspaceBytes - (int64_t{1} << 19) * static_cast<int64_t>(sizeof(int32_t)));
}

// The per-lane miss counts spare the owning lane a walk over the whole
// bitmap while set_num * 512 lanes * 8 bytes fit the 16 MB budget and the
// bitmap exists; otherwise the kernel counts by walking the bitmap.
TEST_F(LRUCacheV2TilingTest, per_lane_miss_counts_selected_within_budget)
{
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.useMissLocal, 1);
    // the largest allowed tag_num (16384 sets) would need 64 MB
    auto beyond = RunTiling(ge::DT_INT32, /*tagNum=*/1 << 20, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(beyond.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(beyond.useMissLocal, 0);
    // without a bitmap there is nothing to count
    auto noBitmap = RunTiling(ge::DT_INT64, /*tagNum=*/1024 * 64, /*embeddingDim=*/8, /*rows=*/128,
                              /*indexLen=*/int64_t{1} << 24);
    EXPECT_EQ(noBitmap.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(noBitmap.useBitmap, 0);
    EXPECT_EQ(noBitmap.useMissLocal, 0);
}

// The per-word overflow counts of the word-parallel overflow path are kept
// while they fit their 64 MB budget (16 M words = 512 M index_list
// positions); beyond it the kernel reports the overflow set by set.
TEST_F(LRUCacheV2TilingTest, per_word_overflow_counts_selected_within_budget)
{
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/4096);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.useWordOverflow, 1);
    // 600 M positions -> 18.75 M words -> 75 MB
    auto beyond = RunTiling(ge::DT_INT64, /*tagNum=*/64, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/600000000);
    EXPECT_EQ(beyond.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(beyond.useWordOverflow, 0);
}

// The write-back election needs one int64 per data row and is dropped above
// its budget.
TEST_F(LRUCacheV2TilingTest, write_back_election_budget)
{
    auto small = RunTiling(ge::DT_INT64, 8 * 64, 8, 1000, 100);
    EXPECT_EQ(small.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(small.useWinner, 1);
    // 40 M rows * 8 bytes = 320 MB > 256 MB
    auto big = RunTiling(ge::DT_INT64, 8 * 64, 2, 40000000, 100);
    EXPECT_EQ(big.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(big.useWinner, 0);
    EXPECT_GT(small.workspaceBytes, 0u);
}
