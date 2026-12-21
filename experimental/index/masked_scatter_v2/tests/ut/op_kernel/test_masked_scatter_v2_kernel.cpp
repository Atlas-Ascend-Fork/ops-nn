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
 * \file test_masked_scatter_v2_kernel.cpp
 * \brief Ascend 950PR single-core MaskedScatterV2 kernel tests
 */
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../op_kernel/masked_scatter_v2.h"

namespace {
constexpr size_t BLOCK_BYTES = 32;
constexpr int32_t CHUNK = KernelMaskedScatterV2<float>::CHUNK;
constexpr uint32_t BLOCK_DIM = 1;
constexpr size_t WORKSPACE_BYTES = (32 * BLOCK_DIM + 512) * sizeof(int32_t);

struct GmDeleter {
    void operator()(uint8_t* ptr) const { AscendC::GmFree(ptr); }
};

std::unique_ptr<uint8_t, GmDeleter> AllocGm(size_t bytes)
{
    const size_t aligned = (bytes + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    auto gm = std::unique_ptr<uint8_t, GmDeleter>(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(aligned)));
    if (gm != nullptr) {
        std::memset(gm.get(), 0, aligned);
    }
    return gm;
}

void RunSingleCoreCase(const std::vector<uint8_t>& mask, const std::vector<float>& source)
{
    std::vector<float> self(mask.size());
    std::iota(self.begin(), self.end(), 1.0F);
    std::vector<float> expected = self;
    size_t sourceIndex = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0) {
            ASSERT_LT(sourceIndex, source.size());
            expected[i] = source[sourceIndex++];
        }
    }

    const size_t selfBytes = self.size() * sizeof(float);
    const size_t sourceBytes = source.size() * sizeof(float);
    auto selfGm = AllocGm(selfBytes);
    auto maskGm = AllocGm(mask.size());
    auto sourceGm = AllocGm(sourceBytes);
    auto outGm = AllocGm(selfBytes);
    auto workspaceGm = AllocGm(WORKSPACE_BYTES);
    auto tilingGm = AllocGm(sizeof(MaskedScatterV2TilingData));
    ASSERT_NE(selfGm, nullptr);
    ASSERT_NE(maskGm, nullptr);
    ASSERT_NE(sourceGm, nullptr);
    ASSERT_NE(outGm, nullptr);
    ASSERT_NE(workspaceGm, nullptr);
    ASSERT_NE(tilingGm, nullptr);

    std::memcpy(selfGm.get(), self.data(), selfBytes);
    std::memcpy(maskGm.get(), mask.data(), mask.size());
    std::memcpy(sourceGm.get(), source.data(), sourceBytes);

    MaskedScatterV2TilingData tiling{};
    tiling.total = static_cast<int32_t>(self.size());
    tiling.sourceLen = static_cast<int32_t>(source.size());
    tiling.coreNum = BLOCK_DIM;
    tiling.chunksBase = (tiling.total + CHUNK - 1) / CHUNK;
    std::memcpy(tilingGm.get(), &tiling, sizeof(tiling));

    auto kernel = [](GM_ADDR x, GM_ADDR m, GM_ADDR s, GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
        AscendC::InitSocState();
        KernelMaskedScatterV2<float> op;
        op.Init(x, m, s, y, workspace, reinterpret_cast<const MaskedScatterV2TilingData*>(tilingData));
        op.Process();
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, BLOCK_DIM, selfGm.get(), maskGm.get(), sourceGm.get(), outGm.get(), workspaceGm.get(),
                tilingGm.get());

    const auto* actual = reinterpret_cast<const float*>(outGm.get());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
    }
}
} // namespace

TEST(MaskedScatterV2Kernel, AllFalseMaskPreservesInput) { RunSingleCoreCase({0, 0, 0, 0, 0}, {99.0F}); }

TEST(MaskedScatterV2Kernel, SourceIndexCarriesAcrossChunkBoundary)
{
    std::vector<uint8_t> mask(CHUNK + 3, 0);
    mask[0] = 1;
    mask[CHUNK - 1] = 1;
    mask[CHUNK] = 1;
    mask.back() = 1;
    RunSingleCoreCase(mask, {-1.0F, -2.0F, -3.0F, -4.0F});
}
