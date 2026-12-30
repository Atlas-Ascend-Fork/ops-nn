/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../softmax_v2_tiling_def.h"
#include "../../../../op_kernel/softmax_v2_tiling_data.h"
#include "../../../../op_kernel/softmax_v2.cpp"

namespace {
auto AllocateGm(size_t bytes)
{
    return std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)),
                                                                AscendC::GmFree);
}

SoftmaxV2TilingData MakeTiling(const int32_t shape[4], int32_t dim, uint32_t blocks)
{
    SoftmaxV2TilingData data{};
    uint32_t total = 1;
    uint32_t rows = 1;
    for (int i = 0; i < 4; ++i) {
        data.dimarr[i] = shape[i];
        total *= static_cast<uint32_t>(shape[i]);
        if (i < 3) {
            rows *= static_cast<uint32_t>(shape[i]);
        }
    }
    const uint32_t reduction = static_cast<uint32_t>(shape[dim]);
    const uint32_t last = static_cast<uint32_t>(shape[3]);
    const uint32_t smallRows = rows / blocks;
    data.totalLengthx = total;
    data.totalLengthz = total;
    data.big_core_num = rows % blocks;
    data.small_core_num = blocks - data.big_core_num;
    data.small_tile_length = smallRows;
    data.big_tile_length = smallRows + 1;
    data.core_tile_x1 = 1;
    data.small_tile_times = smallRows;
    data.big_tile_times = smallRows + 1;
    data.small_tail_num = smallRows == 0 ? 0 : 1;
    data.big_tail_num = 1;
    data.dim = dim;
    data.dimNum = 4;
    data.sumtimes = reduction;
    data.sumspace = total / reduction;
    data.sumspacerows = data.sumspace / last;
    data.partnum = 1;
    for (int i = 0; i < dim; ++i) {
        data.partnum *= static_cast<uint32_t>(shape[i]);
    }
    data.elenum = 1;
    for (int i = dim + 1; i < 4; ++i) {
        data.elenum *= static_cast<uint32_t>(shape[i]);
    }
    data.rows = rows;
    return data;
}

template <typename FillInput, typename CheckOutput>
void RunKernel(const int32_t shape[4], int32_t dim, uint32_t blocks, FillInput fillInput, CheckOutput checkOutput)
{
    const auto tilingData = MakeTiling(shape, dim, blocks);
    const size_t count = static_cast<size_t>(shape[0]) * shape[1] * shape[2] * shape[3];
    const size_t tensorBytes = count * sizeof(float);
    const size_t workspaceBytes = std::max<size_t>(16 * 1024 * 1024, 2ULL * tilingData.sumspace * sizeof(float));
    auto x = AllocateGm((tensorBytes + 31) / 32 * 32);
    auto y = AllocateGm((tensorBytes + 31) / 32 * 32);
    auto workspace = AllocateGm(workspaceBytes);
    auto tiling = AllocateGm(sizeof(tilingData));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::fill_n(reinterpret_cast<float*>(workspace.get()), workspaceBytes / sizeof(float), 0.0f);
    std::fill_n(reinterpret_cast<float*>(workspace.get()) + tilingData.sumspace, tilingData.sumspace, -FLT_MAX);
    fillInput(reinterpret_cast<float*>(x.get()), count);
    std::fill_n(reinterpret_cast<float*>(y.get()), count, -1.0f);
    std::memcpy(tiling.get(), &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF((softmax_v2<0>), blocks, x.get(), y.get(), workspace.get(), tiling.get());
    checkOutput(reinterpret_cast<const float*>(x.get()), reinterpret_cast<const float*>(y.get()), count);
}

TEST(softmax_v2_910b_test, idle_cores_one_to_seven_rows)
{
    for (int32_t rows = 1; rows <= 7; ++rows) {
        const int32_t shape[4] = {rows, 1, 1, 4};
        RunKernel(
            shape, 3, 8,
            [](float* input, size_t count) {
                for (size_t i = 0; i < count; ++i) {
                    input[i] = i % 4 == 0 ? -1.0f : -3.0f;
                }
            },
            [](const float*, const float* output, size_t count) {
                const float denominator = std::exp(-1.0f) + 3.0f * std::exp(-3.0f);
                for (size_t i = 0; i < count; ++i) {
                    const float numerator = i % 4 == 0 ? std::exp(-1.0f) : std::exp(-3.0f);
                    ASSERT_NEAR(output[i], numerator / denominator, 1e-5f);
                }
            });
    }
}

TEST(softmax_v2_910b_test, non_last_axes_negative_competing_maxima)
{
    const int32_t shape[4] = {2, 2, 2, 4};
    for (int32_t dim = 0; dim <= 2; ++dim) {
        const uint32_t blocks = dim == 0 ? 1 : (dim == 1 ? 2 : 4);
        RunKernel(
            shape, dim, blocks,
            [=](float* input, size_t) {
                for (int32_t d0 = 0; d0 < shape[0]; ++d0) {
                    for (int32_t d1 = 0; d1 < shape[1]; ++d1) {
                        for (int32_t d2 = 0; d2 < shape[2]; ++d2) {
                            for (int32_t d3 = 0; d3 < shape[3]; ++d3) {
                                const int32_t coordinate[4] = {d0, d1, d2, d3};
                                const size_t offset = ((d0 * shape[1] + d1) * shape[2] + d2) * shape[3] + d3;
                                input[offset] = coordinate[dim] == 0 ? -4.0f : -1.0f;
                            }
                        }
                    }
                }
            },
            [=](const float* input, const float* output, size_t) {
                const float denominator = std::exp(-4.0f) + std::exp(-1.0f);
                for (int32_t d0 = 0; d0 < shape[0]; ++d0) {
                    for (int32_t d1 = 0; d1 < shape[1]; ++d1) {
                        for (int32_t d2 = 0; d2 < shape[2]; ++d2) {
                            for (int32_t d3 = 0; d3 < shape[3]; ++d3) {
                                const size_t offset = ((d0 * shape[1] + d1) * shape[2] + d2) * shape[3] + d3;
                                ASSERT_NEAR(output[offset], std::exp(input[offset]) / denominator, 1e-5f);
                            }
                        }
                    }
                }
            });
    }
}
} // namespace
