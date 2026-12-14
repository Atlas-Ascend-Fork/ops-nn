/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Exercise the real kernel using the host stubs supplied by test_foreach_exp_const_tiling.py.
#include "foreach_exp.cpp"

static_assert(sizeof(ForeachExpTilingHeader) == 24);
static_assert(sizeof(ForeachExpTilingData) == 2080);
#ifdef SYNTAX_ALL
#define INSTANTIATE(mode, route) template void foreach_exp<mode, route>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
#define BOTH(mode) INSTANTIATE(mode, 0) INSTANTIATE(mode, 1)
BOTH(0)
BOTH(1)
BOTH(2)
BOTH(3)
BOTH(4)
BOTH(5)
#else
template <uint32_t Route>
void CheckCase(const std::vector<int>& sizes, int cores)
{
    ForeachExpTilingData tiling;
    tiling.header.tensorCount = static_cast<int32_t>(sizes.size());
    tiling.header.needCoreNum = cores;
    tiling.header.useTensorOwned = Route == FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED;
    for (size_t i = 0; i < sizes.size(); ++i) {
        tiling.prefix[i + 1] = tiling.prefix[i] + sizes[i];
    }
    const int64_t total = tiling.prefix[sizes.size()];
    assert(total > 0);
    tiling.header.totalElements = total;
    constant_tiling = &tiling;
    std::vector<std::vector<float> > inputs(sizes.size()), outputs(sizes.size());
    std::vector<uint64_t> input_list(sizes.size() + 1), output_list(sizes.size() + 1);
    input_list[0] = output_list[0] = sizeof(uint64_t);
    for (size_t t = 0; t < sizes.size(); ++t) {
        inputs[t].resize(sizes[t]);
        outputs[t].resize(sizes[t], -999.0f);
        for (int j = 0; j < sizes[t]; ++j) {
            inputs[t][j] = ((t + j) % 7 - 3.0f) / 4;
        }
        input_list[t + 1] = reinterpret_cast<uintptr_t>(inputs[t].data());
        output_list[t + 1] = reinterpret_cast<uintptr_t>(outputs[t].data());
    }
    core_count = cores;
    for (core_index = 0; core_index < cores; ++core_index) {
        stats = {};
        writes.clear();
        ub_writes_pending = false;
        std::fill(std::begin(ub), std::end(ub), INT64_MIN);
        foreach_exp<0, Route>((GM_ADDR)input_list.data(), (GM_ADDR)output_list.data(), nullptr,
#ifdef STACK_TILING
                              nullptr
#else
                              (GM_ADDR)&tiling
#endif
        );
        assert(stats.pointers == 1);
        assert(stats.objects == 1);
#ifdef STACK_TILING
        assert(stats.bytes == sizeof(ForeachExpTilingData));
#else
        assert(stats.bytes == (Route ? sizeof(ForeachExpTilingHeader) : sizeof(ForeachExpTilingData)));
#endif
        std::vector<int> expected_writes;
        int expected_launches = 0;
        if constexpr (Route == FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED) {
            const int per_core = (sizes.size() + cores - 1) / cores;
            const int begin = core_index * per_core;
            const int end = std::min<int>(begin + per_core, sizes.size());
            if (begin < static_cast<int>(sizes.size())) {
                expected_launches = 1;
                for (int p = begin; p <= end; ++p) {
                    expected_writes.push_back(p);
                }
            }
        } else {
            const int64_t length = (total + cores - 1) / cores;
            const int64_t begin = core_index * length, end = std::min(begin + length, total);
            if (begin < total) {
                expected_launches = 1;
                const int first = std::upper_bound(tiling.prefix, tiling.prefix + sizes.size() + 1, begin) -
                                  tiling.prefix - 1;
                const int last = std::upper_bound(tiling.prefix, tiling.prefix + sizes.size() + 1, end - 1) -
                                 tiling.prefix - 1;
                if (first != last) {
                    for (int p = first; p <= last + 1; ++p) {
                        expected_writes.push_back(p);
                    }
                }
            }
        }
#ifndef STACK_TILING
        expected_writes.clear();
#endif
        assert(stats.launches == expected_launches);
        assert(writes == expected_writes);
        assert(stats.barriers == !expected_writes.empty());
        for (int p = 0; p < 257; ++p) {
            const bool written = std::find(expected_writes.begin(), expected_writes.end(), p) != expected_writes.end();
            assert(ub[p] == (written ? tiling.prefix[p] : INT64_MIN));
        }
    }
    for (size_t t = 0; t < sizes.size(); ++t) {
        for (int j = 0; j < sizes[t]; ++j) {
            assert(std::fabs(outputs[t][j] - std::exp(inputs[t][j])) < 1e-6f);
        }
    }
}

int main()
{
    // Original failing tensor-owned input: all prefix entries are needed by the one active core.
    CheckCase<1>(std::vector<int>(194, 1), 1);
    // Tensor-owned: the last prefix entry, empty tensors and a partially occupied final core.
    std::vector<int> sizes(256);
    for (int i = 0; i < 256; ++i) {
        sizes[i] = (i % 11 == 0) ? 0 : 1024;
    }
    CheckCase<1>(sizes, 56);
    // Flat path over mixed-size tensors whose core slices cross tensor boundaries.
    CheckCase<0>({200, 8, 500, 500, 150, 500, 500, 500, 4, 2, 30, 3, 500, 120, 500}, 56);
    std::puts("PASS: 3 affected host cases; tiling objects, UB ranges, VF count and float32 outputs");
}
#endif
