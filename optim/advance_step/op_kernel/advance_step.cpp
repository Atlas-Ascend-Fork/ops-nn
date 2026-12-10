/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file advance_step.cpp
 * \brief
 */

#include "advance_step.h"
#include "advance_step_spec.h"
using namespace AscendC;
using namespace AdvanceStepNs;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
    !defined(ASCENDC_CPU_DEBUG)
#include "simt_api/asc_simt.h"

namespace {
constexpr uint32_t THREADS_PER_BLOCK = 256;

__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS_PER_BLOCK) inline void AdvanceRows(
    uint32_t block, uint32_t blocks, uint32_t rows, uint32_t queries, int64_t stride, int64_t blockSize,
    __gm__ int64_t* tokens, __gm__ const int64_t* sampled, __gm__ int64_t* positions, __gm__ int64_t* lengths,
    __gm__ int64_t* slots, __gm__ const int64_t* tables)
{
    for (uint32_t row = block * blockDim.x + threadIdx.x; row < rows; row += blocks * blockDim.x) {
        if (row < queries) {
            const int64_t pos = lengths[row];
            const int64_t column = pos / blockSize;
            int64_t slot = 0;
            if (column >= 0 && column < stride) {
                slot = tables[row * stride + column] * blockSize + pos % blockSize;
            }
            tokens[row] = sampled[row];
            positions[row] = pos;
            lengths[row] = pos + 1;
            slots[row] = slot;
        } else {
            tokens[row] = 0;
            positions[row] = 0;
            slots[row] = -1;
        }
    }
}
} // namespace
#endif

extern "C" __global__ __aicore__ void advance_step(GM_ADDR input_tokens, GM_ADDR sampled_token_ids,
                                                   GM_ADDR input_positions, GM_ADDR seq_lens, GM_ADDR slot_mapping,
                                                   GM_ADDR block_tables, GM_ADDR spec_token, GM_ADDR accepted_num,
                                                   GM_ADDR input_tokens_out, GM_ADDR input_positions_out,
                                                   GM_ADDR seq_lens_out, GM_ADDR slot_mapping_out, GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    (void)input_tokens_out;
    (void)input_positions_out;
    (void)seq_lens_out;
    (void)slot_mapping_out;
    GM_ADDR userWs = nullptr;

    if (TILING_KEY_IS(1)) {
        KernelAdvanceStep<int64_t> op;
        op.Init(input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, block_tables, userWs,
                &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        TPipe Pipe;
        KernelAdvanceStepSpec<int64_t> op;
        op.Init(input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, block_tables, spec_token,
                accepted_num, userWs, &tilingData, &Pipe);
        op.Process();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
    !defined(ASCENDC_CPU_DEBUG)
    } else if (TILING_KEY_IS(3)) {
        asc_vf_call<AdvanceRows>(
            dim3(THREADS_PER_BLOCK), static_cast<uint32_t>(GetBlockIdx()),
            static_cast<uint32_t>(tilingData.needCoreNum), static_cast<uint32_t>(tilingData.numSeqs),
            static_cast<uint32_t>(tilingData.numQueries), tilingData.blockTablesStride, tilingData.blockSize,
            (__gm__ int64_t*)input_tokens, (__gm__ const int64_t*)sampled_token_ids, (__gm__ int64_t*)input_positions,
            (__gm__ int64_t*)seq_lens, (__gm__ int64_t*)slot_mapping, (__gm__ const int64_t*)block_tables);
#endif
    }
}
