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
 * \file softmax_v2.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "softmax_v2_ar_small_r.h"
#include "softmax_v2_ar_full_load.h"
#include "softmax_v2_ar_recompute.h"
#include "softmax_v2_ara_full_load.h"
#include "softmax_v2_ara_recompute.h"
#include "softmax_v2_fast_arch35.h"

using namespace AscendC;
using namespace SoftmaxV2Ops;

namespace {
#define TILINGKEY_AR_SMALL_R 500
#define TILINGKEY_AR 1000
#define TILINGKEY_FAST_AR 1001
#define TILINGKEY_FAST_128 1002
#define TILINGKEY_FAST_256 1003
#define TILINGKEY_FAST_512 1004
#define TILINGKEY_FAST_32X8 1005
#define TILINGKEY_FAST_32X16 1006
#define TILINGKEY_FAST_64X8 1007
#define TILINGKEY_FAST_256X4 1008
#define TILINGKEY_FAST_512X4 1009
#define TILINGKEY_FAST_1024X2 1010
#define TILINGKEY_FAST_4096X1 1011
#define TILINGKEY_FAST_TAIL 1012
#define TILINGKEY_FAST_STREAM_128 1013
#define TILINGKEY_FAST_STREAM_256 1014
#define TILINGKEY_FAST_128X40 1015
#define TILINGKEY_FAST_NARROW 1016
#define TILINGKEY_FAST_STREAM_64 1017
#define TILINGKEY_FAST_STREAM_512 1018
#define TILINGKEY_FAST_STREAM_1024 1019
#define TILINGKEY_FAST_TAIL_SINGLE 1020
#define TILINGKEY_FAST_64 1021
#define TILINGKEY_FAST_PAD_128 1022
#define TILINGKEY_FAST_PAD_192 1023
#define TILINGKEY_FAST_PAD_256 1024
#define TILINGKEY_FAST_TAIL_64 1025
#define TILINGKEY_FAST_TAIL_128 1026
#define TILINGKEY_FAST_TAIL_256 1027
#define TILINGKEY_FAST_STREAM_WIDE 1028
#define TILINGKEY_FAST_PAD_512 1029
#define TILINGKEY_FAST_PAD_768 1030
#define TILINGKEY_FAST_PAD_1024 1031
#define TILINGKEY_FAST_PAIRED_TAIL 1032
#define TILINGKEY_FAST_RESIDENT_256 1033
#define TILINGKEY_FAST_64X16 1034
#define TILINGKEY_FAST_128X64 1035
#define TILINGKEY_FAST_TAIL_512 1036
#define TILINGKEY_FAST_TAIL_768 1037
#define TILINGKEY_FAST_TAIL_1024 1038
#define TILINGKEY_AR_RECOMPUTE 2000
#define TILINGKEY_ARA 10000
#define TILINGKEY_FAST_ARA 10001
#define TILINGKEY_FAST_ARA_64X32 10002
#define TILINGKEY_ARA_RECOMPUTE 20000

} // namespace

#define SOFTMAX_V2_AR_SMALL_R_IMPL(INPUT_TYPE, OUTPUT_TYPE)                             \
    do {                                                                                \
        GET_TILING_DATA_WITH_STRUCT(SoftmaxV2ArSmallRTilingData, tilingDataIn, tiling); \
        const SoftmaxV2ArSmallRTilingData* __restrict tilingData = &tilingDataIn;       \
        TPipe pipe;                                                                     \
        SoftmaxV2ArSmallR<INPUT_TYPE, OUTPUT_TYPE> op(&pipe);                           \
        op.Init(x, y, tilingData);                                                      \
        op.Process();                                                                   \
    } while (0)

#define SOFTMAX_V2_AR_IMPL(INPUT_TYPE, OUTPUT_TYPE)                               \
    do {                                                                          \
        GET_TILING_DATA_WITH_STRUCT(SoftmaxV2ARTilingData, tilingDataIn, tiling); \
        const SoftmaxV2ARTilingData* __restrict tilingData = &tilingDataIn;       \
        TPipe pipe;                                                               \
        SoftmaxV2AR<INPUT_TYPE, OUTPUT_TYPE> op(&pipe);                           \
        op.Init(x, y, tilingData);                                                \
        op.Process();                                                             \
    } while (0)

#define SOFTMAX_V2_AR_RECOMPUTE_IMPL(INPUT_TYPE, OUTPUT_TYPE)                              \
    do {                                                                                   \
        GET_TILING_DATA_WITH_STRUCT(SoftmaxV2ArRecomputeTilingData, tilingDataIn, tiling); \
        const SoftmaxV2ArRecomputeTilingData* __restrict tilingData = &tilingDataIn;       \
        TPipe pipe;                                                                        \
        SoftmaxV2ArRecompute<INPUT_TYPE, OUTPUT_TYPE> op(&pipe);                           \
        op.Init(x, y, tilingData);                                                         \
        op.Process();                                                                      \
    } while (0)

#define SOFTMAX_V2_ARA_IMPL(INPUT_TYPE, OUTPUT_TYPE)                                 \
    do {                                                                             \
        GET_TILING_DATA_WITH_STRUCT(SoftmaxV2ARATilingData, tiling_data_in, tiling); \
        const SoftmaxV2ARATilingData* __restrict tilingData = &tiling_data_in;       \
        TPipe pipe;                                                                  \
        SoftmaxV2ARA<INPUT_TYPE, OUTPUT_TYPE> op(tilingData);                        \
        op.Init(x, y, &pipe);                                                        \
        op.Process();                                                                \
    } while (0)

#define SOFTMAX_V2_ARA_RECOMPUTE_IMPL(INPUT_TYPE, OUTPUT_TYPE)                                \
    do {                                                                                      \
        GET_TILING_DATA_WITH_STRUCT(SoftmaxV2ARARecomputeTilingData, tiling_data_in, tiling); \
        const SoftmaxV2ARARecomputeTilingData* __restrict tilingData = &tiling_data_in;       \
        TPipe pipe;                                                                           \
        SoftmaxV2ARARecompute<INPUT_TYPE, OUTPUT_TYPE> op(tilingData);                        \
        op.Init(x, y, &pipe);                                                                 \
        op.Process();                                                                         \
    } while (0)

extern "C" __global__ __aicore__ void softmax_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (std::is_same_v<DTYPE_X, DTYPE_Y> &&
                  (std::is_same_v<DTYPE_X, float> || std::is_same_v<DTYPE_X, bfloat16_t>)) {
        using SoftmaxV2FastArch35::UniformMode;
        if (TILING_KEY_IS(TILINGKEY_FAST_256)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 256, 1, UniformMode::SingleRow>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_64)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 64, 1, UniformMode::SingleRow>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_128)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 128, 1, UniformMode::SingleRow>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_512)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 512, 1, UniformMode::SingleRow>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_32X8)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 32, 8>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_32X16)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 32, 16>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_64X16)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 64, 16>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_64X8)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 64, 8>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_256X4)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 256, 4>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_512X4)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 512, 4>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_1024X2)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 1024, 2>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_4096X1)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 4096, 1>(x, y);
            return;
        }
        // Read just the required scalar fields instead of staging the full
        // tiling structure through UB and synchronizing MTE2 with the scalar core.
        auto rows = reinterpret_cast<const __gm__ SoftmaxV2ARTilingData*>(tiling);
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_128)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 128, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_192)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 192, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_256)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 256, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_512)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 512, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_768)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 768, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAD_1024)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 1024, true>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_64)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 64>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_128)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 128>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_256)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 256>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_512)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 512>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_1024)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 1024>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_STREAM_WIDE)) {
            SoftmaxV2FastArch35::Stream<DTYPE_X, 0, true>(x, y, rows);
            return;
        }
        auto fixed = reinterpret_cast<const __gm__ SoftmaxV2FixedTilingData*>(tiling);
        if (TILING_KEY_IS(TILINGKEY_FAST_RESIDENT_256)) {
            constexpr uint16_t batch = std::is_same_v<DTYPE_X, float> ? 6 : 5;
            SoftmaxV2FastArch35::PackedRows<DTYPE_X, 256, 16 * batch, batch, 4>(x, y, fixed);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_64)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 1, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_128)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 2, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_256)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 4, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_512)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 8, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_768)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 12, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_1024)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 16, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL_SINGLE)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 3, 1>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_128X64)) {
            SoftmaxV2FastArch35::PackedRows<DTYPE_X, 128, 64, 8>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_128X40)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 128, 40, UniformMode::PartialRows>(x, y, fixed);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_TAIL)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 3, 8>(x, y, fixed->r, fixed->a);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_PAIRED_TAIL)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 1, 16>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_NARROW)) {
            SoftmaxV2FastArch35::Tail<DTYPE_X, 1, 8>(x, y, fixed->r);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_AR)) {
            SoftmaxV2FastArch35::Run<DTYPE_X>(x, y, rows);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_ARA_64X32)) {
            SoftmaxV2FastArch35::Uniform<DTYPE_X, 32, 64, UniformMode::Columns>(x, y);
            return;
        }
        if (TILING_KEY_IS(TILINGKEY_FAST_ARA)) {
            auto matrix = reinterpret_cast<const __gm__ SoftmaxV2ARATilingData*>(tiling);
            SoftmaxV2FastArch35::RunColumns<DTYPE_X>(x, y, matrix->totalRLen, matrix->totalA0Len);
            return;
        }
    }
#endif
    if (TILING_KEY_IS(TILINGKEY_AR_SMALL_R)) {
        SOFTMAX_V2_AR_SMALL_R_IMPL(DTYPE_X, DTYPE_Y);
    } else if (TILING_KEY_IS(TILINGKEY_AR)) {
        SOFTMAX_V2_AR_IMPL(DTYPE_X, DTYPE_Y);
    } else if (TILING_KEY_IS(TILINGKEY_AR_RECOMPUTE)) {
        SOFTMAX_V2_AR_RECOMPUTE_IMPL(DTYPE_X, DTYPE_Y);
    } else if (TILING_KEY_IS(TILINGKEY_ARA)) {
        SOFTMAX_V2_ARA_IMPL(DTYPE_X, DTYPE_Y);
    } else if (TILING_KEY_IS(TILINGKEY_ARA_RECOMPUTE)) {
        SOFTMAX_V2_ARA_RECOMPUTE_IMPL(DTYPE_X, DTYPE_Y);
    }
}
