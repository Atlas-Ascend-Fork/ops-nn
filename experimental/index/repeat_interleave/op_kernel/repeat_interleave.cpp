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
 * \file repeat_interleave.cpp
 * \brief
 */

#include "arch35/repeat_interleave.h"
#include "arch35/repeat_interleave_small.h"
#include "arch35/repeat_interleave_scalar.h"
#include "arch35/cum_sum_exclusive.h"
#include "arch35/cum_sum_split_batch_simt.h"
#include "arch35/cum_sum_split_repeat_simt.h"
#include "arch35/repeat_interleave_repeat.h"
#include "arch35/repeat_interleave_nc_smid.h"
#include "arch35/repeat_interleave_nc_simt.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/repeat_interleave_fast_arch35.h"
#define FAST_ROWS 701
#define FAST_STRIPS 702
#define FAST_TILES 703
#define FAST_LAST 704
#define FAST_VECTOR_ROWS 705
#define FAST_LAST_FOUR 706
#define FAST_PAIR 707
#define FAST_TRIPLE 708
#define FAST_QUAD 709
#define FAST_NARROW 710
#define FAST_BROADCAST 711
#define FAST_PAGE_FOUR 712
#define FAST_PAGE_EIGHT 713
#define FAST_PAGE_SIX 714
#define FAST_HALF_QUAD 715
#define FAST_KILO_QUAD 716
#define FAST_STRIPS_FOUR 717
#define FAST_TRANSPOSE 718
#define FAST_LAST_VECTOR 719
#define FAST_NARROW_PAGE 720
#define FAST_PIPE_FOUR 721
#define FAST_LAST_THREE 722
#define FAST_PAIR_ROWS 723
#endif

using namespace RepeatInterleave;

#define BATCH_TILING_REPEAT_SCALAR 101
#define BATCH_TILING_REPEAT_TENSOR 102
#define BATCH_TILING_SMID_NON_CONTIGUOUS 103
#define BATCH_TILING_SMID_NON_CONTIGUOUS_CUMSUMINUB 104
#define BATCH_TILING_SMID_NON_CONTIGUOUS_PREFIX_UB 105
#define SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64 3011
#define SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64 3001
#define SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32 3000
#define SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64 3101
#define SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT32 600
#define SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT64 601
#define SCALAR_REPEAT_REPEAT_INT64_SHAPE_INT64 611
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32 201
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64 202
#define SPLIT_REPEAT_SUM_SIMT_ADDR_INT64_CAST 4101
#define SPLIT_REPEAT_SUM_SIMT_ADDR_INT64 4100
#define SPLIT_REPEAT_SUM_SIMT_ADDR_INT32 4000
#define SPLIT_BATCH_SIMT_ADDR_INT64_CAST 5101
#define SPLIT_BATCH_SIMT_ADDR_INT64 5100
#define SPLIT_BATCH_SIMT_ADDR_INT32 5000
#define SPLIT_BATCH_SIMT_ADDR_INT64_CAST_CUMSUMINUB 15101
#define SPLIT_BATCH_SIMT_ADDR_INT64_CUMSUMINUB 15100
#define SPLIT_BATCH_SIMT_ADDR_INT32_CUMSUMINUB 15000
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_INT32 301
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_INT64 302
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT32 303
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT64 304

extern "C" __global__ __aicore__ void repeat_interleave(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KERNEL_TASK_TYPE(FAST_ROWS, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_STRIPS, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_TILES, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_LAST, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_VECTOR_ROWS, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_LAST_FOUR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PAIR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_TRIPLE, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_QUAD, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_NARROW, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_BROADCAST, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PAGE_FOUR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PAGE_EIGHT, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PAGE_SIX, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_HALF_QUAD, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_KILO_QUAD, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_STRIPS_FOUR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_TRANSPOSE, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_LAST_VECTOR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_NARROW_PAGE, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PIPE_FOUR, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_LAST_THREE, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(FAST_PAIR_ROWS, KERNEL_TYPE_AIV_ONLY);
    using RepeatInterleaveFastArch35::VectorMode;
    using Bits = typename std::conditional<sizeof(DTYPE_X) == 2, uint16_t, uint32_t>::type;
    const auto* params = reinterpret_cast<const __gm__ RepeatInterleaveFastData*>(tiling);
    if (TILING_KEY_IS(FAST_PAGE_FOUR)) {
        RepeatInterleaveFastArch35::CopyPage<4, true>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_PAGE_EIGHT)) {
        RepeatInterleaveFastArch35::CopyPage<8, true>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_PAIR)) {
        RepeatInterleaveFastArch35::CopyPage<2>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_TRIPLE)) {
        RepeatInterleaveFastArch35::CopyPage<3>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_QUAD)) {
        RepeatInterleaveFastArch35::CopyPage<4>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_PAGE_SIX)) {
        RepeatInterleaveFastArch35::CopyBroadcast<6>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_HALF_QUAD)) {
        RepeatInterleaveFastArch35::CopyPage<4, false, 512>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_KILO_QUAD)) {
        RepeatInterleaveFastArch35::CopyPage<4, false, 1024>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_STRIPS_FOUR)) {
        RepeatInterleaveFastArch35::CopyFourStrips<sizeof(DTYPE_X)>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_TRANSPOSE)) {
        RepeatInterleaveFastArch35::CopyTransposed(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_LAST_VECTOR)) {
        RepeatInterleaveFastArch35::CopyVectorPage<Bits, 256>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_NARROW_PAGE)) {
        RepeatInterleaveFastArch35::CopyVectorPage<uint32_t, 4096, true>(x, y, params->width);
        return;
    } else if (TILING_KEY_IS(FAST_PIPE_FOUR)) {
        RepeatInterleaveFastArch35::CopyPipeline<sizeof(DTYPE_X) == 2>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_LAST_THREE)) {
        RepeatInterleaveFastArch35::CopyThree<Bits>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_NARROW)) {
        RepeatInterleaveFastArch35::CopyVectors<uint32_t, VectorMode::NARROW, 2>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_BROADCAST)) {
        RepeatInterleaveFastArch35::CopyBroadcast(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_LAST_FOUR)) {
        RepeatInterleaveFastArch35::CopyVectorPage<Bits, 1024 * sizeof(Bits)>(x, y);
        return;
    } else if (TILING_KEY_IS(FAST_VECTOR_ROWS)) {
        RepeatInterleaveFastArch35::CopyVectors<uint32_t, VectorMode::ROWS, 3>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_PAIR_ROWS)) {
        RepeatInterleaveFastArch35::CopyPairs(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_ROWS)) {
        RepeatInterleaveFastArch35::CopySmall<false>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_STRIPS)) {
        RepeatInterleaveFastArch35::CopySmall<true>(x, y, params);
        return;
    } else if (TILING_KEY_IS(FAST_TILES)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveFastData, data, tiling);
        RepeatInterleaveFastArch35::CopyTiles(x, y, data);
        return;
    } else if (TILING_KEY_IS(FAST_LAST)) {
        const uint32_t copies = params->copies;
        if (copies == 2) {
            RepeatInterleaveFastArch35::CopyVectors<Bits, VectorMode::LAST, 2>(x, y, params);
        } else if (copies == 3) {
            RepeatInterleaveFastArch35::CopyVectors<Bits, VectorMode::LAST, 3>(x, y, params);
        } else {
            RepeatInterleaveFastArch35::CopyVectors<Bits, VectorMode::LAST, 4>(x, y, params);
        }
        return;
    }
#endif
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    TPipe pipe;
    if (TILING_KEY_IS(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSmall, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSmall& tilingInfo = tilingData;
        RepeatInterleaveSmall<DTYPE_X, DTYPE_REPEATS, int32_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSmall, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSmall& tilingInfo = tilingData;
        RepeatInterleaveSmall<DTYPE_X, DTYPE_REPEATS, int64_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_REPEAT_SCALAR)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNorm, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNorm& tilingInfo = tilingData;
        if (tilingInfo.repeatsCount == 0) {
            return;
        }
        RepeatInterleave::RepeatInterleaveScalarImpl<DTYPE_X, DTYPE_REPEATS> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_REPEAT_TENSOR)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNorm, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNorm& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveImpl<DTYPE_X, DTYPE_REPEATS> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SMID_NON_CONTIGUOUS)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNc, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNc& tilingInfo = tilingData;
        if (tilingInfo.repeatScalarValue == -1) {
            KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
            RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveTilingKernelDataNc>
                cumsumOp(tilingInfo, pipe);
            cumsumOp.Init(x, repeats, y, userWs);
            cumsumOp.Process();
            SyncAll();
            pipe.Reset();
        }
        RepeatInterleave::RepeatInterleaveNcImpl<DTYPE_X, DTYPE_REPEATS, BATCH_TILING_SMID_NON_CONTIGUOUS> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SMID_NON_CONTIGUOUS_CUMSUMINUB)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNc, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNc& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveNcImpl<DTYPE_X, DTYPE_REPEATS, BATCH_TILING_SMID_NON_CONTIGUOUS_CUMSUMINUB>
            op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SMID_NON_CONTIGUOUS_PREFIX_UB)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNc, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNc& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveNcImpl<DTYPE_X, DTYPE_REPEATS, BATCH_TILING_SMID_NON_CONTIGUOUS_PREFIX_UB> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int32_t> simtSplitBatchOp(tilingInfo,
                                                                                                          pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int64_t> simtSplitBatchOp(tilingInfo,
                                                                                                          pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT64_CAST)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, int64_t, int64_t> simtSplitBatchOp(tilingInfo, pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT32_CUMSUMINUB)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int32_t, true> simtSplitBatchOp(
            tilingInfo, pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT64_CUMSUMINUB)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int64_t, true> simtSplitBatchOp(
            tilingInfo, pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_BATCH_SIMT_ADDR_INT64_CAST_CUMSUMINUB)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::SplitBatchSimt<DTYPE_X, DTYPE_REPEATS, int64_t, int64_t, true> simtSplitBatchOp(tilingInfo,
                                                                                                          pipe);
        simtSplitBatchOp.Init(x, repeats, y, userWs);
        simtSplitBatchOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_SUM_SIMT_ADDR_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleave::SplitRepeatSumSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int32_t> simtOp(tilingInfo, pipe);
        simtOp.Init(x, repeats, y, userWs);
        simtOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_SUM_SIMT_ADDR_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleave::SplitRepeatSumSimt<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, int64_t> simtOp(tilingInfo, pipe);
        simtOp.Init(x, repeats, y, userWs);
        simtOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_SUM_SIMT_ADDR_INT64_CAST)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveCumSumTilingData, tilingData, tiling);
        const RepeatInterleaveCumSumTilingData& tilingInfo = tilingData;
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveCumSumTilingData> op(
            tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleave::SplitRepeatSumSimt<DTYPE_X, DTYPE_REPEATS, int64_t, int64_t> simtOp(tilingInfo, pipe);
        simtOp.Init(x, repeats, y, userWs);
        simtOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, int64_t> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int32_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT32)) {
        // repeats仅有一个值：直接按totalRepeatSum整除/取余计算输入位置，无需cumsum前缀和
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        RepeatInterleaveRepeatImpl<DTYPE_X, int32_t, DTYPE_REPEATS, DTYPE_REPEATS, true> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT64)) {
        // repeats仅有一个值：直接按totalRepeatSum整除/取余计算输入位置，无需cumsum前缀和
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS, true> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SCALAR_REPEAT_REPEAT_INT64_SHAPE_INT64)) {
        // repeats仅有一个值：直接按totalRepeatSum整除/取余计算输入位置，无需cumsum前缀和
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS, true> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_INT32)) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        if (tilingInfo.totalOutSize == 0) {
            return;
        }
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int32_t, RepeatInterleaveTilingKernelDataSimt>
            cumsumOp(tilingInfo, pipe);
        cumsumOp.Init(x, repeats, y, userWs);
        cumsumOp.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int32_t, false> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_INT64)) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        if (tilingInfo.totalOutSize == 0) {
            return;
        }
        RepeatInterleave::CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveTilingKernelDataSimt>
            cumsumOp(tilingInfo, pipe);
        cumsumOp.Init(x, repeats, y, userWs);
        cumsumOp.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int64_t, false> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT32)) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        if (tilingInfo.totalOutSize == 0) {
            return;
        }
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int32_t, true> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT64)) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        if (tilingInfo.totalOutSize == 0) {
            return;
        }
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int64_t, true> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    }
    return;
}
