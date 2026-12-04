/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * WeightPartloadPipeline: entry point of the CONV_SMALL_KERNEL_WEIGHT_PARTLOAD key.
 * Wires the IsHwMode-selected spatial scheme with the weight-partload strategy; FmMode
 * is decided by the dispatch: SPLIT when kAL1 < full K, FULL otherwise (the tiling's
 * fmap-fullload decision is authoritative).
 */
#ifndef WEIGHT_PARTLOAD_PIPELINE_H
#define WEIGHT_PARTLOAD_PIPELINE_H

#include "weight_partload_processor.h"
#include "weight_partload_inner_batch_processor.h"
#include "../spatial/m_scheme.h"
#include "../spatial/hw_scheme.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode, bool OneBatch,
          int8_t InnerBatchMode, bool Folded = (InnerBatchMode != 0)>
struct WpProcessorSelect {
    using Type = WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch>;
};
template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode, bool OneBatch,
          int8_t InnerBatchMode>
struct WpProcessorSelect<BlockCtx, TilingData, Scheme, FmMode, OneBatch, InnerBatchMode, true> {
    using Type = WeightPartloadInnerBatchProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch, InnerBatchMode>;
};

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, ConvFormat WeightFmt, bool IsHwMode, FmapLoadMode FmMode, bool OneBatch, typename TilingData,
          int8_t InnerBatchMode = 0>
struct WeightPartloadPipeline {
    using Traits = SmallTraits<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt>;
    using Scheme = typename SchemeSelect<IsHwMode, HwScheme<BlockCtxT, TilingData>,
                                         MScheme<BlockCtxT, TilingData>>::Type;
    using Processor = typename WpProcessorSelect<BlockCtxT, TilingData, Scheme, FmMode, OneBatch, InnerBatchMode>::Type;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                      const ExtendParams* ep) const
    {
        BlockScheduler<BlockCtxT, TilingData, Scheme> scheduler;
        BlockCtxT blockCtx = scheduler(tiling);
        if (!blockCtx.active || blockCtx.actualCo == 0)
            return;
        Processor processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};

} // namespace small_conv

#endif // WEIGHT_PARTLOAD_PIPELINE_H
