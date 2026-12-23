/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Entry of the smallkernel weight_partload template of this chip.
#ifndef WEIGHT_PARTLOAD_PIPELINE_5162_H
#define WEIGHT_PARTLOAD_PIPELINE_5162_H

#include "../conv2d_small_kernel_traits_5162.h"
#include "weight_partload_processor_5162.h"

namespace small_conv_5162 {

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, small_conv::ConvFormat WeightFmt, typename TilingData>
struct WeightPartloadPipeline5162 {
    using Traits = SmallTraits5162<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = small_conv::BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt>;
    using Scheme = small_conv::HwScheme<BlockCtxT, TilingData>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                      const ExtendParams* ep) const
    {
        small_conv::BlockScheduler<BlockCtxT, TilingData, Scheme> scheduler;
        BlockCtxT blockCtx = scheduler(tiling);
        if (!blockCtx.active || blockCtx.actualCo == 0) {
            return;
        }
        WeightPartloadProcessor5162<BlockCtxT, TilingData, Scheme> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_PIPELINE_5162_H
