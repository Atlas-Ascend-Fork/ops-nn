/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file cut_k_processor_5162.h
 * \brief Cut-k dispatcher selecting the full or partial template by whether the fmap window fits in A1.
 */

#ifndef CUT_K_PROCESSOR_5162_H
#define CUT_K_PROCESSOR_5162_H

#include "cut_k_common_5162.h"
#include "cut_k_full_processor_5162.h"
#include "cut_k_partial_processor_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;
template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct CutKProcessor5162 {
    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        const uint64_t khkw = static_cast<uint64_t>(tiling.kernelH) * tiling.kernelW;
        const uint64_t fullK = static_cast<uint64_t>(AlignB(tiling.singleCoreCi, BlockCtx::GK0Fmap)) * khkw;
        const bool al1Full = (tiling.kAL1 == fullK) && (tiling.singleCoreHo <= tiling.hoL1) &&
                             (tiling.singleCoreWo <= tiling.woL1);
        if (al1Full) {
            CutKFullProcessor5162<BlockCtx, TilingData, Scheme, EnableUbPost> processor;
            processor(blockCtx, tiling, x, filter, bias, y, ep);
        } else {
            small_conv_5162_cutk::CutKPartialProcessor5162<BlockCtx, TilingData, Scheme, EnableUbPost> processor;
            processor(blockCtx, tiling, x, filter, bias, y, ep);
        }
    }
};
} // namespace small_conv_5162_ub

#endif // CUT_K_PROCESSOR_5162_H
