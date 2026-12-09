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
 * \file dual_level_quant_batch_matmul_basic_block.h
 * \brief
 */
#pragma once

#include "../dual_level_quant_batch_matmul_tiling_data.h"
#include "tool_arch35.h"

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_dual_level_scale.h"

namespace DualLevelQuantBatchMatmul::Arch35 {

LOCAL_TEMPLATE_CLASS_PARAMS
class DualLevelQuantMatmulBasicBlock {
public:
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::zn_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelQbmmWithDualLevelScaleMx, true>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, x1Type, LayoutA, x2Type, LayoutB, yType, LayoutC, float,
                                               LayoutC>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueDualLevelScale<yType>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, 0, LayoutA, LayoutB, x1Type>;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, Mmad, Epilogue, Scheduler>;
    using Params = typename Kernel::Params;

    __aicore__ inline void Init(__gm__ x1Type* x1, __gm__ x2Type* x2, __gm__ x1Level0ScaleType* x1Level0Scale,
                                __gm__ x1Level1ScaleType* x1Level1Scale, __gm__ x2Level0ScaleType* x2Level0Scale,
                                __gm__ x2Level1ScaleType* x2Level1Scale, __gm__ biasType* bias, __gm__ yType* y,
                                const DualLevelQuantBatchMatmulBasicTilingData* tilingData)
    {
        const auto& tiling = *tilingData;
        const auto biasAddr = hasBias && tiling.hasBias ? reinterpret_cast<GM_ADDR>(bias) : nullptr;
        params_.problemShape = ProblemShape{tiling.mSize, tiling.nSize, tiling.kSize, 1L};
        params_.mmadParams.aGmAddr = reinterpret_cast<GM_ADDR>(x1);
        params_.mmadParams.bGmAddr = reinterpret_cast<GM_ADDR>(x2);
        params_.mmadParams.scaleAGmAddr = reinterpret_cast<GM_ADDR>(x1Level1Scale);
        params_.mmadParams.scaleBGmAddr = reinterpret_cast<GM_ADDR>(x2Level1Scale);
        params_.mmadParams.cGmAddr = reinterpret_cast<GM_ADDR>(y);
        params_.mmadParams.biasGmAddr = biasAddr;
        params_.schParams = {tiling.mL1Size,           tiling.nL1Size,           tiling.mTailTile, tiling.nTailTile,
                             tiling.mBaseTailSplitCnt, tiling.nBaseTailSplitCnt, tiling.mTailMain, tiling.nTailMain};
        params_.epilogueParams = {
            reinterpret_cast<__gm__ float*>(x1Level0Scale),
            reinterpret_cast<__gm__ float*>(x2Level0Scale),
            reinterpret_cast<__gm__ float*>(biasAddr),
            y,
            tiling.nSize,
            tiling.mL1Size,
            tiling.nL1Size,
            static_cast<int64_t>(Blaze::Gemm::CeilDiv(static_cast<uint64_t>(tiling.kSize),
                                                      static_cast<uint64_t>(tiling.level0GroupSize)))};
    }

    __aicore__ inline void Process()
    {
        Kernel kernel;
        kernel(params_);
    }

private:
    Params params_{};
};

} // namespace DualLevelQuantBatchMatmul::Arch35
