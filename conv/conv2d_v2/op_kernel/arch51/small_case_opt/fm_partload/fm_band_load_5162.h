/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Whole-window fmap band loader of this chip: the first A1 band and the next band issued at the band gate of
// the first K step of a band. Shared by the fm_partload family and the cut-k full processor.
#ifndef FM_BAND_LOAD_5162_H
#define FM_BAND_LOAD_5162_H

#include "../conv2d_small_kernel_traits_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;
using small_conv::FmapRange;

template <typename BlockCtx, typename TilingData>
struct FmBandLoad5162 {
    using FmapT = typename BlockCtx::FmapT;
    static constexpr uint32_t BAND_ROWS_PER_BAND = 2;

    LoadFmapWindowBandTool5162<BlockCtx, TilingData> loadBand_;

    // End row (window coordinates) of the band read window that starts at hoOff.
    __aicore__ inline uint32_t BandReadEnd(const TilingData& tiling, const FmapRange& w, uint32_t hoOff,
                                           uint32_t curHo) const
    {
        uint32_t dilatedKH = 1 + (static_cast<uint32_t>(tiling.kh) - 1) * static_cast<uint32_t>(tiling.dilationH);
        uint32_t end = hoOff * static_cast<uint32_t>(tiling.strideH) +
                       (curHo - 1) * static_cast<uint32_t>(tiling.strideH) + dilatedKH;
        if (end > static_cast<uint32_t>(w.curHi)) {
            end = static_cast<uint32_t>(w.curHi);
        }
        return end;
    }

    // A1 band loading: the first band is the read window of the first row chunk.
    __aicore__ inline void LoadFirstBand(const TilingData& tiling, const BlockCtx& blockCtx,
                                         const FmapRange& blockWindow, const GlobalTensor<FmapT>& fmapGm,
                                         LocalTensor<FmapT>& al1, uint32_t windowElems, uint32_t curGroupCin) const
    {
        uint32_t band0Rows = blockCtx.hoL0;
        if (band0Rows > blockCtx.actualHo) {
            band0Rows = blockCtx.actualHo;
        }
        uint32_t band0End = BandReadEnd(tiling, blockWindow, 0, band0Rows);
        loadBand_(tiling, fmapGm, al1, 0, band0End, blockWindow.orgWin, windowElems, blockWindow.hiStart,
                  blockWindow.wiStart, curGroupCin);
        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
    }

    // Band gate: consume the ready of the current band at the first K step of a band, then issue the next band.
    __aicore__ inline void GateNextBand(const TilingData& tiling, const BlockCtx& blockCtx,
                                        const FmapRange& blockWindow, const GlobalTensor<FmapT>& fmapGm,
                                        LocalTensor<FmapT>& al1, uint32_t windowElems, uint32_t curGroupCin,
                                        uint32_t chunkHoOff, uint32_t& nextBandHoOff, bool& bandGatePending) const
    {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
        uint32_t curBandRows = (chunkHoOff == 0) ? blockCtx.hoL0 : BAND_ROWS_PER_BAND * blockCtx.hoL0;
        uint32_t nextHoOff = chunkHoOff + curBandRows;
        if (nextHoOff < blockCtx.actualHo) {
            uint32_t nextRows = BAND_ROWS_PER_BAND * blockCtx.hoL0;
            if (nextHoOff + nextRows > blockCtx.actualHo) {
                nextRows = blockCtx.actualHo - nextHoOff;
            }
            uint32_t bandStart = BandReadEnd(tiling, blockWindow, chunkHoOff, curBandRows);
            uint32_t bandEnd = BandReadEnd(tiling, blockWindow, nextHoOff, nextRows);
            loadBand_(tiling, fmapGm, al1, bandStart, bandEnd - bandStart, blockWindow.orgWin, windowElems,
                      blockWindow.hiStart, blockWindow.wiStart, curGroupCin);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
        }
        nextBandHoOff = nextHoOff;
        bandGatePending = false;
    }
};

} // namespace small_conv_5162_ub

#endif // FM_BAND_LOAD_5162_H
