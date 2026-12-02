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
 * \file copy_z_dz.h
 * \brief ChunkLoss arch35 Z / dZ / dH LocalTensor 拷贝助手
 *
 * 封装 GM↔UB 的 DataCopy / DataCopyPad 分块读写。
 * ZFull 采用 N-tile 紧凑布局：[nt][tileM][kTileN]。
 * 小 V：fp32；大 V：Element（CAST_RINT 存 / CAST_NONE 读）。
 */
#ifndef CHUNKLOSS_ARCH35_COPY_Z_DZ_H_
#define CHUNKLOSS_ARCH35_COPY_Z_DZ_H_

#include "../chunk_loss_common_arch35.h"

namespace NsChunkLoss {

// Packed ZFull address: [nt][tileM][kTileN] within a stripe; n0 may carry column offset (stub).
CHUNKLOSS_DEVICE uint64_t ZPackedAddr(uint64_t zBase, uint32_t tileM, uint32_t row, uint32_t n0)
{
    const uint32_t nt = n0 / kTileN;
    const uint32_t col = n0 % kTileN;
    return zBase + (static_cast<uint64_t>(nt) * tileM + row) * kTileN + col;
}

// Store Z/dZ tile into packed ZFull (pitch = tileM x kTileN per N-tile).
template <typename Element>
CHUNKLOSS_DEVICE void StoreDzTile(AscendC::GlobalTensor<Element> gmZ, AscendC::LocalTensor<Element>& ub, uint64_t zBase,
                                  uint32_t rowBegin, uint32_t rows, uint32_t n0, uint32_t actualN, uint32_t tileM,
                                  uint32_t srcCol = 0, uint32_t srcStride = kTileN)
{
    if (actualN == 0u || rows == 0u) {
        return;
    }
    const uint32_t colOff = n0 % kTileN;
    const uint64_t tileBase = ZPackedAddr(zBase, tileM, rowBegin, n0) - colOff;
    // Fast path: N-tile aligned full tile via DataCopyPad (blockLen in bytes).
    if (colOff == 0u && srcCol == 0u && srcStride == kTileN && actualN == kTileN) {
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(kTileN * sizeof(Element)),
                                          0, 0, 0};
        AscendC::DataCopyPad(gmZ[tileBase], ub, params);
        return;
    }
    bool srcAligned = colOff == 0u && srcCol == 0u && srcStride == kTileN &&
                      ((kTileN - actualN) * sizeof(Element)) % kUbBlockBytes == 0;
    if (srcAligned) {
        uint32_t srcGapBlocks = ((kTileN - actualN) * sizeof(Element)) / kUbBlockBytes;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(actualN * sizeof(Element)),
                                          srcGapBlocks, static_cast<uint32_t>((kTileN - actualN) * sizeof(Element)), 0};
        AscendC::DataCopyPad(gmZ[tileBase], ub, params);
        return;
    }
    // Stub / column offset: MTE when both GM and UB src are 32B-aligned; else scalar write.
    const uint32_t bytes = actualN * static_cast<uint32_t>(sizeof(Element));
    if (((colOff * sizeof(Element)) % kUbBlockBytes) != 0u || ((srcCol * sizeof(Element)) % kUbBlockBytes) != 0u) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < actualN; ++c) {
                gmZ.SetValue(ZPackedAddr(zBase, tileM, rowBegin + r, n0 + c), ub.GetValue(r * srcStride + srcCol + c));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        return;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyPad(gmZ[ZPackedAddr(zBase, tileM, rowBegin + r, n0)], ub[r * srcStride + srcCol],
                             {1, bytes, 0, 0, 0});
    }
}

// Load packed Element ZFull into float logits (via dzUb cast).
template <typename Element>
CHUNKLOSS_DEVICE void LoadZAsLogits(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
                                    AscendC::GlobalTensor<Element> gmZ, uint64_t zBase, uint32_t rowBegin,
                                    uint32_t rows, uint32_t n0, uint32_t actualN, uint32_t tileM)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    if (actualN == 0u || rows == 0u) {
        AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        return;
    }
    const uint32_t colOff = n0 % kTileN;
    if (colOff == 0u) {
        const uint64_t tileBase = ZPackedAddr(zBase, tileM, rowBegin, n0);
        AscendC::GlobalTensor<Element> src = gmZ[tileBase];
        if (actualN == kTileN) {
            AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                                  static_cast<uint32_t>(kTileN * sizeof(Element)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<Element> fullPad{false, 0, 0, static_cast<Element>(0)};
            AscendC::DataCopyPad(dzUb, src, fullParams, fullPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
            return;
        }
        AscendC::Duplicate(dzUb, static_cast<Element>(0), rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        bool dstAligned = ((kTileN - actualN) * sizeof(Element)) % kUbBlockBytes == 0;
        if (dstAligned) {
            uint32_t dstGapBlocks = ((kTileN - actualN) * sizeof(Element)) / kUbBlockBytes;
            AscendC::DataCopyExtParams params{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(actualN * sizeof(Element)),
                static_cast<uint32_t>((kTileN - actualN) * sizeof(Element)), dstGapBlocks, 0};
            AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, static_cast<Element>(0)};
            AscendC::DataCopyPad(dzUb, src, params, pad);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(dzUb[r * kTileN], src[static_cast<uint64_t>(r) * kTileN],
                                     {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0},
                                     {false, 0, 0, static_cast<Element>(0)});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = actualN; c < kTileN; ++c) {
                logits.SetValue(r * kTileN + c, kPadLogit);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        return;
    }
    // Stub：标量读 Element → UB，再 Cast（避免 bf16 static_cast）。
    AscendC::Duplicate(dzUb, static_cast<Element>(0), rows * kTileN);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < actualN; ++c) {
            dzUb.SetValue(r * kTileN + c, gmZ.GetValue(ZPackedAddr(zBase, tileM, rowBegin + r, n0 + c)));
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = actualN; c < kTileN; ++c) {
            logits.SetValue(r * kTileN + c, kPadLogit);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
}

// Load packed fp32 ZFull into float logits (pad tail with kPadLogit; stub aligns then copies).
CHUNKLOSS_DEVICE void LoadZAsLogits(AscendC::LocalTensor<float>& logits, AscendC::GlobalTensor<float> gmZ,
                                    uint64_t zBase, uint32_t rowBegin, uint32_t rows, uint32_t n0, uint32_t actualN,
                                    uint32_t tileM)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    if (actualN == 0u || rows == 0u) {
        AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        return;
    }
    const uint32_t colOff = n0 % kTileN;
    if (colOff == 0u) {
        const uint64_t tileBase = ZPackedAddr(zBase, tileM, rowBegin, n0);
        AscendC::GlobalTensor<float> src = gmZ[tileBase];
        if (actualN == kTileN) {
            AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                                  static_cast<uint32_t>(kTileN * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> fullPad{false, 0, 0, 0.0f};
            AscendC::DataCopyPad(logits, src, fullParams, fullPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }
        AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        bool dstAligned = ((kTileN - actualN) * sizeof(float)) % kUbBlockBytes == 0;
        if (dstAligned) {
            uint32_t dstGapBlocks = ((kTileN - actualN) * sizeof(float)) / kUbBlockBytes;
            AscendC::DataCopyExtParams params{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(actualN * sizeof(float)),
                static_cast<uint32_t>((kTileN - actualN) * sizeof(float)), dstGapBlocks, 0};
            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            AscendC::DataCopyPad(logits, src, params, pad);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(logits[r * kTileN], src[static_cast<uint64_t>(r) * kTileN],
                                     {1, static_cast<uint32_t>(actualN * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0.0f});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        return;
    }
    // Copy within one packed row before shifting away the alignment padding.
    AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    const uint32_t alignN = n0 & ~7u;
    const uint32_t pad = n0 - alignN;
    const uint32_t need = (actualN + pad + 7u) & ~7u;
    const uint32_t nt = alignN / kTileN;
    const uint32_t colA = alignN % kTileN;
    if (need <= kTileN - colA) {
        const uint64_t srcBase = zBase + (static_cast<uint64_t>(nt) * tileM + rowBegin) * kTileN + colA;
        uint32_t dstGapBlocks = ((kTileN - need) * sizeof(float)) / kUbBlockBytes;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(need * sizeof(float)),
                                          static_cast<uint32_t>((kTileN - need) * sizeof(float)), dstGapBlocks, 0};
        AscendC::DataCopyPadExtParams<float> padP{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(logits, gmZ[srcBase], params, padP);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (pad > 0u) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < actualN; ++c) {
                    logits.SetValue(r * kTileN + c, logits.GetValue(r * kTileN + pad + c));
                }
                for (uint32_t c = actualN; c < kTileN; ++c) {
                    logits.SetValue(r * kTileN + c, kPadLogit);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        }
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < actualN; ++c) {
            logits.SetValue(r * kTileN + c, gmZ.GetValue(ZPackedAddr(zBase, tileM, rowBegin + r, n0 + c)));
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
}

CHUNKLOSS_DEVICE void CopyLogits(AscendC::LocalTensor<float>& logits, AscendC::GlobalTensor<float> gmRows,
                                 uint32_t rows, uint32_t actualN)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    if (actualN == kTileN) {
        AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                              static_cast<uint32_t>(kTileN * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> fullPad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(logits, gmRows, fullParams, fullPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        return;
    }
    AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyPad(logits[r * kTileN], gmRows[r * kTileN],
                             {1, static_cast<uint32_t>(actualN * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0.0f});
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
}

CHUNKLOSS_DEVICE void LoadDhTile(AscendC::LocalTensor<float>& ub, AscendC::GlobalTensor<float> gmDhAcc, uint64_t dhBase,
                                 uint32_t rowBegin, uint32_t rows, uint32_t h0, uint32_t actualH, uint32_t h,
                                 bool packed = false)
{
    AscendC::GlobalTensor<float> src = gmDhAcc[dhBase + static_cast<uint64_t>(rowBegin) * h + h0];
    if (packed) {
        AscendC::DataCopyPadExtParams<float> noPad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(ub, src, {1, static_cast<uint32_t>(rows * h * sizeof(float)), 0, 0, 0}, noPad);
        return;
    }
    if (actualH == kTileH && h == kTileH) {
        AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                              static_cast<uint32_t>(kTileH * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> fullPad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(ub, src, fullParams, fullPad);
        return;
    }
    uint32_t dstGapBlocks = ((kTileH - actualH) * sizeof(float)) / kUbBlockBytes;
    AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(actualH * sizeof(float)),
                                      static_cast<uint32_t>((h - actualH) * sizeof(float)), dstGapBlocks, 0};
    AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    AscendC::DataCopyPad(ub, src, params, pad);
}

CHUNKLOSS_DEVICE void StoreDhTile(AscendC::GlobalTensor<float> gmDhAcc, AscendC::LocalTensor<float>& ub,
                                  uint64_t dhBase, uint32_t rowBegin, uint32_t rows, uint32_t h0, uint32_t actualH,
                                  uint32_t h)
{
    AscendC::GlobalTensor<float> dst = gmDhAcc[dhBase + static_cast<uint64_t>(rowBegin) * h + h0];
    if (actualH == kTileH && h == kTileH) {
        AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                              static_cast<uint32_t>(kTileH * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(dst, ub, fullParams);
        return;
    }
    uint32_t srcGapBlocks = ((kTileH - actualH) * sizeof(float)) / kUbBlockBytes;
    AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(actualH * sizeof(float)),
                                      srcGapBlocks, static_cast<uint32_t>((h - actualH) * sizeof(float)), 0};
    AscendC::DataCopyPad(dst, ub, params);
}

template <typename Element>
CHUNKLOSS_DEVICE void StoreDhElem(AscendC::GlobalTensor<Element> gmDH, AscendC::LocalTensor<Element>& ub,
                                  uint64_t gmOffset, uint32_t rows, uint32_t actualH, uint32_t h)
{
    AscendC::GlobalTensor<Element> dst = gmDH[gmOffset];
    if (actualH == kTileH && h == kTileH) {
        AscendC::DataCopyExtParams fullParams{static_cast<uint16_t>(rows),
                                              static_cast<uint32_t>(kTileH * sizeof(Element)), 0, 0, 0};
        AscendC::DataCopyPad(dst, ub, fullParams);
        return;
    }
    bool srcAligned = ((kTileH - actualH) * sizeof(Element)) % kUbBlockBytes == 0;
    if (srcAligned) {
        uint32_t srcGapBlocks = ((kTileH - actualH) * sizeof(Element)) / kUbBlockBytes;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(actualH * sizeof(Element)),
                                          srcGapBlocks, static_cast<uint32_t>((h - actualH) * sizeof(Element)), 0};
        AscendC::DataCopyPad(dst, ub, params);
        return;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyPad(dst[static_cast<uint64_t>(r) * h], ub[r * kTileH],
                             {1, static_cast<uint32_t>(actualH * sizeof(Element)), 0, 0, 0});
    }
}

} // namespace NsChunkLoss

#endif
