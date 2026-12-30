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
 * \file scatter_elements_v2_bucket_radix.h
 * \brief Group packed scatter records by byte key in UB.
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_RADIX_H_
#define SCATTER_ELEMENTS_V2_BUCKET_RADIX_H_

#include "scatter_elements_v2_common.h"

namespace ScatterElements::ScatterBucket::ByteRadix {
using namespace AscendC::Reg;
using AscendC::Reg::GatherMaskMode;

__simd_vf__ inline void BuildHistogramAndCopyKeys(__ubuf__ uint8_t* srcValue, __ubuf__ uint8_t* tmpSrc,
                                                  __ubuf__ uint16_t* counts, __ubuf__ uint16_t* exclusiveSum,
                                                  const uint32_t count)
{
    // Persist both per-bucket counts and exclusive offsets for directory emission.
    const uint16_t repeatTime = (count + GetVecLen() - 1U) / GetVecLen();

    RegTensor<uint16_t> distributeHistP0;
    RegTensor<uint16_t> distributeHistP1;
    RegTensor<uint16_t> cumulativeHistP0;
    RegTensor<uint16_t> cumulativeHistP1;

    MaskReg b16FullMask = CreateMask<uint16_t>();

    Duplicate(distributeHistP0, 0, b16FullMask);
    Duplicate(distributeHistP1, 0, b16FullMask);
    Duplicate(cumulativeHistP0, 0, b16FullMask);
    Duplicate(cumulativeHistP1, 0, b16FullMask);

    uint32_t currCount = count;

    for (uint16_t i = 0; i < repeatTime; i++) {
        MaskReg maskReg = UpdateMask<uint8_t>(currCount);
        RegTensor<uint8_t> b8Reg;
        Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(b8Reg, srcValue, GetVecLen());

        Reg::StoreAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(tmpSrc, b8Reg, GetVecLen(), maskReg);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(distributeHistP0, b8Reg,
                                                                                          maskReg);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::FREQUENCY>(distributeHistP1, b8Reg,
                                                                                          maskReg);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(cumulativeHistP0, b8Reg,
                                                                                           maskReg);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(cumulativeHistP1, b8Reg,
                                                                                           maskReg);
    }

    Reg::StoreAlign(counts, distributeHistP0, b16FullMask);
    Reg::StoreAlign(counts + GetVecLen() / sizeof(uint16_t), distributeHistP1, b16FullMask);
    RegTensor<uint16_t> exclusiveSumP0;
    RegTensor<uint16_t> exclusiveSumP1;
    Sub(exclusiveSumP0, cumulativeHistP0, distributeHistP0, b16FullMask);
    Sub(exclusiveSumP1, cumulativeHistP1, distributeHistP1, b16FullMask);

    Reg::StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(exclusiveSum, exclusiveSumP0,
                                                             GetVecLen() / sizeof(uint16_t), b16FullMask);
    Reg::StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(exclusiveSum, exclusiveSumP1,
                                                             GetVecLen() / sizeof(uint16_t), b16FullMask);
}

__simd_vf__ inline void SortVectorKeys(__ubuf__ uint8_t* srcValueU8, __ubuf__ uint8_t* srcValueU8Back,
                                       __ubuf__ uint8_t* inputIndexAddr, uint32_t count)
{
    const uint16_t repeatTime = (count + GetVecLen() - 1U) / GetVecLen();
    __ubuf__ uint8_t* srcAddr = srcValueU8;
    __ubuf__ uint8_t* srcAddrTmp = srcValueU8;
    __ubuf__ uint8_t* indexAddr = inputIndexAddr;
    __ubuf__ uint8_t* indexAddrTmp = inputIndexAddr;
    RegTensor<uint8_t> srcReg;
    RegTensor<uint8_t> indexReg;
    RegTensor<int8_t> shiftOffset;
    RegTensor<uint8_t> last2BitsMask;
    constexpr uint8_t last2BitMaskVal = 3;
    MaskReg fullMaskB8 = CreateMask<uint8_t>();

    RegTensor<int8_t> bucketIndex;
    Arange(bucketIndex, 0);

    __ubuf__ uint8_t* outputIndex = inputIndexAddr;
    uint32_t tmpCount = count;
    for (uint16_t j = 0; j < repeatTime; ++j) {
        MaskReg reg = UpdateMask<uint8_t>(tmpCount);
        Reg::StoreAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(
            outputIndex, reinterpret_cast<RegTensor<uint8_t>&>(bucketIndex), GetVecLen(), reg);
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    Duplicate(shiftOffset, 0, fullMaskB8);
    Duplicate(last2BitsMask, last2BitMaskVal, fullMaskB8);

    // Clear AR to make sure Squeeze is not affected by other operations.
    ClearSpr<SpecialPurposeReg::AR>();
    // Sort four 2-bit digits within each vector; permutation entries remain relative to that vector.
    for (uint16_t i = 0; i < 4; ++i) {
        indexAddr = inputIndexAddr;
        UnalignRegForStore unalignIndex;
        uint32_t currCount = count;
        for (uint16_t j = 0; j < repeatTime; ++j) {
            MaskReg maskReg = UpdateMask<uint8_t>(currCount);

            Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(srcReg, srcAddr, GetVecLen());
            Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(indexReg, indexAddr, GetVecLen());
            RegTensor<uint8_t> shift2BitsReg;
            ShiftRight(shift2BitsReg, srcReg, shiftOffset, maskReg);

            And(shift2BitsReg, shift2BitsReg, last2BitsMask, maskReg);
            MaskReg cmpMask0;
            MaskReg cmpMask1;
            MaskReg cmpMask2;
            MaskReg cmpMask3;
            CompareScalar<uint8_t, CMPMODE::EQ>(cmpMask0, shift2BitsReg, 0, maskReg);
            CompareScalar<uint8_t, CMPMODE::EQ>(cmpMask1, shift2BitsReg, 1, maskReg);
            CompareScalar<uint8_t, CMPMODE::EQ>(cmpMask2, shift2BitsReg, 2, maskReg);
            CompareScalar<uint8_t, CMPMODE::EQ>(cmpMask3, shift2BitsReg, 3, maskReg);
            RegTensor<uint8_t> gatherRes0;
            RegTensor<uint8_t> gatherRes1;
            RegTensor<uint8_t> gatherRes2;
            RegTensor<uint8_t> gatherRes3;

            Squeeze<uint8_t, GatherMaskMode::STORE_REG>(gatherRes0, indexReg, cmpMask0);
            Reg::StoreUnAlign(indexAddrTmp, gatherRes0, unalignIndex);
            Squeeze<uint8_t, GatherMaskMode::STORE_REG>(gatherRes1, indexReg, cmpMask1);
            Reg::StoreUnAlign(indexAddrTmp, gatherRes1, unalignIndex);
            Squeeze<uint8_t, GatherMaskMode::STORE_REG>(gatherRes2, indexReg, cmpMask2);
            Reg::StoreUnAlign(indexAddrTmp, gatherRes2, unalignIndex);
            Squeeze<uint8_t, GatherMaskMode::STORE_REG>(gatherRes3, indexReg, cmpMask3);
            Reg::StoreUnAlign(indexAddrTmp, gatherRes3, unalignIndex);
        }
        Reg::StoreUnAlignPost(indexAddrTmp, unalignIndex);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        indexAddr = inputIndexAddr;
        srcAddr = srcValueU8;
        srcAddrTmp = srcValueU8;
        __ubuf__ uint8_t* tmpSrcAddr = srcValueU8Back;
        currCount = count;
        for (uint16_t j = 0; j < repeatTime; ++j) {
            MaskReg maskReg = UpdateMask<uint8_t>(currCount);
            RegTensor<uint8_t> selectData;
            RegTensor<uint8_t> tmpIndexReg;
            Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(srcReg, tmpSrcAddr, GetVecLen());
            Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(tmpIndexReg, indexAddr, GetVecLen());
            Gather(selectData, srcReg, tmpIndexReg);
            Reg::StoreAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(srcAddrTmp, selectData, GetVecLen(), maskReg);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        ClearSpr<SpecialPurposeReg::AR>();
        Adds(shiftOffset, shiftOffset, 2, fullMaskB8);
    }
}

__simd_vf__ inline void ScatterPackedRecords(__ubuf__ uint8_t* srcU8, __ubuf__ uint8_t* localPerm,
                                             __ubuf__ uint16_t* exclusiveSumOrigin, __ubuf__ uint32_t* records,
                                             __ubuf__ uint32_t* output, uint32_t count)
{
    const uint16_t repeatTime = (count + GetVecLen() - 1U) / GetVecLen();
    RegTensor<uint8_t> key;
    RegTensor<uint16_t> indexU16Bucket0;
    RegTensor<uint16_t> indexU16Bucket1;
    MaskReg fullMaskB16 = CreateMask<uint16_t>();
    MaskReg fullMaskB8 = CreateMask<uint8_t>();

    RegTensor<int16_t> bucketLocalIndex0;
    RegTensor<int16_t> bucketLocalIndex1;
    Arange(bucketLocalIndex0, 0);
    Arange(bucketLocalIndex1, static_cast<int16_t>(GetVecLen() / sizeof(uint16_t)));

    RegTensor<uint16_t> bucketOffset0;
    RegTensor<uint16_t> bucketOffset1;
    Reg::LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(bucketOffset0, exclusiveSumOrigin,
                                                            GetVecLen() / sizeof(uint16_t));
    Reg::LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(bucketOffset1, exclusiveSumOrigin,
                                                            GetVecLen() / sizeof(uint16_t));

    RegTensor<uint8_t> zeroReg;
    Duplicate(zeroReg, 0, fullMaskB8);

    uint32_t currCount = count;
    uint32_t currCountU8 = count;
    for (uint16_t i = 0; i < repeatTime; i++) {
        MaskReg maskRegB8 = UpdateMask<uint8_t>(currCountU8);
        Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(key, srcU8, GetVecLen());
        RegTensor<uint8_t> perm;
        Reg::LoadAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(perm, localPerm, GetVecLen());
        Interleave(reinterpret_cast<RegTensor<uint8_t>&>(indexU16Bucket0),
                   reinterpret_cast<RegTensor<uint8_t>&>(indexU16Bucket1), perm, zeroReg);
        RegTensor<uint8_t> bucketOffsetLow;
        RegTensor<uint8_t> bucketOffsetHigh;
        DeInterleave(bucketOffsetLow, bucketOffsetHigh, reinterpret_cast<RegTensor<uint8_t>&>(bucketOffset0),
                     reinterpret_cast<RegTensor<uint8_t>&>(bucketOffset1));

        RegTensor<uint16_t> distributionHist0;
        RegTensor<uint16_t> distributionHist1;
        RegTensor<uint16_t> cumulativeHist0;
        RegTensor<uint16_t> cumulativeHist1;
        Duplicate(distributionHist0, 0, fullMaskB16);
        Duplicate(distributionHist1, 0, fullMaskB16);
        Duplicate(cumulativeHist0, 0, fullMaskB16);
        Duplicate(cumulativeHist1, 0, fullMaskB16);

        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(distributionHist0, key,
                                                                                          maskRegB8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::FREQUENCY>(distributionHist1, key,
                                                                                          maskRegB8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(cumulativeHist0, key,
                                                                                           maskRegB8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(cumulativeHist1, key,
                                                                                           maskRegB8);

        RegTensor<uint16_t> localOffset0;
        RegTensor<uint16_t> localOffset1;
        Sub(localOffset0, cumulativeHist0, distributionHist0, fullMaskB16);
        Sub(localOffset1, cumulativeHist1, distributionHist1, fullMaskB16);

        RegTensor<uint8_t> localOffsetLowbits;
        RegTensor<uint8_t> localOffsetHighbits;
        DeInterleave(localOffsetLowbits, localOffsetHighbits, reinterpret_cast<RegTensor<uint8_t>&>(localOffset0),
                     reinterpret_cast<RegTensor<uint8_t>&>(localOffset1));

        // block_offset[key]
        RegTensor<uint8_t> bucketOffsetKeyLowbits;
        RegTensor<uint8_t> bucketOffsetKeyHighbits;
        Gather(bucketOffsetKeyLowbits, bucketOffsetLow, key);
        Gather(bucketOffsetKeyHighbits, bucketOffsetHigh, key);

        RegTensor<uint8_t> bucketOffsetKey0;
        RegTensor<uint8_t> bucketOffsetKey1;
        Interleave(bucketOffsetKey0, bucketOffsetKey1, bucketOffsetKeyLowbits, bucketOffsetKeyHighbits);

        // localOffset[key]
        // For a present key, its first lane is within this 256-byte vector.
        RegTensor<uint8_t> localOffsetWriteKeyLowbits;
        Gather(localOffsetWriteKeyLowbits, localOffsetLowbits, key);

        RegTensor<uint8_t> localOffsetWriteKey0;
        RegTensor<uint8_t> localOffsetWriteKey1;
        Interleave(localOffsetWriteKey0, localOffsetWriteKey1, localOffsetWriteKeyLowbits, zeroReg);

        // block_rank = block_offset[key] + local_index - localOffset[key]
        RegTensor<uint16_t> bucketRank0;
        RegTensor<uint16_t> bucketRank1;
        Add(bucketRank0, reinterpret_cast<RegTensor<uint16_t>&>(bucketOffsetKey0),
            reinterpret_cast<RegTensor<uint16_t>&>(bucketLocalIndex0), fullMaskB16);
        Add(bucketRank1, reinterpret_cast<RegTensor<uint16_t>&>(bucketOffsetKey1),
            reinterpret_cast<RegTensor<uint16_t>&>(bucketLocalIndex1), fullMaskB16);

        Sub(bucketRank0, bucketRank0, reinterpret_cast<RegTensor<uint16_t>&>(localOffsetWriteKey0), fullMaskB16);
        Sub(bucketRank1, bucketRank1, reinterpret_cast<RegTensor<uint16_t>&>(localOffsetWriteKey1), fullMaskB16);

        RegTensor<uint32_t> bucketRankU32P0;
        RegTensor<uint32_t> bucketRankU32P1;
        RegTensor<uint32_t> bucketRankU32P2;
        RegTensor<uint32_t> bucketRankU32P3;
        Interleave(reinterpret_cast<RegTensor<uint16_t>&>(bucketRankU32P0),
                   reinterpret_cast<RegTensor<uint16_t>&>(bucketRankU32P1), bucketRank0,
                   reinterpret_cast<RegTensor<uint16_t>&>(zeroReg));
        Interleave(reinterpret_cast<RegTensor<uint16_t>&>(bucketRankU32P2),
                   reinterpret_cast<RegTensor<uint16_t>&>(bucketRankU32P3), bucketRank1,
                   reinterpret_cast<RegTensor<uint16_t>&>(zeroReg));

        RegTensor<uint32_t> indexU32P0;
        RegTensor<uint32_t> indexU32P1;
        RegTensor<uint32_t> indexU32P2;
        RegTensor<uint32_t> indexU32P3;
        Interleave(reinterpret_cast<RegTensor<uint16_t>&>(indexU32P0),
                   reinterpret_cast<RegTensor<uint16_t>&>(indexU32P1), indexU16Bucket0,
                   reinterpret_cast<RegTensor<uint16_t>&>(zeroReg));
        Interleave(reinterpret_cast<RegTensor<uint16_t>&>(indexU32P2),
                   reinterpret_cast<RegTensor<uint16_t>&>(indexU32P3), indexU16Bucket1,
                   reinterpret_cast<RegTensor<uint16_t>&>(zeroReg));

        // Write the payload directly at its final rank, without materializing chunk-wide source indices.
        MaskReg u32Mask0;
        MaskReg u32Mask1;
        MaskReg u32Mask2;
        MaskReg u32Mask3;
        u32Mask0 = UpdateMask<uint32_t>(currCount);
        u32Mask1 = UpdateMask<uint32_t>(currCount);
        u32Mask2 = UpdateMask<uint32_t>(currCount);
        u32Mask3 = UpdateMask<uint32_t>(currCount);
        auto vectorRecords = records + i * GetVecLen();
        RegTensor<uint32_t> payload0;
        RegTensor<uint32_t> payload1;
        RegTensor<uint32_t> payload2;
        RegTensor<uint32_t> payload3;
        Reg::Gather(payload0, vectorRecords, indexU32P0, u32Mask0);
        Reg::Gather(payload1, vectorRecords, indexU32P1, u32Mask1);
        Reg::Gather(payload2, vectorRecords, indexU32P2, u32Mask2);
        Reg::Gather(payload3, vectorRecords, indexU32P3, u32Mask3);
        Reg::Scatter(output, payload0, bucketRankU32P0, u32Mask0);
        Reg::Scatter(output, payload1, bucketRankU32P1, u32Mask1);
        Reg::Scatter(output, payload2, bucketRankU32P2, u32Mask2);
        Reg::Scatter(output, payload3, bucketRankU32P3, u32Mask3);

        // accumulate block offset
        Add(bucketOffset0, bucketOffset0, distributionHist0, fullMaskB16);
        Add(bucketOffset1, bucketOffset1, distributionHist1, fullMaskB16);
    }
}
} // namespace ScatterElements::ScatterBucket::ByteRadix
#endif // SCATTER_ELEMENTS_V2_BUCKET_RADIX_H_
