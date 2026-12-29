/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_vf.h
 * \brief
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

namespace Reg = AscendC::Reg;

namespace WeightQuantBatchMatmulV2::Arch35 {

template <typename TIN>
struct RegTensorActualT {
    using T = TIN;
};
template <>
struct RegTensorActualT<AscendC::int4b_t> {
    using T = int4x2_t;
};

static constexpr Reg::CastTrait castTraitNorm = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

// CAST_RINT表示采用四舍六入五成双的舍入模式
static constexpr Reg::CastTrait castTraitF162Bf16 = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                     Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename XType>
struct ParamsW8NK {
    uint32_t groupNum;
    uint32_t groupSize;
    uint32_t groupTail;
    uint32_t vlNum;
    uint32_t tailVlNum;
    uint32_t nBub;
    uint32_t kBubXTypeAlign;
    uint32_t kBubWTypeAlign;
    uint32_t vfElemB16;
    uint32_t dataBlockStride;
    uint32_t repeatStride;
    uint32_t scaleNStride;
    int32_t weightOutFixStride;
    int32_t weightOutGroupFixStride;
    int32_t weightOutTailFixStride;

    __local_mem__ XType* offsetBaseAddr;
    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ XType* offsetTailAddr;
    __local_mem__ XType* scaleTailAddr;
    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ int8_t* weightInTailAddr;
    __local_mem__ XType* weightOutBaseAddr;
    __local_mem__ XType* weightOutTailAddr;
};

template <typename XType>
struct ParamsKN {
    uint32_t kBub;
    uint32_t nBub;
    uint32_t nBubXTypeAlign;
    uint32_t nBubWTypeAlign;
    uint32_t nBubTail;
    uint32_t groupSize;
    uint32_t groupNum;
    uint32_t groupTail;
    uint32_t nLoop;
    uint32_t vfElemB16;
    uint32_t wNStride;
    uint32_t wKStride;
    uint32_t wGroupStride;
    int32_t weightOutStride;
    uint32_t dataBlockStride;
    uint32_t repeatStride;

    __local_mem__ XType* offsetBaseAddr;
    __local_mem__ XType* offsetTailAddr;

    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ XType* scaleTailAddr;

    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ int8_t* weightInGroupTailAddr;

    __local_mem__ XType* weightOutBaseAddr;
};

template <typename XType, typename WType>
struct ParamsGroupSizeGt128 {
    int32_t innerExtend;
    int32_t bubNLen;
    int32_t weightOutAddrOffset;
    uint32_t groupNumBub;
    uint32_t dataBlockStride;
    uint32_t repeatStride0;
    uint32_t repeatStride1;
    uint32_t tailKLen;
    uint32_t groupSize;
    uint32_t groupSizeInByte;
    uint32_t numVLInKLen;
    uint32_t numVLInGroup;
    uint32_t numVLInRemainGroup;
    uint32_t oriGroupSize;
    uint32_t resGrpMod128;
    uint32_t resRemainGrpMod128;
    uint32_t tailGroupInBubKLen;
    uint32_t tailVLInGroup;
    uint32_t tailVLInTailGroup;
    uint32_t vlB4SizeInByte;
    uint32_t tailVLInKLen;
    uint64_t mainGroupNum;
    uint64_t mainGroupSize;
    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ XType* offsetBaseAddr;
    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ XType* weightOutBaseAddr0;
    __local_mem__ XType* oriWeightOutBaseAddr0;
    __local_mem__ XType* weightOutBaseAddr1;
    __local_mem__ XType* oriWeightOutBaseAddr1;
};

template <typename XType, typename WType>
struct ParamsGroupSize128 {
    int32_t innerExtend;
    int32_t bubNLenUnrollTwo;
    int32_t weightOutAddrOffset;
    uint32_t groupNumBub;
    uint32_t dataBlockStride;
    uint32_t repeatStride;
    uint32_t tailKLen;
    uint32_t groupSize;
    uint32_t groupSizeInByte;
    uint32_t oriGroupSize;
    uint64_t mainGroupNum;
    uint64_t mainGroupSize;
    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ XType* offsetBaseAddr;
    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ XType* weightOutBaseAddr0;
    __local_mem__ XType* weightOutBaseAddr1;
};

template <typename XType, typename WType>
struct ParamsGroupSize64 {
    uint16_t outerExtend;
    uint16_t innerExtend;
    uint32_t dataBlockStride;
    uint32_t repeatStride;
    uint32_t outerStride;
    int32_t outerStrideScale;
    int32_t outerStrideWeight;
    uint32_t maskWeight;

    __local_mem__ XType* offsetBaseAddr00;
    __local_mem__ XType* offsetBaseAddr01;

    __local_mem__ XType* scaleBaseAddr00;
    __local_mem__ XType* scaleBaseAddr01;

    __local_mem__ int8_t* weightInBaseAddr0;

    __local_mem__ XType* weightOutBaseAddr0;
};

template <typename XType, typename WType>
struct ParamsGroupSize128And256 {
    uint32_t weightOutAddrOffset;
    uint32_t maskWeight;
    uint32_t maskWeight1;

    int32_t bubNLen;
    uint16_t groupNum;
    uint32_t outerStrideScale;
    uint32_t outerStrideWeight;
    uint32_t innerStrideWeight;

    uint32_t dataBlockStride;
    uint32_t repeatStride;

    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ int8_t* weightInBaseAddr1;
    __local_mem__ XType* weightOutBaseAddr;
    __local_mem__ XType* weightOutBaseAddr1;
    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ XType* offsetBaseAddr;
};

template <typename XType, typename WType>
struct ParamsGroupSize32 {
    uint32_t maskWeight;
    uint32_t maskWeight1;
    uint16_t outerExtend;
    uint32_t outerStrideScale;
    uint32_t outerStrideWeight;
    uint16_t innerExtend;
    uint32_t dataBlockStride;
    uint32_t repeatStride;
    int32_t outDimOffset;
    __local_mem__ XType* offsetBaseAddr0;
    __local_mem__ XType* scaleBaseAddr0;
    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ XType* weightOutBaseAddr0;
    __local_mem__ XType* weightOutBaseAddr1;
};

template <typename XType>
struct ParamsGroupSize32OddNK {
    uint32_t bubNLen;
    uint32_t dataBlockStride;
    uint32_t repeatStride;
    uint32_t maskWeightOdd;
    uint32_t maskWeightEven;
    uint32_t scaleNStride;
    uint32_t weightNStride;
    uint32_t scaleGroupPairStride;
    uint32_t weightGroupPairStride;
    uint32_t weightVLStride;
    uint32_t oddGroupVLNum;
    uint32_t evenGroupVLNum;
    uint32_t groupPairNum;
    uint32_t offsetNWeightOutOdd;
    uint32_t offsetNWeightOutBorder;
    uint32_t offsetNWeightOutEven;
    uint32_t offsetKWeightOut;

    __local_mem__ int8_t* weightInOddAddr;
    __local_mem__ int8_t* weightInTailAddr;
    __local_mem__ int8_t* weightInEvenAddr;
    __local_mem__ int8_t* weightInBorderAddr;

    __local_mem__ XType* offsetOddAddr;
    __local_mem__ XType* scaleOddAddr;
    __local_mem__ XType* offsetEvenAddr;
    __local_mem__ XType* scaleEvenAddr;
    __local_mem__ XType* weightOutOddAddr;
    __local_mem__ XType* weightOutEvenAddr;
    __local_mem__ XType* weightOutBorderAddr;
};

template <typename XType, typename WType, bool hasAntiquantOffset>
__aicore__ inline void AntiquantW8PerGroupNK(ParamsW8NK<XType>& param)
{
    Reg::RegTensor<XType> offset;
    Reg::RegTensor<XType> scale;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightIn;
    Reg::RegTensor<XType> weightOut;
    uint32_t maskWeightValue;
    Reg::MaskReg maskWeight;

    for (uint16_t gIdx = 0; gIdx < static_cast<uint16_t>(param.groupNum); ++gIdx) {
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(param.nBub); ++nIdx) {
            Reg::AddrReg addRegScale = Reg::CreateAddrReg<XType>(gIdx, 1, nIdx, param.scaleNStride);
            if constexpr (hasAntiquantOffset) {
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(offset, param.offsetBaseAddr, addRegScale);
            }
            Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(scale, param.scaleBaseAddr, addRegScale);

            maskWeightValue = param.groupSize;
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(param.vlNum); ++kIdx) {
                maskWeight = Reg::UpdateMask<XType>(maskWeightValue);
                Reg::AddrReg addRegWeight = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                    gIdx, param.groupSize, nIdx, param.kBubWTypeAlign, kIdx, param.vfElemB16);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK_B8>(
                    weightIn, (__local_mem__ typename RegTensorActualT<WType>::T*)(param.weightInBaseAddr),
                    addRegWeight);

                if constexpr (AscendC::IsSameType<XType, half>::value) {
                    Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTraitNorm>(weightOut, weightIn,
                                                                                         maskWeight);
                } else {
                    Reg::RegTensor<half> weightF16;
                    Reg::Cast<half, typename RegTensorActualT<WType>::T, castTraitNorm>(weightF16, weightIn,
                                                                                        maskWeight);
                    Reg::Cast<XType, half, castTraitF162Bf16>(weightOut, weightF16, maskWeight);
                }

                if constexpr (hasAntiquantOffset) {
                    Reg::Add(weightOut, weightOut, offset, maskWeight);
                }
                Reg::Mul(weightOut, weightOut, scale, maskWeight);
                Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                    param.weightOutBaseAddr, weightOut, param.dataBlockStride, param.repeatStride, maskWeight);
            }
            param.weightOutBaseAddr += param.weightOutFixStride;
        }
        param.weightOutBaseAddr += param.weightOutGroupFixStride;
    }

    // 处理groupTail部分
    for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(param.nBub); ++nIdx) {
        Reg::AddrReg addRegScaleTail = Reg::CreateAddrReg<XType>(nIdx, param.scaleNStride);
        if constexpr (hasAntiquantOffset) {
            Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(offset, param.offsetTailAddr, addRegScaleTail);
        }
        Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(scale, param.scaleTailAddr, addRegScaleTail);

        maskWeightValue = param.groupTail;
        for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(param.tailVlNum); ++kIdx) {
            maskWeight = Reg::UpdateMask<XType>(maskWeightValue);
            Reg::AddrReg addRegWeightTail = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                nIdx, param.kBubWTypeAlign, kIdx, param.vfElemB16);
            Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK_B8>(
                weightIn, (__local_mem__ typename RegTensorActualT<WType>::T*)(param.weightInTailAddr),
                addRegWeightTail);

            if constexpr (AscendC::IsSameType<XType, half>::value) {
                Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTraitNorm>(weightOut, weightIn, maskWeight);
            } else {
                Reg::RegTensor<half> weightF16;
                Reg::Cast<half, typename RegTensorActualT<WType>::T, castTraitNorm>(weightF16, weightIn, maskWeight);
                Reg::Cast<XType, half, castTraitF162Bf16>(weightOut, weightF16, maskWeight);
            }

            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightOut, weightOut, offset, maskWeight);
            }
            Reg::Mul(weightOut, weightOut, scale, maskWeight);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                param.weightOutTailAddr, weightOut, param.dataBlockStride, param.repeatStride, maskWeight);
        }
        param.weightOutTailAddr += param.weightOutTailFixStride;
    }
}

template <typename WType>
__aicore__ inline void LoadGroupWeight(Reg::RegTensor<typename RegTensorActualT<WType>::T>& weightIn,
                                       __local_mem__ int8_t* weightInAddr, Reg::AddrReg& addRegWeight)
{
    if constexpr (AscendC::IsSameType<WType, int8_t>::value) {
        Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK_B8>(
            weightIn, (__local_mem__ typename RegTensorActualT<WType>::T*)(weightInAddr), addRegWeight);
    } else {
        Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
            weightIn, (__local_mem__ typename RegTensorActualT<WType>::T*)(weightInAddr), addRegWeight);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset>
__aicore__ inline void DequantGroupWeight(Reg::RegTensor<XType>& weightOut,
                                          Reg::RegTensor<typename RegTensorActualT<WType>::T>& weightIn,
                                          Reg::RegTensor<XType>& offset, Reg::RegTensor<XType>& scale,
                                          Reg::MaskReg& maskWeight)
{
    using Packed = typename RegTensorActualT<WType>::T;
    if constexpr (AscendC::IsSameType<WType, int8_t>::value) {
        if constexpr (AscendC::IsSameType<XType, half>::value) {
            Reg::Cast<XType, Packed, castTraitNorm>(weightOut, weightIn, maskWeight);
        } else {
            Reg::RegTensor<half> weightF16;
            Reg::Cast<half, Packed, castTraitNorm>(weightF16, weightIn, maskWeight);
            Reg::Cast<XType, half, castTraitF162Bf16>(weightOut, weightF16, maskWeight);
        }
    } else {
        Reg::Cast<XType, Packed, castTraitNorm>(weightOut, weightIn, maskWeight);
    }
    if constexpr (hasAntiquantOffset) {
        Reg::Add(weightOut, weightOut, offset, maskWeight);
    }
    Reg::Mul(weightOut, weightOut, scale, maskWeight);
}

template <typename XType, typename WType>
struct GroupDequantRegisters {
    Reg::RegTensor<XType> offset;
    Reg::RegTensor<XType> scale;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightIn;
    Reg::RegTensor<XType> weightOut;
    Reg::MaskReg maskWeight;
};

template <typename XType, typename WType, bool hasAntiquantOffset, bool tail>
__aicore__ inline void DequantKnGroup(ParamsKN<XType>& param, uint16_t nIdx, uint16_t groupIdx,
                                      GroupDequantRegisters<XType, WType>& regs)
{
    using Packed = typename RegTensorActualT<WType>::T;
    Reg::AddrReg addRegScale;
    if constexpr (tail) {
        addRegScale = Reg::CreateAddrReg<XType>(nIdx, param.vfElemB16);
    } else {
        addRegScale = Reg::CreateAddrReg<XType>(nIdx, param.vfElemB16, groupIdx, param.nBubXTypeAlign);
    }
    if constexpr (hasAntiquantOffset) {
        Reg::DataCopy<XType, Reg::LoadDist::DIST_NORM>(regs.offset, tail ? param.offsetTailAddr : param.offsetBaseAddr,
                                                       addRegScale);
    }
    Reg::DataCopy<XType, Reg::LoadDist::DIST_NORM>(regs.scale, tail ? param.scaleTailAddr : param.scaleBaseAddr,
                                                   addRegScale);
    const uint16_t groupKSize = static_cast<uint16_t>(tail ? param.groupTail : param.groupSize);
    for (uint16_t kIdx = 0; kIdx < groupKSize; ++kIdx) {
        if constexpr (tail) {
            Reg::AddrReg addRegWeight = Reg::CreateAddrReg<Packed>(nIdx, param.wNStride, kIdx, param.wKStride);
            LoadGroupWeight<WType>(regs.weightIn, param.weightInGroupTailAddr, addRegWeight);
        } else {
            Reg::AddrReg addRegWeight = Reg::CreateAddrReg<Packed>(nIdx, param.wNStride, groupIdx, param.wGroupStride,
                                                                   kIdx, param.wKStride);
            LoadGroupWeight<WType>(regs.weightIn, param.weightInBaseAddr, addRegWeight);
        }
        DequantGroupWeight<XType, WType, hasAntiquantOffset>(regs.weightOut, regs.weightIn, regs.offset, regs.scale,
                                                             regs.maskWeight);
        Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            param.weightOutBaseAddr, regs.weightOut, param.dataBlockStride, param.repeatStride, regs.maskWeight);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset>
__aicore__ inline void AntiquantPerGroupKN(ParamsKN<XType>& param)
{
    GroupDequantRegisters<XType, WType> regs;
    regs.maskWeight = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    uint32_t maskWeightValue = param.nBubXTypeAlign;
    for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(param.nLoop); ++nIdx) {
        regs.maskWeight = Reg::UpdateMask<XType>(maskWeightValue);
        for (uint16_t groupIdx = 0; groupIdx < static_cast<uint16_t>(param.groupNum); ++groupIdx) {
            DequantKnGroup<XType, WType, hasAntiquantOffset, false>(param, nIdx, groupIdx, regs);
        }
        DequantKnGroup<XType, WType, hasAntiquantOffset, true>(param, nIdx, 0, regs);
        param.weightOutBaseAddr += param.weightOutStride;
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset, bool useVag>
__aicore__ inline void AntiquantW4Pergroup32NK(ParamsGroupSize32<XType, WType>& p)
{
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    Reg::RegTensor<XType> offset0;
    Reg::RegTensor<XType> offset1;
    Reg::RegTensor<XType> scale0;
    Reg::RegTensor<XType> scale1;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightB4Vl0;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightB4Vl1;
    Reg::RegTensor<XType> weightB16Vl0;
    Reg::RegTensor<XType> weightB16Vl1;

    Reg::MaskReg maskRegB4 = Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
    Reg::MaskReg maskRegB16 = Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    Reg::MaskReg maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
    Reg::MaskReg maskWeight1 = Reg::UpdateMask<XType>(p.maskWeight1);

    // (n, k) -> (k1, n1, n0, k0)
    for (uint16_t innerIdx = 0; innerIdx < (uint16_t)p.innerExtend; ++innerIdx) {
        // 按照一列一列处理
        for (uint16_t outerIdx = 0; outerIdx < (uint16_t)p.outerExtend; ++outerIdx) {
            if constexpr (useVag) {
                Reg::AddrReg addrRegScale = Reg::CreateAddrReg<XType>(innerIdx, 8, outerIdx, p.outerStrideScale);
                Reg::AddrReg addrRegWeight = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                    innerIdx, 128, outerIdx, p.outerStrideWeight);

                // 载入scale和offset
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_E2B_B16>(offset0, p.offsetBaseAddr0, addrRegScale);
                    Reg::Interleave(offset0, offset1, offset0, offset0);
                }
                // DIST_E2B_B16 表示搬运模式为
                // SRC ： 0 1 2 3 4 5 6 7
                // DST ： 00000000000000001111111111111111222222222222222233333333333333333.............7777777777777777

                Reg::DataCopy<XType, Reg::LoadDist::DIST_E2B_B16>(scale0, p.scaleBaseAddr0, addrRegScale);
                // Interleave后变为
                // scale0:
                // 00000000000000000000000000000000111111111111111111111111111111111.............333333333333333333333333333333333
                // scale1:
                // 44444444444444444444444444444444555555555555555555555555555555555.............777777777777777777777777777777777
                Reg::Interleave(scale0, scale1, scale0, scale0);

                // DIST_UNPACK4_B8 表示搬运模式如下，Vn中一个数字4bit(0.5Byte)：
                // Vn 0 1 2 3 4 5 6 7 8 9 a b c d e f
                // Vd 0 1 x x x x x x 2 3 x x x x x x

                // 对于256个数来说， 分两次处理， 每次处理128个数，即64B，应为地址按照int8存的，所以每次偏移64个int8的数
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4Vl0, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr),
                    addrRegWeight);

                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4Vl1, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr + 64),
                    addrRegWeight);
            } else {
                // 载入scale和offset
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_E2B_B16>(
                        offset0, p.offsetBaseAddr0 + innerIdx * 8 + outerIdx * p.outerStrideScale);
                    Reg::Interleave(offset0, offset1, offset0, offset0);
                }
                // DIST_E2B_B16 表示搬运模式为
                // SRC ： 0 1 2 3 4 5 6 7
                // DST ： 00000000000000001111111111111111222222222222222233333333333333333.............7777777777777777

                Reg::DataCopy<XType, Reg::LoadDist::DIST_E2B_B16>(
                    scale0, p.scaleBaseAddr0 + innerIdx * 8 + outerIdx * p.outerStrideScale);
                // Interleave后变为
                // scale0:
                // 00000000000000000000000000000000111111111111111111111111111111111.............333333333333333333333333333333333
                // scale1:
                // 44444444444444444444444444444444555555555555555555555555555555555.............777777777777777777777777777777777
                Reg::Interleave(scale0, scale1, scale0, scale0);

                // DIST_UNPACK4_B8 表示搬运模式如下，Vn中一个数字4bit(0.5Byte)：
                // Vn 0 1 2 3 4 5 6 7 8 9 a b c d e f
                // Vd 0 1 x x x x x x 2 3 x x x x x x

                // 对于256个数来说， 分两次处理， 每次处理128个数，即64B，应为地址按照int8存的，所以每次偏移64个int8的数
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4Vl0,
                    (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr + innerIdx * 128 +
                                                                         outerIdx * p.outerStrideWeight));

                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4Vl1,
                    (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr + 64 + innerIdx * 128 +
                                                                         outerIdx * p.outerStrideWeight));
            }

            // Vn 1 2 0 0 0 0 0 0 3 4 0 0 0 0 0 0
            // Vd 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4
            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16Vl0, weightB4Vl0, maskRegB4);
            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16Vl1, weightB4Vl1, maskRegB4);

            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightB16Vl0, weightB16Vl0, offset0, maskRegB16);
                Reg::Add(weightB16Vl1, weightB16Vl1, offset1, maskRegB16);
            }
            Reg::Mul(weightB16Vl0, weightB16Vl0, scale0, maskRegB16);
            Reg::Mul(weightB16Vl1, weightB16Vl1, scale1, maskRegB16);

            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr0, weightB16Vl0, p.dataBlockStride, p.repeatStride, maskWeight);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr1, weightB16Vl1, p.dataBlockStride, p.repeatStride, maskWeight1);
        }
        p.weightOutBaseAddr0 += p.outDimOffset;
        p.weightOutBaseAddr1 += p.outDimOffset;
        maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
        maskWeight1 = Reg::UpdateMask<XType>(p.maskWeight1);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset, bool useVag>
__aicore__ inline void AntiquantW4Pergroup64NK(ParamsGroupSize64<XType, WType>& p)
{
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    Reg::RegTensor<XType> oriOffset00;
    Reg::RegTensor<XType> oriOffset01;
    Reg::RegTensor<XType> offset0;
    Reg::RegTensor<XType> oriScale00;
    Reg::RegTensor<XType> oriScale01;
    Reg::RegTensor<XType> scale0;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weight0B4;
    Reg::RegTensor<XType> weight0B16;
    Reg::MaskReg maskRegB4 = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
    Reg::MaskReg maskRegSelect = Reg::CreateMask<XType, Reg::MaskPattern::H>();

    for (uint16_t innerIdx = 0; innerIdx < (uint16_t)p.innerExtend; ++innerIdx) {
        for (uint16_t outerIdx = 0; outerIdx < (uint16_t)p.outerExtend; ++outerIdx) {
            if constexpr (useVag) {
                // 手写areg，避免部分场景编译器无法优化
                // 每次循环读取2个元素，通过vsel拼接成一个VECTOR_REG_WIDTH
                Reg::AddrReg aregScale = Reg::CreateAddrReg<XType>(innerIdx, 2, outerIdx, p.outerStrideScale);
                // DIST_UNPACK4_B8每次读取1/4 VECTOR_REG_WIDTH，也就是64B
                Reg::AddrReg aregWeight = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                    innerIdx, 64, outerIdx, p.outerStrideWeight);
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(oriOffset00, p.offsetBaseAddr00, aregScale);
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(oriOffset01, p.offsetBaseAddr01, aregScale);
                    Reg::Select(offset0, oriOffset00, oriOffset01, maskRegSelect);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(oriScale00, p.scaleBaseAddr00, aregScale);
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(oriScale01, p.scaleBaseAddr01, aregScale);
                Reg::Select(scale0, oriScale00, oriScale01, maskRegSelect);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weight0B4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr0), aregWeight);
            } else {
                // 不手写areg，避免出现areg限制导致的编译失败
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                        oriOffset00, p.offsetBaseAddr00 + innerIdx * 2 + outerIdx * p.outerStrideScale);
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                        oriOffset01, p.offsetBaseAddr01 + innerIdx * 2 + outerIdx * p.outerStrideScale);
                    Reg::Select(offset0, oriOffset00, oriOffset01, maskRegSelect);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                    oriScale00, p.scaleBaseAddr00 + innerIdx * 2 + outerIdx * p.outerStrideScale);
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                    oriScale01, p.scaleBaseAddr01 + innerIdx * 2 + outerIdx * p.outerStrideScale);
                Reg::Select(scale0, oriScale00, oriScale01, maskRegSelect);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weight0B4,
                    (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr0 + innerIdx * 64 +
                                                                         outerIdx * p.outerStrideWeight));
            }

            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weight0B16, weight0B4, maskRegB4);
            if constexpr (hasAntiquantOffset) {
                Reg::Add(weight0B16, weight0B16, offset0, maskWeight);
            }
            Reg::Mul(weight0B16, weight0B16, scale0, maskWeight);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr0, weight0B16, p.dataBlockStride, p.repeatStride, maskWeight);
        }
        p.weightOutBaseAddr0 += p.outerStride;
        maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset, bool useVag>
__aicore__ inline void AntiquantW4Pergroup128NK(ParamsGroupSize128And256<XType, WType>& p)
{
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    Reg::RegTensor<XType> offset;
    Reg::RegTensor<XType> scale;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightB4;
    Reg::RegTensor<XType> weightB16;
    Reg::MaskReg maskAll = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskWeight = Reg::UpdateMask<XType>(p.maskWeight);

    for (uint16_t groupIdx = 0; groupIdx < static_cast<uint16_t>(p.groupNum); ++groupIdx) {
        for (uint16_t nBubIdx = 0; nBubIdx < static_cast<uint16_t>(p.bubNLen); ++nBubIdx) {
            if constexpr (useVag) {
                Reg::AddrReg aregScale = Reg::CreateAddrReg<XType>(groupIdx, 1, nBubIdx, p.outerStrideScale);
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(offset, p.offsetBaseAddr, aregScale);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(scale, p.scaleBaseAddr, aregScale);

                Reg::AddrReg aregWeight = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                    groupIdx, p.innerStrideWeight, nBubIdx, p.outerStrideWeight);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr), aregWeight);
            } else {
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                        offset, p.offsetBaseAddr + groupIdx + nBubIdx * p.outerStrideScale);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                    scale, p.scaleBaseAddr + groupIdx + nBubIdx * p.outerStrideScale);

                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr +
                                                                                   groupIdx * p.innerStrideWeight +
                                                                                   nBubIdx * p.outerStrideWeight));
            }

            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16, weightB4, maskAll);
            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightB16, weightB16, offset, maskAll);
            }
            Reg::Mul(weightB16, weightB16, scale, maskAll);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr, weightB16, p.dataBlockStride, p.repeatStride, maskWeight);
        }
        p.weightOutBaseAddr += p.weightOutAddrOffset;
        maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset, bool useVag>
__aicore__ inline void AntiquantW4Pergroup256NK(ParamsGroupSize128And256<XType, WType>& p)
{
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    Reg::RegTensor<XType> offset;
    Reg::RegTensor<XType> scale;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightB4;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weight1B4;
    Reg::RegTensor<XType> weightB16;
    Reg::RegTensor<XType> weight1B16;
    Reg::MaskReg maskAll = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
    Reg::MaskReg maskWeight1 = Reg::UpdateMask<XType>(p.maskWeight1);

    for (uint16_t groupIdx = 0; groupIdx < static_cast<uint16_t>(p.groupNum); ++groupIdx) {
        for (uint16_t nBubIdx = 0; nBubIdx < static_cast<uint16_t>(p.bubNLen); ++nBubIdx) {
            if constexpr (useVag) {
                Reg::AddrReg aregScale = Reg::CreateAddrReg<XType>(groupIdx, 1, nBubIdx, p.outerStrideScale);
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(offset, p.offsetBaseAddr, aregScale);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(scale, p.scaleBaseAddr, aregScale);

                Reg::AddrReg aregWeight = Reg::CreateAddrReg<typename RegTensorActualT<WType>::T>(
                    groupIdx, p.innerStrideWeight, nBubIdx, p.outerStrideWeight);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr), aregWeight);
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weight1B4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr1), aregWeight);
            } else {
                if constexpr (hasAntiquantOffset) {
                    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                        offset, p.offsetBaseAddr + groupIdx + nBubIdx * p.outerStrideScale);
                }
                Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                    scale, p.scaleBaseAddr + groupIdx + nBubIdx * p.outerStrideScale);

                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr +
                                                                                   groupIdx * p.innerStrideWeight +
                                                                                   nBubIdx * p.outerStrideWeight));
                Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weight1B4, (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr1 +
                                                                                    groupIdx * p.innerStrideWeight +
                                                                                    nBubIdx * p.outerStrideWeight));
            }

            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16, weightB4, maskAll);
            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weight1B16, weight1B4, maskAll);
            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightB16, weightB16, offset, maskAll);
                Reg::Add(weight1B16, weight1B16, offset, maskAll);
            }
            Reg::Mul(weightB16, weightB16, scale, maskAll);
            Reg::Mul(weight1B16, weight1B16, scale, maskAll);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr, weightB16, p.dataBlockStride, p.repeatStride, maskWeight);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr1, weight1B16, p.dataBlockStride, p.repeatStride, maskWeight1);
        }
        p.weightOutBaseAddr += p.weightOutAddrOffset;
        p.weightOutBaseAddr1 += p.weightOutAddrOffset;
        maskWeight = Reg::UpdateMask<XType>(p.maskWeight);
        maskWeight1 = Reg::UpdateMask<XType>(p.maskWeight1);
    }
}

// 主组沿用循环索引的 uint16_t，尾组沿用 mainGroupNum 的 uint64_t。
template <typename XType, typename WType, bool hasAntiquantOffset, bool tailInGroup, bool lastGroup,
          typename GroupIndex>
__aicore__ inline void DequantGt128Group(ParamsGroupSizeGt128<XType, WType>& p, uint16_t nBubIdx, GroupIndex groupIdx,
                                         GroupDequantRegisters<XType, WType>& regs, Reg::MaskReg& maskTail)
{
    using Packed = typename RegTensorActualT<WType>::T;
    if constexpr (hasAntiquantOffset) {
        Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(regs.offset,
                                                          p.offsetBaseAddr + nBubIdx * p.groupNumBub + groupIdx);
    }
    Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(regs.scale, p.scaleBaseAddr + nBubIdx * p.groupNumBub + groupIdx);

    auto& weightOutAddr = lastGroup ? p.weightOutBaseAddr1 : p.weightOutBaseAddr0;
    const uint32_t numVLInGroup = lastGroup ? p.numVLInRemainGroup : p.numVLInGroup;
    for (uint16_t vlIdx = 0; vlIdx < static_cast<uint16_t>(numVLInGroup); ++vlIdx) {
        Reg::DataCopy<Packed, Reg::LoadDist::DIST_UNPACK4_B8>(
            regs.weightIn, (__local_mem__ Packed*)(p.weightInBaseAddr + nBubIdx * p.innerExtend +
                                                   groupIdx * p.groupSizeInByte + vlIdx * p.vlB4SizeInByte));
        DequantGroupWeight<XType, WType, hasAntiquantOffset>(regs.weightOut, regs.weightIn, regs.offset, regs.scale,
                                                             regs.maskWeight);
        Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            weightOutAddr, regs.weightOut, p.dataBlockStride, p.repeatStride0, regs.maskWeight);
    }
    if constexpr (tailInGroup) {
        Reg::DataCopy<Packed, Reg::LoadDist::DIST_UNPACK4_B8>(
            regs.weightIn, (__local_mem__ Packed*)(p.weightInBaseAddr + nBubIdx * p.innerExtend +
                                                   groupIdx * p.groupSizeInByte + numVLInGroup * p.vlB4SizeInByte));
        DequantGroupWeight<XType, WType, hasAntiquantOffset>(regs.weightOut, regs.weightIn, regs.offset, regs.scale,
                                                             maskTail);
        Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            weightOutAddr, regs.weightOut, p.dataBlockStride, lastGroup ? 0 : p.repeatStride1, maskTail);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset, bool tailInMainGroup, bool tailInTailGroup>
__aicore__ inline void AntiquantW4PergroupGt128NKCase1(ParamsGroupSizeGt128<XType, WType>& p)
{
    GroupDequantRegisters<XType, WType> regs;
    regs.maskWeight = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskGrpMod128 = Reg::UpdateMask<XType>(p.resGrpMod128);
    Reg::MaskReg maskRemainGrpMod128 = Reg::UpdateMask<XType>(p.resRemainGrpMod128);
    for (uint16_t nBubIdx = 0; nBubIdx < static_cast<uint16_t>(p.bubNLen); ++nBubIdx) {
        for (uint16_t groupIdx = 0; groupIdx < static_cast<uint16_t>(p.mainGroupNum); ++groupIdx) {
            DequantGt128Group<XType, WType, hasAntiquantOffset, tailInMainGroup, false>(p, nBubIdx, groupIdx, regs,
                                                                                        maskGrpMod128);
        }
        for (uint16_t tailGroup = 0; tailGroup < static_cast<uint16_t>(p.tailGroupInBubKLen); ++tailGroup) {
            DequantGt128Group<XType, WType, hasAntiquantOffset, tailInTailGroup, true>(p, nBubIdx, p.mainGroupNum, regs,
                                                                                       maskRemainGrpMod128);
        }
        // 校正从 reg 到 ub 的搬出地址，递增 C0 (32 Byte) 大小的地址
        p.weightOutBaseAddr0 = p.oriWeightOutBaseAddr0 + 16 * (nBubIdx + 1);
        p.weightOutBaseAddr1 = p.oriWeightOutBaseAddr1 + 16 * (nBubIdx + 1);
    }
}

template <typename XType, typename WType, bool hasAntiquantOffset>
__aicore__ inline void AntiquantW4PergroupGt128NKCase2(ParamsGroupSizeGt128<XType, WType>& p)
{
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    Reg::RegTensor<XType> offset;
    Reg::RegTensor<XType> scale;
    Reg::RegTensor<typename RegTensorActualT<WType>::T> weightB4;
    Reg::RegTensor<XType> weightB16;
    Reg::MaskReg maskAll = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskKLenMod128 = Reg::UpdateMask<XType>(p.tailKLen);

    for (uint16_t nBubIdx = 0; nBubIdx < static_cast<uint16_t>(p.bubNLen); ++nBubIdx) {
        if constexpr (hasAntiquantOffset) {
            // 16 即 BLOCK_CUBE
            Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(offset, p.offsetBaseAddr + nBubIdx * 16);
        }
        Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(scale, p.scaleBaseAddr + nBubIdx * 16);
        // 处理 bubKLen 中 128 对齐部分
        for (uint16_t vlIdx = 0; vlIdx < static_cast<uint16_t>(p.numVLInKLen); ++vlIdx) {
            Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                weightB4,
                (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr + nBubIdx * p.innerExtend +
                                                                     vlIdx * p.vlB4SizeInByte));
            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16, weightB4, maskAll);
            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightB16, weightB16, offset, maskAll);
            }
            Reg::Mul(weightB16, weightB16, scale, maskAll);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr0, weightB16, p.dataBlockStride, p.repeatStride0, maskAll);
        }
        // 处理 bubKLen 相对于 128 的尾块
        for (uint16_t tailVL = 0; tailVL < static_cast<uint16_t>(p.tailVLInKLen); ++tailVL) {
            Reg::DataCopy<typename RegTensorActualT<WType>::T, Reg::LoadDist::DIST_UNPACK4_B8>(
                weightB4,
                (__local_mem__ typename RegTensorActualT<WType>::T*)(p.weightInBaseAddr + nBubIdx * p.innerExtend +
                                                                     p.numVLInKLen * p.vlB4SizeInByte));
            Reg::Cast<XType, typename RegTensorActualT<WType>::T, castTrait>(weightB16, weightB4, maskKLenMod128);
            if constexpr (hasAntiquantOffset) {
                Reg::Add(weightB16, weightB16, offset, maskKLenMod128);
            }
            Reg::Mul(weightB16, weightB16, scale, maskKLenMod128);
            Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                p.weightOutBaseAddr0, weightB16, p.dataBlockStride, p.repeatStride0, maskKLenMod128);
        }
        // 校正从 reg 到 ub 的搬出地址，递增 C0 (32 Byte) 大小的地址
        p.weightOutBaseAddr0 = p.oriWeightOutBaseAddr0 + 16 * (nBubIdx + 1);
    }
}

// 奇偶组共用权重寄存器和 Cast 全掩码，分别使用各自的偏移、缩放和写回掩码。
template <typename XType, typename WType, bool hasAntiquantOffset>
struct Group32Pair {
    using Packed = typename RegTensorActualT<WType>::T;
    const ParamsGroupSize32OddNK<XType>& groupParams;
    uint16_t groupIdx;
    uint16_t nIdx;
    Reg::RegTensor<Packed>& weightB4;
    Reg::RegTensor<XType>& weightB16;
    Reg::MaskReg& maskAll;

    template <bool even>
    __aicore__ inline void LoadScale(Reg::RegTensor<XType>& offset, Reg::RegTensor<XType>& scale,
                                     Reg::AddrReg& addRegScale) const
    {
        if constexpr (hasAntiquantOffset) {
            Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
                offset, even ? groupParams.offsetEvenAddr : groupParams.offsetOddAddr, addRegScale);
        }
        Reg::DataCopy<XType, Reg::LoadDist::DIST_BRC_B16>(
            scale, even ? groupParams.scaleEvenAddr : groupParams.scaleOddAddr, addRegScale);
    }

    __aicore__ inline void DequantAndStore(__local_mem__ XType*& weightOutAddr, Reg::RegTensor<XType>& offset,
                                           Reg::RegTensor<XType>& scale, Reg::MaskReg& maskWeight) const
    {
        // 转换覆盖整个寄存器，反量化和写回只处理当前组的有效元素。
        Reg::Cast<XType, Packed, castTraitNorm>(weightB16, weightB4, maskAll);
        if constexpr (hasAntiquantOffset) {
            Reg::Add(weightB16, weightB16, offset, maskWeight);
        }
        Reg::Mul(weightB16, weightB16, scale, maskWeight);
        Reg::DataCopy<XType, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            weightOutAddr, weightB16, groupParams.dataBlockStride, groupParams.repeatStride, maskWeight);
    }

    template <bool even, bool useVag = true>
    __aicore__ inline void DequantGroup32NK(__local_mem__ XType*& weightOutAddr, Reg::RegTensor<XType>& offset,
                                            Reg::RegTensor<XType>& scale, Reg::MaskReg& maskWeight) const
    {
        const uint16_t groupVLNum = static_cast<uint16_t>(even ? groupParams.evenGroupVLNum :
                                                                 groupParams.oddGroupVLNum);
        uint32_t maskWeightValue = even ? groupParams.maskWeightEven : groupParams.maskWeightOdd;
        auto weightInAddr = even ? groupParams.weightInEvenAddr : groupParams.weightInOddAddr;
        for (uint16_t vlIdx = 0; vlIdx < groupVLNum; ++vlIdx) {
            if constexpr (useVag) {
                Reg::AddrReg addRegWeight = Reg::CreateAddrReg<Packed>(groupIdx, groupParams.weightGroupPairStride,
                                                                       nIdx, groupParams.weightNStride, vlIdx,
                                                                       groupParams.weightVLStride);
                LoadGroupWeight<WType>(weightB4, weightInAddr, addRegWeight);
            } else {
                Reg::DataCopy<Packed, Reg::LoadDist::DIST_UNPACK4_B8>(
                    weightB4, (__local_mem__ Packed*)(weightInAddr + groupIdx * groupParams.weightGroupPairStride +
                                                      nIdx * groupParams.weightNStride));
            }
            maskWeight = Reg::UpdateMask<XType>(maskWeightValue);
            DequantAndStore(weightOutAddr, offset, scale, maskWeight);
        }
    }
};

template <typename XType, typename WType, bool hasAntiquantOffset, bool reusePrevGroup, bool crossBorder, bool useVag>
__aicore__ inline void AntiquantW4Pergroup32OddNK(ParamsGroupSize32OddNK<XType>& p)
{
    using Packed = typename RegTensorActualT<WType>::T;
    Reg::RegTensor<XType> offsetOdd;
    Reg::RegTensor<XType> scaleOdd;
    Reg::RegTensor<XType> offsetEven;
    Reg::RegTensor<XType> scaleEven;
    Reg::RegTensor<Packed> weightB4;
    Reg::RegTensor<XType> weightB16;
    Reg::MaskReg maskAll = Reg::CreateMask<XType, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskWeightBorder = Reg::CreateMask<XType, Reg::MaskPattern::Q>();
    // 生成跨group计算时的mask，低32位为0，高96位为1
    Reg::MaskNot(maskWeightBorder, maskWeightBorder, maskAll);
    Reg::MaskReg maskWeightOdd;
    Reg::MaskReg maskWeightEven;

    for (uint16_t groupIdx = 0; groupIdx < static_cast<uint16_t>(p.groupPairNum); ++groupIdx) {
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(p.bubNLen); ++nIdx) {
            Reg::AddrReg addRegScale = Reg::CreateAddrReg<XType>(groupIdx, p.scaleGroupPairStride, nIdx,
                                                                 p.scaleNStride);
            Reg::AddrReg addRegWeightBorder = Reg::CreateAddrReg<Packed>(groupIdx, p.weightGroupPairStride, nIdx,
                                                                         p.weightNStride);
            const Group32Pair<XType, WType, hasAntiquantOffset> pair{p, groupIdx, nIdx, weightB4, weightB16, maskAll};
            pair.template LoadScale<false>(offsetOdd, scaleOdd, addRegScale);
            pair.template DequantGroup32NK<false>(p.weightOutOddAddr, offsetOdd, scaleOdd, maskWeightOdd);
            p.weightOutOddAddr -= p.offsetNWeightOutOdd;

            if constexpr (crossBorder) {
                pair.template LoadScale<true>(offsetEven, scaleEven, addRegScale);
                if constexpr (!reusePrevGroup) {
                    LoadGroupWeight<WType>(weightB4, p.weightInBorderAddr, addRegWeightBorder);
                }
                pair.DequantAndStore(p.weightOutBorderAddr, offsetEven, scaleEven, maskWeightBorder);
                pair.template DequantGroup32NK<true, useVag>(p.weightOutEvenAddr, offsetEven, scaleEven,
                                                             maskWeightEven);
                p.weightOutBorderAddr -= p.offsetNWeightOutBorder;
                p.weightOutEvenAddr -= p.offsetNWeightOutEven;
            }
        }
        p.weightOutOddAddr += p.offsetKWeightOut;
        if constexpr (crossBorder) {
            p.weightOutBorderAddr += p.offsetKWeightOut;
            p.weightOutEvenAddr += p.offsetKWeightOut;
        }
    }
}

} // namespace WeightQuantBatchMatmulV2::Arch35
