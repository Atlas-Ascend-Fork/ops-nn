/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_instr_opt_group_impl.h
 * \brief
 */

#ifndef CONV_INSTR_OPT_GROUP_IMPL_H
#define CONV_INSTR_OPT_GROUP_IMPL_H

#include "conv_config.h"
#include "conv_util.h"
#include "conv_instr_nd2nz_vf.h"

namespace ConvFunc {
using namespace AscendC;
using namespace conv;

template <class Intf>
class OptGroupLoadGM2UBTools {
public:
    __aicore__ inline OptGroupLoadGM2UBTools() {}

    __aicore__ inline void SetParams(Intf* self) { self_ = self; }

    __aicore__ inline void LoadGM2UB()
    {
        if (unlikely(self_->ctx.groupOptIter == self_->ctx.vecId)) {
            if constexpr (Intf::isQuantScene) {
                LocalTensor<int8_t> zeroTensor = self_->ctx.ndUbBuf.template Get<int8_t>();
                Duplicate<int8_t>(zeroTensor, 0, self_->ctx.ubBufSize);
            } else {
                LocalTensor<typename Intf::WeightT> zeroTensor = self_->ctx.ndUbBuf
                                                                     .template Get<typename Intf::WeightT>();
                Duplicate<typename Intf::WeightT>(zeroTensor, 0, self_->ctx.ubBufSize);
            }

            // For nddma wait vdup
            event_t eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(eventId);
            WaitFlag<HardEvent::V_MTE2>(eventId);

            if constexpr (Intf::formatOutput == ConvFormat::NDHWC || Intf::formatOutput == ConvFormat::NHWC) {
                NDDMAFirstSetCopyParamsHWC();
            } else {
                NDDMAFirstSetCopyParamsCHW();
            }
            ndTensor = self_->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
        }
        uint64_t gmOffset = 0;
        if constexpr (Intf::groupOptPreloadFlag) {
            uint64_t weightOneGroupSize = 0;
            if constexpr (Intf::formatWeight == ConvFormat::NCHW) {
                weightOneGroupSize = self_->ctx.coPerGroup * self_->ctx.ciPerGroup * self_->ctx.enlarge *
                                     self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            } else if constexpr (Intf::formatWeight == ConvFormat::HWCN) {
                weightOneGroupSize = self_->ctx.coPerGroup * self_->ctx.enlarge;
            }
            gmOffset = weightOneGroupSize * self_->ctx.groupOptIter;
        }
        if constexpr (Intf::formatOutput == ConvFormat::NDHWC || Intf::formatOutput == ConvFormat::NHWC) {
            uint64_t curSrcCoOpt = self_->ctx.convTilingData->orgCo;
            copyParamsHWC.loopInfo.loopSrcStride[NDDMA_LOOP1_INDEX] = curSrcCoOpt;
            copyParamsHWC.loopInfo.loopSrcStride[NDDMA_LOOP3_INDEX] = curSrcCoOpt * self_->ctx.ciPerGroup;
            copyParamsHWC.loopInfo.loopSize[NDDMA_LOOP2_INDEX] = self_->ctx.singleGroups;
            DataCopy<typename Intf::WeightT, NDDMA_HWC_DIMS, kDefaultMultiCopyConfig>(
                ndTensor, self_->ctx.bgm[gmOffset], copyParamsHWC);
        } else {
            copyParams.loopInfo.loopSize[NDDMA_LOOP2_INDEX] = self_->ctx.singleGroups;
            DataCopy<typename Intf::WeightT, NDDMA_DIMS, kDefaultMultiCopyConfig>(ndTensor, self_->ctx.bgm[gmOffset],
                                                                                  copyParams);
        }
    }

private:
    __aicore__ inline void NDDMAFirstSetCopyParamsCHW()
    {
        uint64_t srcKSize = self_->ctx.ciPerGroup * self_->ctx.convTilingData->kernelHxkernelWxkernelD;
        // NDDMA Loop0 params
        copyParams.loopInfo.loopSize[NDDMA_LOOP0_INDEX] = srcKSize;
        copyParams.loopInfo.loopSrcStride[NDDMA_LOOP0_INDEX] = 1;
        copyParams.loopInfo.loopDstStride[NDDMA_LOOP0_INDEX] = 1;
        // NDDMA Loop1 params
        copyParams.loopInfo.loopSize[NDDMA_LOOP1_INDEX] = self_->ctx.coPerGroup;
        copyParams.loopInfo.loopSrcStride[NDDMA_LOOP1_INDEX] = srcKSize;
        copyParams.loopInfo.loopDstStride[NDDMA_LOOP1_INDEX] = self_->ctx.kUbSize;
        // NDDMA Loop2 params
        copyParams.loopInfo.loopSrcStride[NDDMA_LOOP2_INDEX] = self_->ctx.coPerGroup * srcKSize;
        copyParams.loopInfo.loopDstStride[NDDMA_LOOP2_INDEX] = self_->ctx.coPerGroup * self_->ctx.kUbSize + srcKSize;
    }

    __aicore__ inline void NDDMAFirstSetCopyParamsHWC()
    {
        // NDDMA Loop0 params
        copyParamsHWC.loopInfo.loopSize[NDDMA_LOOP0_INDEX] = self_->ctx.coPerGroup;
        copyParamsHWC.loopInfo.loopSrcStride[NDDMA_LOOP0_INDEX] = 1;
        copyParamsHWC.loopInfo.loopDstStride[NDDMA_LOOP0_INDEX] = 1;
        // NDDMA Loop1 params
        copyParamsHWC.loopInfo.loopSize[NDDMA_LOOP1_INDEX] = self_->ctx.ciPerGroup;
        copyParamsHWC.loopInfo.loopDstStride[NDDMA_LOOP1_INDEX] = self_->ctx.coOptAlign;
        // NDDMA Loop2 params
        copyParamsHWC.loopInfo.loopSrcStride[NDDMA_LOOP2_INDEX] = self_->ctx.coPerGroup;
        copyParamsHWC.loopInfo.loopDstStride[NDDMA_LOOP2_INDEX] = self_->ctx.coOptAlign * self_->ctx.ciPerGroup +
                                                                  self_->ctx.coPerGroup;
        // NDDMA Loop3 params
        copyParamsHWC.loopInfo.loopSize[NDDMA_LOOP3_INDEX] = self_->ctx.convTilingData->kernelHxkernelWxkernelD;
        copyParamsHWC.loopInfo.loopDstStride[NDDMA_LOOP3_INDEX] = self_->ctx.coOptAlign * self_->ctx.ciOptAlign;
    }

private:
    Intf* self_ = nullptr;
    NdDmaParams<typename Intf::WeightT, NDDMA_DIMS> copyParams;
    NdDmaParams<typename Intf::WeightT, NDDMA_HWC_DIMS> copyParamsHWC;
    LocalTensor<typename Intf::WeightT> ndTensor;
};

template <typename SrcT, typename DstT, typename VselrIndexT, typename IndexT>
__simd_callee__ inline void EmitBlockDiagChunk(__local_mem__ SrcT*& srcRow, MicroAPI::UnalignReg& ureg,
                                               MicroAPI::RegTensor<SrcT>& srcReg, MicroAPI::RegTensor<DstT>& dstReg,
                                               MicroAPI::RegTensor<VselrIndexT>& vselrIndexReg,
                                               MicroAPI::RegTensor<IndexT>& scatterIndexReg, MicroAPI::MaskReg& maskReg,
                                               __local_mem__ DstT* dstBase, uint32_t dstOffset, uint32_t chunkElems)
{
    MicroAPI::DataCopyUnAlign(srcReg, ureg, srcRow, chunkElems);
    MicroAPI::GatherImpl(dstReg, srcReg, vselrIndexReg);
    MicroAPI::DataCopyScatter<DstT, IndexT>(dstBase + dstOffset, dstReg, scatterIndexReg, maskReg);
}

template <typename SrcT, typename DstT, typename VselrIndexT, typename IndexT>
struct BlockDiagVselrVfParams {
    uint32_t groupsPerOpt;
    uint32_t rowsPerGroup;
    uint32_t ciPerGroup;
    uint32_t ciPerReg;
    uint32_t ci0LoopTimes;
    uint32_t ciPerRegShift;
    uint32_t ci0Shift;
    uint32_t ci0Mask;
    uint32_t srcRowStride;
    uint32_t dstNStride;
    uint32_t dstCi1Stride;
    uint32_t chunkElems;
    __local_mem__ SrcT* srcAddr;
    __local_mem__ DstT* dstAddr;
    __local_mem__ VselrIndexT* vselrIndexAddr;
    __local_mem__ IndexT* scatterIndexAddr;
};

template <typename SrcT, typename DstT, typename VselrIndexT, typename IndexT>
__simd_vf__ inline void TransBlockDiagVselrVf(const BlockDiagVselrVfParams<SrcT, DstT, VselrIndexT, IndexT> params)
{
    uint32_t maskL = params.chunkElems;
    MicroAPI::RegTensor<SrcT> srcReg;
    MicroAPI::RegTensor<DstT> dstReg;
    MicroAPI::RegTensor<VselrIndexT> vselrIndexReg;
    MicroAPI::RegTensor<IndexT> scatterIndexReg;
    MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<DstT>(maskL);
    MicroAPI::UnalignReg ureg;

    MicroAPI::DataCopy<VselrIndexT>(vselrIndexReg, params.vselrIndexAddr);
    MicroAPI::DataCopy<IndexT>(scatterIndexReg, params.scatterIndexAddr);

    const uint16_t groupsPerOpt = static_cast<uint16_t>(params.groupsPerOpt);
    const uint16_t rowsPerGroup = static_cast<uint16_t>(params.rowsPerGroup);
    uint32_t ciAcc = 0;
    for (uint16_t g = 0; g < groupsPerOpt; ++g) {
        uint32_t startChunk = ciAcc >> params.ciPerRegShift;
        uint32_t endChunk = (ciAcc + params.ciPerGroup + params.ciPerReg - 1) >> params.ciPerRegShift;
        uint32_t startCi1 = startChunk >> params.ci0Shift;
        uint32_t endCi1 = (endChunk - 1) >> params.ci0Shift;
        uint16_t ci1Count = static_cast<uint16_t>(endCi1 - startCi1 + 1);

        __local_mem__ SrcT* srcGroup = params.srcAddr +
                                       static_cast<uint32_t>(g) * params.rowsPerGroup * params.srcRowStride +
                                       startChunk * params.chunkElems;
        __local_mem__ DstT* dstGroup = params.dstAddr +
                                       static_cast<uint32_t>(g) * params.rowsPerGroup * params.dstNStride +
                                       startCi1 * params.dstCi1Stride;
        for (uint16_t r = 0; r < rowsPerGroup; ++r) {
            __local_mem__ SrcT* srcRow = srcGroup + static_cast<uint32_t>(r) * params.srcRowStride;
            MicroAPI::DataCopyUnAlignPre(ureg, srcRow);
            __local_mem__ DstT* dstBlock = dstGroup + static_cast<uint32_t>(r) * params.dstNStride;
            for (uint16_t c1 = 0; c1 < ci1Count; ++c1) {
                uint32_t ci1Index = startCi1 + c1;
                uint32_t c0Begin = (c1 == 0) ? (startChunk & params.ci0Mask) : 0;
                uint32_t c0Last = (ci1Index == endCi1) ? ((endChunk - 1) & params.ci0Mask) : (params.ci0LoopTimes - 1);
                uint16_t c0Count = static_cast<uint16_t>(c0Last - c0Begin + 1);
                __local_mem__ DstT* dstChunk = dstBlock + c0Begin * params.ciPerReg;
                for (uint16_t c0 = 0; c0 < c0Count; ++c0) {
                    EmitBlockDiagChunk(srcRow, ureg, srcReg, dstReg, vselrIndexReg, scatterIndexReg, maskReg, dstChunk,
                                       0, params.chunkElems);
                    dstChunk += params.ciPerReg;
                }
                dstBlock += params.dstCi1Stride;
            }
        }
        ciAcc += params.ciPerGroup;
    }
}

template <class Intf>
class OptGroupTransND2NZTools {
public:
    __aicore__ inline OptGroupTransND2NZTools() {}

    __aicore__ inline void SetParams(Intf* self)
    {
        self_ = self;

        if (self_->ctx.vselrFlag) {
            InitVselrParams();
            indexTensorVselr = self_->ctx.indexUbBuf.template Get<VselrIndexT>();
            indexTensorVscatter = self_->ctx.indexUbVscatterBuf.template Get<IndexT>();
        } else {
            indexTensor = self_->ctx.indexUbBuf.template Get<IndexT>();
        }
        ndTensor = self_->ctx.ndUbBuf.template Get<SrcT>();

        if constexpr (Intf::isQuantScene) {
            coOptLoopTimes = self_->ctx.co1Opt * B8_CO0_LOOP_TIMES;
            coPerReg = BLOCK_L0_N / B8_CO0_LOOP_TIMES;
        } else {
            coOptLoopTimes = self_->ctx.co1Opt * CO0_LOOP_TIMES;
            coPerReg = BLOCK_L0_N / CO0_LOOP_TIMES;
        }
    }

    __aicore__ inline void TransND2NZ()
    {
        if (unlikely(self_->ctx.groupOptIter == self_->ctx.vecId)) {
            if (self_->ctx.vselrFlag) {
                SetIndexVselr();
                if constexpr (IsBlockDiagVselrSupported()) {
                    if (CanUseBlockDiagVselr()) {
                        uint32_t nzOffsetSize = VSCATTER_OFFSET * Intf::k0 *
                                                self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.ci1Opt;
                        uint32_t nzElems = self_->ctx.ubBufSize + nzOffsetSize;
                        Duplicate<typename Intf::WeightT>(self_->ctx.nzTensor, 0, nzElems);
                    }
                }
            } else {
                SetIndex();
            }
        }

        // Due to the VF compile, reusing code it's bound to make scalar increase.
        if constexpr (Intf::formatOutput == ConvFormat::NCDHW) {
            TransNCDHW2NZ();
        } else if constexpr (Intf::formatOutput == ConvFormat::NCHW) {
            if (self_->ctx.vselrFlag) {
                if constexpr (IsBlockDiagVselrSupported()) {
                    if (CanUseBlockDiagVselr()) {
                        TransNCHW2NZVselrBlockDiag();
                    } else {
                        TransNCHW2NZVselr();
                    }
                } else {
                    TransNCHW2NZVselr();
                }
            } else {
                TransNCHW2NZ();
            }
        } else if constexpr (Intf::formatOutput == ConvFormat::NDHWC) {
            TransNDHWC2NZ();
        } else if constexpr (Intf::formatOutput == ConvFormat::NHWC) {
            TransNHWC2NZ();
        }
    }

private:
    __aicore__ inline void SetIndex()
    {
        IndexT curValue = 0;
        for (uint8_t idx = 0; idx < Intf::k0; ++idx) {
            indexTensor.SetValue(idx, curValue);
            if constexpr (Intf::formatOutput == ConvFormat::NCDHW || Intf::formatOutput == ConvFormat::NCHW) {
                curValue += self_->ctx.convTilingData->kernelHxkernelWxkernelD;
            } else {
                curValue += self_->ctx.coOptAlign;
            }
        }
        event_t eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventId);
        WaitFlag<HardEvent::S_V>(eventId);

        __ubuf__ IndexT* indexAddr = (__ubuf__ IndexT*)indexTensor.GetPhyAddr();
        uint16_t repeatTimes = static_cast<uint16_t>(REG_SIZE / sizeof(IndexT) / Intf::k0 - 1);
        IndexT nStride;
        if constexpr (Intf::formatOutput == ConvFormat::NCDHW || Intf::formatOutput == ConvFormat::NCHW) {
            nStride = static_cast<IndexT>(self_->ctx.kUbSize);
        } else {
            nStride = static_cast<IndexT>(1);
        }
        SetIndexVf(indexAddr, repeatTimes, nStride, static_cast<uint8_t>(Intf::k0));
    }

    __aicore__ inline void InitVselrParams()
    {
        uint64_t khkwNums = REG_SIZE / Intf::sizeOfWeight / self_->ctx.convTilingData->kernelHxkernelW;
        if (khkwNums >= Intf::k0) {
            ciPerReg = Intf::k0;
            ci0LoopTimes = 1;
            ci1LoopTimes = self_->ctx.ci1Opt;
        } else {
            for (uint16_t idx = Intf::k0 / VSELR_CI0_DIV_NUM; idx > 0; idx = idx / VSELR_CI0_DIV_NUM) {
                if (khkwNums >= idx) {
                    ciPerReg = idx;
                    ci0LoopTimes = Intf::k0 / idx;
                    ci1LoopTimes = self_->ctx.ci1Opt;
                    break;
                }
            }
        }
    }

    static constexpr bool IsBlockDiagVselrSupported()
    {
        return VEC_NUM == SINGLE_VEC_CORE &&
               (sizeof(typename Intf::WeightT) == sizeof(half) || sizeof(typename Intf::WeightT) == sizeof(float));
    }

    __aicore__ inline bool CanUseBlockDiagVselr()
    {
        if constexpr (!IsBlockDiagVselrSupported()) {
            return false;
        } else {
            const auto* t = self_->ctx.convTilingData;
            const uint32_t khkw = t->kernelHxkernelW;
            if (t->kernelHxkernelWxkernelD != khkw || self_->ctx.enlarge <= 1 || self_->ctx.ciPerGroup == 0 ||
                self_->ctx.coPerGroup == 0) {
                return false;
            }
            if (ciPerReg == 0 || ci0LoopTimes == 0 || ci1LoopTimes == 0 || (ciPerReg & (ciPerReg - 1)) != 0 ||
                (ci0LoopTimes & (ci0LoopTimes - 1)) != 0 || self_->ctx.ci1Opt != ci1LoopTimes) {
                return false;
            }
            const uint32_t packElems = static_cast<uint64_t>(ciPerReg) * khkw;
            if (packElems > REG_SIZE / sizeof(typename Intf::WeightT)) {
                return false;
            }
            uint32_t neededChunks = CeilDiv(self_->ctx.ciOpt, ciPerReg);
            if (neededChunks > static_cast<uint32_t>(ci1LoopTimes) * ci0LoopTimes) {
                return false;
            }
            return true;
        }
    }

    __aicore__ inline void SetIndexVselr()
    {
        VselrIndexT vselrIndex = 0;
        IndexT scatterIndex = 0;
        uint32_t tensorIdx = 0;
        // Vscatter offset by 17 * 32B to avoid bank conflicts.
        IndexT scatterStride = static_cast<IndexT>(Intf::k0 * (self_->ctx.coOptAlign + VSCATTER_OFFSET));
        for (uint16_t khkwIdx = 0; khkwIdx < self_->ctx.convTilingData->kernelHxkernelW; ++khkwIdx) {
            for (uint16_t ciIdx = 0; ciIdx < ciPerReg; ++ciIdx) {
                vselrIndex = khkwIdx * static_cast<VselrIndexT>(1) + ciIdx * self_->ctx.convTilingData->kernelHxkernelW;
                scatterIndex = khkwIdx * scatterStride + ciIdx * static_cast<IndexT>(1);
                indexTensorVselr.SetValue(tensorIdx, vselrIndex);
                indexTensorVscatter.SetValue(tensorIdx, scatterIndex);
                tensorIdx++;
            }
        }
    }

    /**
     * use vselr to transform NCHW to nZ.
     * There are a total of 3 layers of loops, from inner to outer they are: ci0, ci1Opt, coutOpt.
     * Data flow: ndTensor -> ureg -> srcReg -> dstReg -> nzTensor
     */
    __aicore__ inline void TransNCHW2NZVselr()
    {
        // coutOpt loop times
        uint16_t nLoopTimes = self_->ctx.coOptAlign;

        // Src stride of continuous unalign moving in, (ciPerReg * kh * kw) pieces of data each time.
        uint32_t srcCi0Stride = ciPerReg * self_->ctx.convTilingData->kernelHxkernelW;
        // DstNStride is k0 because of data layout is nZ.
        uint32_t dstNStride = Intf::k0;
        /*
         * DstCi1Stride is (k0 * kh * kw * coOptAlign) before offset.
         * The offset size is (k0 * kh * kw * VSCATTER_OFFSET).
         * Subtracting ciPerReg is because the loop of ci0 has been eliminated.
         */
        uint32_t dstCi1Stride = Intf::k0 * self_->ctx.convTilingData->kernelHxkernelW *
                                    (self_->ctx.coOptAlign + VSCATTER_OFFSET) -
                                Intf::k0;
        uint32_t dstCi0Stride = ciPerReg;
        // mask: only (ciPerReg * kh * kw) valid data
        uint32_t maskL = ciPerReg * self_->ctx.convTilingData->kernelHxkernelW;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<SrcT> srcReg;
            MicroAPI::RegTensor<DstT> dstReg;
            MicroAPI::RegTensor<VselrIndexT> vselrIndexReg;
            MicroAPI::RegTensor<IndexT> scatterIndexReg;
            MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<DstT>(maskL);
            MicroAPI::UnalignReg ureg;

            __local_mem__ SrcT* srcAddr = (__local_mem__ SrcT*)ndTensor.GetPhyAddr();
            __local_mem__ DstT* dstAddr = (__local_mem__ DstT*)self_->ctx.nzTensor.GetPhyAddr();
            __local_mem__ VselrIndexT* vselrIndexAddr = (__local_mem__ VselrIndexT*)indexTensorVselr.GetPhyAddr();
            __local_mem__ IndexT* scatterIndexAddr = (__local_mem__ IndexT*)indexTensorVscatter.GetPhyAddr();

            // Move index data from LocalTensor to RegTensor
            MicroAPI::DataCopy<VselrIndexT>(vselrIndexReg, vselrIndexAddr);
            MicroAPI::DataCopy<IndexT>(scatterIndexReg, scatterIndexAddr);

            __local_mem__ DstT* dst = dstAddr;
            MicroAPI::DataCopyUnAlignPre(ureg, srcAddr);
            for (uint16_t nIndex = 0; nIndex < nLoopTimes; nIndex++) {
                dst = dstAddr + nIndex * dstNStride;
                for (uint16_t ci1Index = 0; ci1Index < ci1LoopTimes; ci1Index++) {
                    for (uint16_t ci0Index = 0; ci0Index < ci0LoopTimes; ci0Index++) {
                        // Data flow: ndTensor -> ureg -> srcReg. Auto Update srcAddr: srcAddr += srcCi0Stride
                        MicroAPI::DataCopyUnAlign(srcReg, ureg, srcAddr, srcCi0Stride);
                        // vselr not support fp32, so here use API: GatherImpl
                        GatherImpl(dstReg, srcReg, vselrIndexReg);
                        MicroAPI::DataCopyScatter<DstT, IndexT>(dst, dstReg, scatterIndexReg, maskReg);
                        dst += dstCi0Stride;
                    }
                    dst += dstCi1Stride;
                }
            }
        }
    }

    __aicore__ inline void TransBlockDiagVselrVfFast()
    {
        constexpr uint32_t kChunkElems = VSELR_CI_PER_REG * VSELR_KERNEL_HW_SIZE;
        constexpr uint32_t kRegShift = 3;
        const uint16_t groupsPerOpt = static_cast<uint16_t>(self_->ctx.enlarge);
        const uint16_t rowsPerGroup = static_cast<uint16_t>(self_->ctx.coPerGroup);
        const uint32_t ciPerGroup = self_->ctx.ciPerGroup;
        const uint32_t srcRowStride = self_->ctx.kUbSize;
        const uint32_t dstNStride = Intf::k0;
        const uint32_t dstCi1Stride = Intf::k0 * VSELR_KERNEL_HW_SIZE * (self_->ctx.coOptAlign + VSCATTER_OFFSET);
        constexpr uint32_t kDstCi0Stride = VSELR_CI_PER_REG;
        uint32_t maskL = kChunkElems;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<SrcT> srcReg;
            MicroAPI::RegTensor<DstT> dstReg;
            MicroAPI::RegTensor<VselrIndexT> vselrIndexReg;
            MicroAPI::RegTensor<IndexT> scatterIndexReg;
            MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<DstT>(maskL);
            MicroAPI::UnalignReg ureg;

            __local_mem__ SrcT* srcAddr = (__local_mem__ SrcT*)ndTensor.GetPhyAddr();
            __local_mem__ DstT* dstAddr = (__local_mem__ DstT*)self_->ctx.nzTensor.GetPhyAddr();
            __local_mem__ VselrIndexT* vselrIndexAddr = (__local_mem__ VselrIndexT*)indexTensorVselr.GetPhyAddr();
            __local_mem__ IndexT* scatterIndexAddr = (__local_mem__ IndexT*)indexTensorVscatter.GetPhyAddr();

            MicroAPI::DataCopy<VselrIndexT>(vselrIndexReg, vselrIndexAddr);
            MicroAPI::DataCopy<IndexT>(scatterIndexReg, scatterIndexAddr);

            uint32_t ciAcc = 0;
            for (uint16_t g = 0; g < groupsPerOpt; ++g) {
                uint32_t startChunk = ciAcc >> kRegShift;
                uint32_t endChunk = (ciAcc + ciPerGroup + VSELR_CI_PER_REG - 1) >> kRegShift;
                uint32_t startCi1 = startChunk >> 1;
                uint32_t endCi1 = (endChunk + 1) >> 1;
                uint16_t ci1Count = static_cast<uint16_t>(endCi1 - startCi1);

                __local_mem__ SrcT* srcGroup = srcAddr + static_cast<uint32_t>(g) * rowsPerGroup * srcRowStride +
                                               startCi1 * VSELR_CI0_LOOP_TIMES * kChunkElems;
                __local_mem__ DstT* dstGroup = dstAddr + static_cast<uint32_t>(g) * rowsPerGroup * dstNStride +
                                               startCi1 * dstCi1Stride;
                for (uint16_t r = 0; r < rowsPerGroup; ++r) {
                    __local_mem__ SrcT* srcRow = srcGroup + static_cast<uint32_t>(r) * srcRowStride;
                    MicroAPI::DataCopyUnAlignPre(ureg, srcRow);
                    __local_mem__ DstT* dstCi1Ptr = dstGroup + static_cast<uint32_t>(r) * dstNStride;
                    for (uint16_t c1 = 0; c1 < ci1Count; ++c1) {
                        EmitBlockDiagChunk(srcRow, ureg, srcReg, dstReg, vselrIndexReg, scatterIndexReg, maskReg,
                                           dstCi1Ptr, 0, kChunkElems);
                        EmitBlockDiagChunk(srcRow, ureg, srcReg, dstReg, vselrIndexReg, scatterIndexReg, maskReg,
                                           dstCi1Ptr, kDstCi0Stride, kChunkElems);
                        dstCi1Ptr += dstCi1Stride;
                    }
                }
                ciAcc += ciPerGroup;
            }
        }
    }

    __aicore__ inline void TransNCHW2NZVselrBlockDiag()
    {
        const auto* t = self_->ctx.convTilingData;
        const uint32_t khkw = t->kernelHxkernelW;
        if (khkw == VSELR_KERNEL_HW_SIZE && ciPerReg == VSELR_CI_PER_REG && ci0LoopTimes == VSELR_CI0_LOOP_TIMES) {
            TransBlockDiagVselrVfFast();
            return;
        }
        uint32_t ciPerRegShift = 0;
        for (uint32_t v = ciPerReg; v > 1; v >>= 1) {
            ++ciPerRegShift;
        }
        uint32_t ci0Shift = 0;
        for (uint32_t v = ci0LoopTimes; v > 1; v >>= 1) {
            ++ci0Shift;
        }

        BlockDiagVselrVfParams<SrcT, DstT, VselrIndexT, IndexT> params;
        params.groupsPerOpt = self_->ctx.enlarge;
        params.rowsPerGroup = self_->ctx.coPerGroup;
        params.ciPerGroup = self_->ctx.ciPerGroup;
        params.ciPerReg = ciPerReg;
        params.ci0LoopTimes = ci0LoopTimes;
        params.ciPerRegShift = ciPerRegShift;
        params.ci0Shift = ci0Shift;
        params.ci0Mask = static_cast<uint32_t>(ci0LoopTimes) - 1;
        params.srcRowStride = self_->ctx.kUbSize;
        params.dstNStride = Intf::k0;
        params.dstCi1Stride = Intf::k0 * khkw * (self_->ctx.coOptAlign + VSCATTER_OFFSET);
        params.chunkElems = ciPerReg * khkw;
        params.srcAddr = (__local_mem__ SrcT*)ndTensor.GetPhyAddr();
        params.dstAddr = (__local_mem__ DstT*)self_->ctx.nzTensor.GetPhyAddr();
        params.vselrIndexAddr = (__local_mem__ VselrIndexT*)indexTensorVselr.GetPhyAddr();
        params.scatterIndexAddr = (__local_mem__ IndexT*)indexTensorVscatter.GetPhyAddr();
        TransBlockDiagVselrVf<SrcT, DstT, VselrIndexT, IndexT>(params);
    }

    __aicore__ inline void TransNCHW2NZ()
    {
        TransND2NZVfParams<SrcT, DstT, IndexT> params;
        FillCommonNd2NzParams(params);
        params.srcCiStride = self_->ctx.convTilingData->kernelHxkernelW * Intf::k0;
        params.srcKhKwStride = 1;
        params.srcCoStride = coPerReg * self_->ctx.kUbSize;
        TransND2NZVf<SrcT, DstT, RegT, IndexT, Intf::isQuantScene>(params);
    }

    __aicore__ inline void TransNCDHW2NZ()
    {
        TransND2NZVfParams<SrcT, DstT, IndexT> params;
        FillCommonNd2NzParams(params);
        params.srcCiStride = self_->ctx.convTilingData->kernelHxkernelWxkernelD * Intf::k0;
        params.srcKhKwStride = 1;
        params.srcCoStride = coPerReg * self_->ctx.kUbSize;

        TransND2NZKdVfParams kdParams;
        kdParams.kdLoopTimes = self_->ctx.convTilingData->kernelD;
        kdParams.srcKdStride = self_->ctx.convTilingData->kernelHxkernelW;
        kdParams.dstKdStride = self_->ctx.ci1Opt * params.dstCiStride;
        TransND2NZKdVf<SrcT, DstT, RegT, IndexT, Intf::isQuantScene>(params, kdParams);
    }

    __aicore__ inline void TransNDHWC2NZ()
    {
        TransND2NZVfParams<SrcT, DstT, IndexT> params;
        FillCommonNd2NzParams(params);
        uint32_t srcGroupOptSize = self_->ctx.coOptAlign * self_->ctx.ciOptAlign;
        params.srcCiStride = self_->ctx.coOptAlign * Intf::k0;
        params.srcKhKwStride = srcGroupOptSize;
        params.srcCoStride = coPerReg;

        TransND2NZKdVfParams kdParams;
        kdParams.kdLoopTimes = self_->ctx.convTilingData->kernelD;
        kdParams.srcKdStride = self_->ctx.convTilingData->kernelHxkernelW * srcGroupOptSize;
        kdParams.dstKdStride = self_->ctx.convTilingData->kernelHxkernelW * self_->ctx.coOptAlign * self_->ctx.ci1Opt *
                               Intf::k0; // ci1Opt has updated in groupOptTail
        TransND2NZKdVf<SrcT, DstT, RegT, IndexT, Intf::isQuantScene>(params, kdParams);
    }

    __aicore__ inline void TransNHWC2NZ()
    {
        TransND2NZVfParams<SrcT, DstT, IndexT> params;
        FillCommonNd2NzParams(params);
        params.srcCiStride = self_->ctx.coOptAlign * Intf::k0;
        params.srcKhKwStride = self_->ctx.coOptAlign * self_->ctx.ciOptAlign;
        params.srcCoStride = coPerReg;
        TransND2NZVf<SrcT, DstT, RegT, IndexT, Intf::isQuantScene>(params);
    }

private:
    Intf* self_ = nullptr;

    using SrcT = typename Conditional<Intf::isQuantScene, int8_t, typename Intf::WeightT>::type;
    using DstT = typename Conditional<Intf::isQuantScene, int8_t, typename Intf::WeightT>::type;
    using RegT = typename Conditional<Intf::isQuantScene, int16_t, typename Intf::WeightT>::type;
    using IndexT = typename Conditional<AscendC::IsSameType<typename Intf::WeightT, float>::value, uint32_t,
                                        uint16_t>::type;
    using VselrIndexT = typename Conditional<Intf::isQuantScene, uint8_t, IndexT>::type;

    LocalTensor<SrcT> ndTensor;
    LocalTensor<IndexT> indexTensor;
    LocalTensor<VselrIndexT> indexTensorVselr;
    LocalTensor<IndexT> indexTensorVscatter;

    uint16_t coOptLoopTimes = 0;
    uint16_t coPerReg = 0;
    uint16_t ciPerReg = 0;
    uint16_t ci0LoopTimes = 0;
    uint16_t ci1LoopTimes = 0;

    __aicore__ inline void FillCommonNd2NzParams(TransND2NZVfParams<SrcT, DstT, IndexT>& params)
    {
        params.ciLoopTimes = self_->ctx.ci1Opt;
        params.coLoopTimes = coOptLoopTimes;
        params.khkwLoopTimes = self_->ctx.convTilingData->kernelHxkernelW;
        params.dstCiStride = self_->ctx.convTilingData->kernelHxkernelW * Intf::k0 * self_->ctx.coOptAlign;
        params.dstKhKwStride = Intf::k0 * self_->ctx.coOptAlign;
        params.dstCoStride = coPerReg * Intf::k0;
        params.srcAddr = (__ubuf__ SrcT*)ndTensor.GetPhyAddr();
        params.dstAddr = (__ubuf__ DstT*)self_->ctx.nzTensor.GetPhyAddr();
        params.indexAddr = (__ubuf__ IndexT*)indexTensor.GetPhyAddr();
    }
};

template <class Intf>
class OptGroupLoadUB2L1Tools {
public:
    __aicore__ inline OptGroupLoadUB2L1Tools() {}

    __aicore__ inline void SetParams(Intf* self) { self_ = self; }

    __aicore__ inline void LoadUB2L1()
    {
        if constexpr (Intf::isConv3D) {
            SetCopyParams3D();
        } else {
            SetCopyParams2D();
        }

        if constexpr (!Intf::bL1DBFlag) {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1, self_->ctx.nzTensor[srcOffset], copyParams);
        } else {
            DataCopy<typename Intf::WeightT>(self_->ctx.bl1[self_->ctx.pingPongFlag * self_->ctx.bL1SpaceSize],
                                             self_->ctx.nzTensor[srcOffset], copyParams);
            self_->ctx.pingPongFlag ^= 1;
        }
    }

private:
    __aicore__ inline void SetCopyParams2D()
    {
        if (unlikely(self_->ctx.groupOptIter == self_->ctx.vecId)) {
            copyParams.blockCount = self_->ctx.convTilingData->kBL1 / Intf::k0;
            copyParams.blockLen = self_->ctx.convTilingData->nBL1;
            copyParams.srcStride = self_->ctx.co1Opt * BLOCK_L0_N - self_->ctx.convTilingData->nBL1;
            // Increase the offset size of vscatter: 17 * 32B
            if (self_->ctx.vselrFlag) {
                copyParams.srcStride += VSCATTER_OFFSET;
            }
        }

        if constexpr (Intf::isKL1NL0FullLoad) {
            srcOffset = self_->ctx.coStartPos * Intf::k0 +
                        self_->ctx.kBL1Iter * self_->ctx.convTilingData->kBL1 * self_->ctx.coOptAlign;
        } else {
            srcOffset = (self_->ctx.coStartPos + self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1) * Intf::k0 +
                        self_->ctx.kBL1Iter * self_->ctx.convTilingData->kBL1 * self_->ctx.coOptAlign;
        }
        // Increase the offset size of vscatter: kBL1Iter * (kBL1 / k0) * 17 * k0
        if (self_->ctx.vselrFlag) {
            srcOffset += self_->ctx.kBL1Iter * self_->ctx.convTilingData->kBL1 * VSCATTER_OFFSET;
        }
    }

    __aicore__ inline void SetCopyParams3D()
    {
        if (unlikely(self_->ctx.loadUB2L1Iter == 0)) {
            copyParams.blockLen = self_->ctx.convTilingData->nBL1;
            copyParams.srcStride = self_->ctx.co1Opt * BLOCK_L0_N - self_->ctx.convTilingData->nBL1;
            kOffset = self_->ctx.bL1Dk * self_->ctx.bL1Cin * self_->ctx.convTilingData->kernelHxkernelW;
        }

        uint64_t currentBL1Dk = IsKBL1Tail() ? self_->ctx.bL1DkTail : self_->ctx.bL1Dk;
        uint64_t currentBL1Cin1 = IsKBL1Tail() ? self_->ctx.bL1CinTail : self_->ctx.bL1Cin;
        copyParams.blockCount = currentBL1Dk * CeilDiv(currentBL1Cin1, Intf::k0) *
                                self_->ctx.convTilingData->kernelHxkernelW;

        if constexpr (Intf::isKL1NL0FullLoad) {
            srcOffset = self_->ctx.coStartPos * Intf::k0 + self_->ctx.kBL1Iter * kOffset * self_->ctx.coOptAlign;
        } else {
            srcOffset = (self_->ctx.coStartPos + self_->ctx.nBL1Iter * self_->ctx.convTilingData->nBL1) * Intf::k0 +
                        self_->ctx.kBL1Iter * kOffset * self_->ctx.coOptAlign;
        }
    }

    __aicore__ inline bool IsKBL1Tail()
    {
        if (self_->ctx.bL1CinLoadNum == 1) {
            return self_->ctx.kBL1Iter == self_->ctx.maxKBL1Iter;
        } else {
            return (self_->ctx.kBL1Iter + 1) % self_->ctx.bL1CinLoadNum == 0;
        }
    }

private:
    Intf* self_ = nullptr;

    DataCopyParams copyParams;
    uint64_t kOffset = 0;
    uint64_t srcOffset = 0;
};

}; // namespace ConvFunc

#endif // CONV_INSTR_OPT_GROUP_IMPL_H
