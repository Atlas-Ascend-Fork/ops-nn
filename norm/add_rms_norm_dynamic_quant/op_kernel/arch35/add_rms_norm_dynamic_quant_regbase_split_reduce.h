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
 * \file add_rms_norm_dynamic_quant_regbase_split_reduce.h
 * \brief
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPLIT_REDUCE_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPLIT_REDUCE_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"

namespace AddRmsNormDynamicQuant {
using namespace AddRmsNormDynamicQuantSplit;
constexpr SyncAllConfig SPLIT_SYNC = {PIPE_MTE3, PIPE_MTE2};
constexpr uint32_t SLOT_FLOATS = SLOT_BYTES / sizeof(float);
constexpr uint32_t REDUCE_ALIGN = REDUCE_VREG_PER_REPEAT * V_LENGTH;

template <typename T_Y>
__aicore__ inline void StoreQuantizedVF(__ubuf__ YCopyDtype<T_Y>* dst, RegTensor<float>& value, RegTensor<float>& scale,
                                        MaskReg& mask, uint32_t offset)
{
    RegTensor<float> scaled, rounded;
    RegTensor<half> halfValue;
    RegTensor<YCopyDtype<T_Y>> result;
    Div(scaled, value, scale, mask);
    if constexpr (IsSameType<T_Y, int4b_t>::value) {
        RegTensor<int16_t> intValue;
        RegTensor<uint16_t> packed;
        MaskReg halfMask = CreateMask<float, MaskPattern::H>();
        Cast<int16_t, float, castTraitFp322Int16>(intValue, scaled, mask);
        Cast<half, int16_t, castTraitInt162Half>(halfValue, intValue, mask);
        Pack(packed, (RegTensor<uint32_t>&)halfValue);
        Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)result, (RegTensor<half>&)packed, mask);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(dst + offset / NUM_TWO, result, halfMask);
    } else {
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Truncate<float, RoundMode::CAST_RINT>(rounded, scaled, mask);
            Cast<half, float, castTraitFp322Fp16>(halfValue, rounded, mask);
            Cast<T_Y, half, castTraitFp162Int8>(result, halfValue, mask);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Cast<T_Y, float, castTraitFp322Hifp8>(result, scaled, mask);
        } else {
            Cast<T_Y, float, castTraitFp322Fp8>(result, scaled, mask);
        }
        StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dst + offset, result, mask);
    }
}

// Each core owns a disjoint column range. Only the first core of a group publishes scales.
template <typename T_X, typename T_Y, bool Y3_MODE, bool Y4_MODE, bool SPLIT_N>
class KernelAddRmsNormDynamicQuantSplitReduce {
    using Y = YCopyDtype<T_Y>;

public:
    __aicore__ inline explicit KernelAddRmsNormDynamicQuantSplitReduce(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2, GM_ADDR beta,
                                GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, GM_ADDR y4, GM_ADDR x, GM_ADDR scale1,
                                GM_ADDR scale2, GM_ADDR workspace, const AddRmsNormDynamicQuantRegbaseTilingData* t)
    {
        tiling_ = t;
        n_ = t->numN;
        tile_ = static_cast<uint32_t>(t->baseN);
        beta_ = t->hasBeta;
        dual_ = t->outQuant1Flag && t->outQuant2Flag;
        // Give a lone second output the same fast path as a lone first output.
        smooth1_ = t->outQuant1Flag ? t->hasSmoothScale1 : t->hasSmoothScale2;
        smooth2_ = dual_ && t->hasSmoothScale2;
        const uint64_t block = GetBlockIdx();
        startRow_ = block * t->mPerCore;
        rows_ = block + 1 == GetBlockNum() ? t->mLastCore : t->mPerCore;
        cols_ = n_;
        if constexpr (SPLIT_N) {
            group_ = GetBlockNum() / t->numM;
            rank_ = block % group_;
            startRow_ = block / group_;
            rows_ = 1;
            const uint64_t units = (n_ - 1) / SEGMENT_ALIGN + 1;
            startCol_ = (static_cast<uint64_t>(units) * rank_ / group_) * SEGMENT_ALIGN;
            const uint64_t end = rank_ + 1 == group_ ?
                                     n_ :
                                     (static_cast<uint64_t>(units) * (rank_ + 1) / group_) * SEGMENT_ALIGN;
            cols_ = end - startCol_;
            partialGm_.SetGlobalBuffer((__gm__ float*)workspace);
        }
        tiles_ = (cols_ - 1) / tile_ + 1;
        cached_ = tiles_ < t->cachedTiles ? static_cast<uint32_t>(tiles_) : t->cachedTiles;
        x1Gm_.SetGlobalBuffer((__gm__ T_X*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma);
        if (beta_) {
            betaGm_.SetGlobalBuffer((__gm__ T_X*)beta);
        }
        if (smooth1_) {
            smooth1Gm_.SetGlobalBuffer((__gm__ T_X*)(t->outQuant1Flag ? smooth1 : smooth2));
        }
        if (smooth2_) {
            smooth2Gm_.SetGlobalBuffer((__gm__ T_X*)smooth2);
        }
        y1Gm_.SetGlobalBuffer((__gm__ Y*)(t->outQuant1Flag ? y1 : y2));
        scale1Gm_.SetGlobalBuffer((__gm__ float*)(t->outQuant1Flag ? scale1 : scale2));
        if (dual_) {
            y2Gm_.SetGlobalBuffer((__gm__ Y*)y2);
            scale2Gm_.SetGlobalBuffer((__gm__ float*)scale2);
        }
        if constexpr (Y3_MODE) {
            y3Gm_.SetGlobalBuffer((__gm__ float*)y3);
        }
        if constexpr (Y4_MODE) {
            y4Gm_.SetGlobalBuffer((__gm__ T_X*)y4);
        }
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        const uint64_t originalMode = GetOverflowMode<T_Y>();
        for (uint64_t first = 0; first < rows_; first += tiling_->baseM) {
            row_ = startRow_ + first;
            const uint64_t left = rows_ - first;
            batch_ = static_cast<uint32_t>(left < tiling_->baseM ? left : tiling_->baseM);
            auto rstd = rstdBuf_.Get<float>();
            for (uint32_t row = 0; row < batch_; ++row) {
                SumSquares(rstd, row);
            }
            if constexpr (SPLIT_N) {
                Exchange<true>(rstd);
            }
            FinishRstd(rstd);
            SetOverflowMode<T_Y>(0);
            auto scales = scaleQueue_.AllocTensor<float>();
            Duplicate(scales, 0.0f, NUM_TWO * B32_BLOCK_NUM);
            PipeBarrier<PIPE_V>();
            RunTiles<true, true>(0, cached_, rstd, scales);
            RunTiles<true, false>(cached_, tiles_, rstd, scales);
            if constexpr (SPLIT_N) {
                Exchange<false>(scales);
            }
            auto second = scales[B32_BLOCK_NUM];
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < batch_; ++row) {
                ComputeScale<T_Y>(scales, row);
                if (dual_) {
                    ComputeScale<T_Y>(second, row);
                }
            }
            PipeBarrier<PIPE_V>();
            QuantizeCached(scales);
            RunTiles<false, true>(cached_, tiles_, rstd, scales);
            SetOverflowMode<T_Y>(originalMode);
            scaleQueue_.EnQue(scales);
            scales = scaleQueue_.DeQue<float>();
            if (rank_ == 0) {
                RmsNorm::DataCopyImpl<float>(scale1Gm_[row_], scales, 1, batch_);
                if (dual_) {
                    RmsNorm::DataCopyImpl<float>(scale2Gm_[row_], scales[B32_BLOCK_NUM], 1, batch_);
                }
            }
            scaleQueue_.FreeTensor(scales);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        const uint32_t depth = tiling_->powerLoop == 1 ? 1 : DOUBLE_BUFFER;
        const uint32_t weights = 1 + beta_ + smooth1_ + smooth2_;
        const uint32_t outputs = 1 + dual_;
        const uint32_t xBytes = tile_ * sizeof(T_X);
        auxBytes_ = xBytes + Y3_MODE * tile_ * sizeof(float) + Y4_MODE * xBytes;
        const uint32_t extraBytes = cached_ == tiles_ ? 0 : outputs * tile_ * sizeof(Y);
        pipe_->InitBuffer(xQueue_, depth, NUM_TWO * xBytes);
        pipe_->InitBuffer(weightQueue_, depth, weights * xBytes);
        pipe_->InitBuffer(outQueue_, depth, auxBytes_ + extraBytes);
        pipe_->InitBuffer(valuesBuf_, cached_ * tiling_->baseM * tile_ * sizeof(float));
        pipe_->InitBuffer(scaleQueue_, 1, NUM_TWO * BLOCK_SIZE);
        pipe_->InitBuffer(rstdBuf_, BLOCK_SIZE);
        pipe_->InitBuffer(treeBuf_, CACHE_LEVELS * sizeof(float));
        pipe_->InitBuffer(workBuf_, V_LENGTH * sizeof(float));
        if constexpr (SPLIT_N) {
            pipe_->InitBuffer(partOut_, 1, SLOT_BYTES);
            pipe_->InitBuffer(partIn_, 1, group_ * SLOT_BYTES);
        }
    }

    __aicore__ inline uint32_t Count(uint64_t tile) const
    {
        return tile + 1 == tiles_ ? static_cast<uint32_t>(cols_ - tile * tile_) : tile_;
    }

    __aicore__ inline uint64_t Offset(uint64_t tile, uint32_t row) const
    {
        return (row_ + row) * n_ + startCol_ + tile * tile_;
    }

    __aicore__ inline uint32_t CacheOffset(uint32_t tile, uint32_t row) const { return (tile * batch_ + row) * tile_; }

    __aicore__ inline void CopyX(uint64_t tile, uint32_t row)
    {
        const uint64_t offset = Offset(tile, row);
        const uint32_t count = Count(tile);
        auto x = xQueue_.AllocTensor<T_X>();
        constexpr uint32_t block = BLOCK_SIZE / sizeof(T_X);
        const uint8_t pad = static_cast<uint8_t>((block - count % block) % block);
        DataCopyPadExtParams<T_X> padding{true, 0, pad, static_cast<T_X>(0)};
        RmsNorm::DataCopyImpl<T_X>(x, x1Gm_[offset], 1, count, 0, 0, padding);
        RmsNorm::DataCopyImpl<T_X>(x[tile_], x2Gm_[offset], 1, count, 0, 0, padding);
        xQueue_.EnQue(x);
    }

    __aicore__ inline void CopyWeights(uint64_t tile, bool smoothOnly = false)
    {
        const uint64_t col = startCol_ + static_cast<uint64_t>(tile) * tile_;
        const uint32_t count = Count(tile);
        auto weights = weightQueue_.AllocTensor<T_X>();
        if (!smoothOnly) {
            RmsNorm::DataCopyImpl<T_X>(weights, gammaGm_[col], 1, count);
            if (beta_) {
                RmsNorm::DataCopyImpl<T_X>(weights[tile_], betaGm_[col], 1, count);
            }
        }
        uint32_t pos = (1 + beta_) * tile_;
        if (smooth1_) {
            RmsNorm::DataCopyImpl<T_X>(weights[pos], smooth1Gm_[col], 1, count);
            pos += tile_;
        }
        if (smooth2_) {
            RmsNorm::DataCopyImpl<T_X>(weights[pos], smooth2Gm_[col], 1, count);
        }
        weightQueue_.EnQue(weights);
    }

    // A zero prefix makes the last carry the root even for a non-power-of-two tile count.
    __aicore__ inline void SumSquares(LocalTensor<float>& sums, uint32_t row)
    {
        auto tree = treeBuf_.Get<float>();
        auto work = workBuf_.Get<float>();
        auto* treePtr = (__ubuf__ float*)tree.GetPhyAddr();
        auto* sumPtr = (__ubuf__ float*)sums.GetPhyAddr() + row;
        const uint64_t prefix = tiling_->powerLoop - tiles_;
        if (prefix != 0 && tiles_ > 1) {
            Duplicate(tree, 0.0f, CACHE_LEVELS);
            PipeBarrier<PIPE_V>();
        }
        CopyX(0, row);
        for (uint64_t tile = 0; tile < tiles_; ++tile) {
            if (tile + 1 < tiles_) {
                CopyX(tile + 1, row);
            }
            auto x1 = xQueue_.DeQue<T_X>();
            auto x2 = x1[tile_];
            const uint32_t count = Count(tile);
            const uint32_t aligned = (count + REDUCE_ALIGN - 1) / REDUCE_ALIGN * REDUCE_ALIGN;
            // DMA zeros the last partial UB block. Complete the 128-element repeat.
            constexpr uint32_t block = BLOCK_SIZE / sizeof(T_X);
            const uint32_t padded = (count + block - 1) / block * block;
            if (aligned > padded) {
                Duplicate(x1[padded], static_cast<T_X>(0), aligned - padded);
                Duplicate(x2[padded], static_cast<T_X>(0), aligned - padded);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t power = aligned == tile_ ?
                                       tiling_->powerSplit :
                                       (1U
                                        << (CACHE_LEVELS - 1 - ScalarCountLeadingZero(static_cast<uint64_t>(aligned))));
            const uint64_t index = prefix + tile;
            const bool leaf = tiles_ > 1 && (index & 1) == 0;
            auto part = leaf ? tree : sums;
            const uint32_t dstRow = leaf ? 0 : row;
            if (tile < cached_) {
                auto values = valuesBuf_.Get<float>()[CacheOffset(static_cast<uint32_t>(tile), row)];
                NormCommon::ReduceSumRstd<T_X, false, true, false>(part, x1, values, x1, x2, work, dstRow, aligned,
                                                                   power);
            } else {
                NormCommon::ReduceSumRstd<T_X, false, false, false>(part, x1, work, x1, x2, work, dstRow, aligned,
                                                                    power);
            }
            xQueue_.FreeTensor(x1);
            if (leaf || tiles_ == 1) {
                continue;
            }
            const uint16_t level = static_cast<uint16_t>(ScalarGetCountOfValue<1>(index ^ (index + 1)) - 1);
            auto* dst = tile + 1 == tiles_ ? sumPtr : treePtr + level;
            __VEC_SCOPE__
            {
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                RegTensor<float> sum, prev;
                MaskReg one = CreateMask<float, MaskPattern::VL1>();
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, sumPtr);
                for (uint16_t j = 0; j < level; ++j) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(prev, treePtr + j);
                    Add(sum, sum, prev, one);
                }
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, sum, one);
            }
        }
    }

    __aicore__ inline void FinishRstd(LocalTensor<float>& sums)
    {
        auto* ptr = (__ubuf__ float*)sums.GetPhyAddr();
        const float avg = tiling_->avgFactor;
        const float eps = tiling_->epsilon;
        const uint16_t rows = batch_;
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RegTensor<float> sum, unit;
            MaskReg one = CreateMask<float, MaskPattern::VL1>();
            Duplicate(unit, 1.0f, one);
            for (uint16_t row = 0; row < rows; ++row) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, ptr + row);
                Muls(sum, sum, avg, one);
                Adds(sum, sum, eps, one);
                Sqrt(sum, sum, one);
                Div(sum, unit, sum, one);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ptr + row, sum, one);
            }
        }
    }

    // Two disjoint arrays of cache lines, one for sums and one for paired maxima.
    // All cores execute both barriers exactly once. Only MTE accesses the GM payload.
    template <bool SUM>
    __aicore__ inline void Exchange(LocalTensor<float>& stats)
    {
        auto out = partOut_.AllocTensor<float>();
        auto* src = (__ubuf__ float*)stats.GetPhyAddr();
        auto* dst = (__ubuf__ float*)out.GetPhyAddr();
        uint32_t width = SLOT_FLOATS;
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RegTensor<float> a, b;
            MaskReg line = UpdateMask<float>(width);
            MaskReg one = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(a, src);
            if constexpr (SUM) {
                StoreAlign(dst, a, line);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(b, src + B32_BLOCK_NUM);
                Select(b, a, b, one);
                StoreAlign(dst, b, line);
            }
        }
        partOut_.EnQue(out);
        out = partOut_.DeQue<float>();
        const uint64_t phase = SUM ? 0 : static_cast<uint64_t>(GetBlockNum());
        const uint64_t offset = static_cast<uint64_t>(phase + GetBlockIdx()) * SLOT_FLOATS;
        DataCopy(partialGm_[offset], out, SLOT_FLOATS);
        SyncAll<true, SPLIT_SYNC>();
        partOut_.FreeTensor(out);
        auto in = partIn_.AllocTensor<float>();
        DataCopy(in, partialGm_[(phase + startRow_ * group_) * SLOT_FLOATS], group_ * SLOT_FLOATS);
        partIn_.EnQue(in);
        in = partIn_.DeQue<float>();
        MergePartials<SUM>(stats, in);
        partIn_.FreeTensor(in);
    }

    template <bool SUM>
    __aicore__ inline void MergePartials(LocalTensor<float>& stats, LocalTensor<float>& in)
    {
        auto* src = (__ubuf__ float*)in.GetPhyAddr();
        auto* dst = (__ubuf__ float*)stats.GetPhyAddr();
        auto* tmp = (__ubuf__ float*)workBuf_.Get<float>().GetPhyAddr();
        const uint16_t cores = group_;
        uint32_t count = group_;
        __VEC_SCOPE__
        {
            RegTensor<float> a, b, max1, max2;
            MaskReg one = CreateMask<float, MaskPattern::VL1>();
            if constexpr (SUM) {
                for (uint16_t i = 0; i < cores; ++i) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(a, src + i * SLOT_FLOATS);
                    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + i, a, one);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                MaskReg valid = UpdateMask<float>(count);
                LoadAlign(a, tmp);
                ReduceSum(b, a, valid);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, b, one);
            } else {
                Duplicate(max1, 0.0f, one);
                Duplicate(max2, 0.0f, one);
                for (uint16_t i = 0; i < cores; ++i) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(a, src + i * SLOT_FLOATS);
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(b, src + i * SLOT_FLOATS + 1);
                    // Vector Max propagates NaN just like the intra-tile reduction.
                    Max(max1, max1, a, one);
                    Max(max2, max2, b, one);
                }
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, max1, one);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + B32_BLOCK_NUM, max2, one);
            }
        }
    }

    // Weights are common to all rows of this tile. Keep one following tile in flight.
    template <bool REDUCE, bool WRITE>
    __aicore__ inline void RunTiles(uint64_t begin, uint64_t end, LocalTensor<float>& rstd, LocalTensor<float>& scales)
    {
        if (begin == end) {
            return;
        }
        constexpr bool CACHED = REDUCE && WRITE;
        CopyWeights(begin);
        if constexpr (!CACHED) {
            CopyX(begin, 0);
        }
        for (uint64_t tile = begin; tile < end; ++tile) {
            if (tile + 1 < end) {
                CopyWeights(tile + 1);
            }
            auto weights = weightQueue_.DeQue<T_X>();
            for (uint32_t row = 0; row < batch_; ++row) {
                LocalTensor<T_X> inputs;
                LocalTensor<float> values;
                if constexpr (CACHED) {
                    values = valuesBuf_.Get<float>()[CacheOffset(static_cast<uint32_t>(tile), row)];
                } else {
                    if (row + 1 < batch_) {
                        CopyX(tile, row + 1);
                    } else if (tile + 1 < end) {
                        CopyX(tile + 1, 0);
                    }
                    inputs = xQueue_.DeQue<T_X>();
                }
                LocalTensor<uint8_t> aux;
                if constexpr (WRITE) {
                    aux = outQueue_.AllocTensor<uint8_t>();
                }
                TileData data{inputs, weights, aux, values, rstd, scales, row, Count(tile)};
                if (beta_) {
                    Dispatch<REDUCE, WRITE, true>(data);
                } else {
                    Dispatch<REDUCE, WRITE, false>(data);
                }
                if constexpr (!CACHED) {
                    xQueue_.FreeTensor(inputs);
                }
                if constexpr (WRITE) {
                    CopyAux<!REDUCE>(aux, Offset(tile, row), data.count);
                }
            }
            if (tiles_ == 1 && dual_ && (smooth1_ || smooth2_)) {
                residentWeights_ = weights;
            } else {
                weightQueue_.FreeTensor(weights);
            }
        }
    }

    struct TileData {
        LocalTensor<T_X> x;
        LocalTensor<T_X> weights;
        LocalTensor<uint8_t> aux;
        LocalTensor<float> values;
        LocalTensor<float> rstd;
        LocalTensor<float> scales;
        uint32_t row;
        uint32_t count;
    };

    template <bool REDUCE, bool WRITE, bool BETA>
    __aicore__ inline void Dispatch(TileData& data)
    {
        if (!dual_) {
            if (smooth1_) {
                Normalize<REDUCE, WRITE, BETA, false, true, false>(data);
            } else {
                Normalize<REDUCE, WRITE, BETA, false, false, false>(data);
            }
        } else if (smooth1_ && smooth2_) {
            Normalize<REDUCE, WRITE, BETA, true, true, true>(data);
        } else if (smooth1_) {
            Normalize<REDUCE, WRITE, BETA, true, true, false>(data);
        } else if (smooth2_) {
            Normalize<REDUCE, WRITE, BETA, true, false, true>(data);
        } else {
            Normalize<REDUCE, WRITE, BETA, true, false, false>(data);
        }
    }

    template <bool REDUCE, bool WRITE, bool BETA, bool DUAL, bool SMOOTH1, bool SMOOTH2>
    __aicore__ inline void Normalize(TileData& data)
    {
        constexpr bool CACHED = REDUCE && WRITE;
        __ubuf__ T_X* x1 = nullptr;
        __ubuf__ T_X* x2 = nullptr;
        __ubuf__ float* values = nullptr;
        if constexpr (CACHED) {
            values = (__ubuf__ float*)data.values.GetPhyAddr();
        } else {
            x1 = (__ubuf__ T_X*)data.x.GetPhyAddr();
            x2 = x1 + tile_;
        }
        auto* gamma = (__ubuf__ T_X*)data.weights.GetPhyAddr();
        auto* beta = gamma + tile_;
        auto* smooth1 = gamma + (1 + BETA) * tile_;
        auto* smooth2 = gamma + (1 + BETA + SMOOTH1) * tile_;
        auto* rstd = (__ubuf__ float*)data.rstd.GetPhyAddr() + data.row;
        auto* scale = (__ubuf__ float*)data.scales.GetPhyAddr() + data.row;
        __ubuf__ T_X* xOut = nullptr;
        __ubuf__ float* y3 = nullptr;
        __ubuf__ T_X* y4 = nullptr;
        __ubuf__ Y* quant = nullptr;
        if constexpr (WRITE) {
            xOut = (__ubuf__ T_X*)data.aux.GetPhyAddr();
            y3 = (__ubuf__ float*)(xOut + tile_);
            y4 = (__ubuf__ T_X*)(y3 + Y3_MODE * tile_);
            if constexpr (!REDUCE) {
                quant = (__ubuf__ Y*)data.aux[auxBytes_].GetPhyAddr();
            }
        }
        const uint32_t stride = tile_;
        uint32_t remaining = data.count;
        const uint16_t repeats = (remaining + V_LENGTH - 1) / V_LENGTH;
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            RegTensor<float> input1, input2, norm, inv, weight, first, second, scale1, scale2;
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg one = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inv, rstd);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, scale);
            if constexpr (DUAL) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(scale2, scale + B32_BLOCK_NUM);
            }
            for (uint16_t i = 0; i < repeats; ++i) {
                const uint32_t offset = static_cast<uint32_t>(i) * V_LENGTH;
                MaskReg mask = UpdateMask<float>(remaining);
                if constexpr (CACHED) {
                    LoadAlign(norm, values + offset);
                } else {
                    NormCommon::LoadCastRegVF(input1, x1, i, mask);
                    NormCommon::LoadCastRegVF(input2, x2, i, mask);
                    Add(norm, input1, input2, mask);
                }
                if constexpr (WRITE) {
                    StoreRegForDtype<T_X>(xOut, norm, mask, offset);
                }
                NormCommon::LoadCastRegVF(weight, gamma, i, mask);
                Mul(norm, norm, inv, mask);
                // Keep the rounded fp32 gamma product before beta, including when y3/y4 are absent.
                Mul(norm, norm, weight, mask);
                if constexpr (WRITE && Y3_MODE) {
                    StoreRegForDtype<float>(y3, norm, mask, offset);
                }
                if constexpr (WRITE && Y4_MODE) {
                    StoreRegForDtype<T_X>(y4, norm, mask, offset);
                }
                if constexpr (BETA) {
                    NormCommon::LoadCastRegVF(weight, beta, i, mask);
                    Add(norm, norm, weight, mask);
                }
                if constexpr (SMOOTH1) {
                    NormCommon::LoadCastRegVF(weight, smooth1, i, mask);
                    Mul(first, norm, weight, mask);
                } else {
                    first = norm;
                }
                if constexpr (CACHED) {
                    if constexpr (DUAL) {
                        StoreAlign(values + offset, norm, mask);
                    } else {
                        StoreAlign(values + offset, first, mask);
                    }
                }
                if constexpr (REDUCE) {
                    Abs(first, first, mask);
                    Max(scale1, scale1, first, full);
                } else {
                    StoreQuantizedVF<T_Y>(quant, first, scale1, mask, offset);
                }
                if constexpr (DUAL) {
                    if constexpr (SMOOTH2) {
                        NormCommon::LoadCastRegVF(weight, smooth2, i, mask);
                        Mul(second, norm, weight, mask);
                    } else {
                        second = norm;
                    }
                    if constexpr (REDUCE) {
                        Abs(second, second, mask);
                        Max(scale2, scale2, second, full);
                    } else {
                        StoreQuantizedVF<T_Y>(quant + stride, second, scale2, mask, offset);
                    }
                }
            }
            if constexpr (REDUCE) {
                Reduce<AscendC::Reg::ReduceType::MAX>(scale1, scale1, full);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scale, scale1, one);
                if constexpr (DUAL) {
                    Reduce<AscendC::Reg::ReduceType::MAX>(scale2, scale2, full);
                    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scale + B32_BLOCK_NUM, scale2, one);
                }
            }
        }
    }

    template <bool WITH_QUANT>
    __aicore__ inline void CopyAux(LocalTensor<uint8_t>& aux, uint64_t offset, uint32_t count)
    {
        outQueue_.EnQue(aux);
        aux = outQueue_.DeQue<uint8_t>();
        RmsNorm::DataCopyImpl<T_X>(xGm_[offset], aux.ReinterpretCast<T_X>(), 1, count);
        uint32_t pos = tile_ * sizeof(T_X);
        if constexpr (Y3_MODE) {
            RmsNorm::DataCopyImpl<float>(y3Gm_[offset], aux[pos].ReinterpretCast<float>(), 1, count);
            pos += tile_ * sizeof(float);
        }
        if constexpr (Y4_MODE) {
            RmsNorm::DataCopyImpl<T_X>(y4Gm_[offset], aux[pos].ReinterpretCast<T_X>(), 1, count);
        }
        if constexpr (WITH_QUANT) {
            auto quant = aux[auxBytes_].ReinterpretCast<Y>();
            CopyQuant(quant, offset, count);
        }
        outQueue_.FreeTensor(aux);
    }

    __aicore__ inline void CopyQuant(LocalTensor<Y>& quant, uint64_t offset, uint32_t count)
    {
        if constexpr (IsSameType<T_Y, int4b_t>::value) {
            offset /= NUM_TWO;
            count /= NUM_TWO;
        }
        YCopyOutImpl<Y>(y1Gm_[offset], quant, 1, count);
        if (dual_) {
            YCopyOutImpl<Y>(y2Gm_[offset], quant[tile_], 1, count);
        }
    }

    __aicore__ inline void QuantizeCached(LocalTensor<float>& scales)
    {
        const bool needSmooth = dual_ && (smooth1_ || smooth2_);
        if (needSmooth && tiles_ > 1) {
            CopyWeights(0, true);
        }
        for (uint32_t tile = 0; tile < cached_; ++tile) {
            LocalTensor<T_X> weights;
            if (needSmooth) {
                if (tile + 1 < cached_) {
                    CopyWeights(tile + 1, true);
                }
                weights = tiles_ == 1 ? residentWeights_ : weightQueue_.DeQue<T_X>();
            }
            const uint32_t count = Count(tile);
            for (uint32_t row = 0; row < batch_; ++row) {
                auto quant = outQueue_.AllocTensor<Y>();
                auto values = valuesBuf_.Get<float>()[CacheOffset(tile, row)];
                if (!dual_) {
                    ComputeY<T_Y>(quant, scales, values, row, count);
                } else if (smooth1_ && smooth2_) {
                    QuantizeDual<true, true>(quant, scales, values, weights, row, count);
                } else if (smooth1_) {
                    QuantizeDual<true, false>(quant, scales, values, weights, row, count);
                } else if (smooth2_) {
                    QuantizeDual<false, true>(quant, scales, values, weights, row, count);
                } else {
                    QuantizeDual<false, false>(quant, scales, values, weights, row, count);
                }
                outQueue_.EnQue(quant);
                quant = outQueue_.DeQue<Y>();
                CopyQuant(quant, Offset(tile, row), count);
                outQueue_.FreeTensor(quant);
            }
            if (needSmooth) {
                weightQueue_.FreeTensor(weights);
            }
        }
    }

    template <bool SMOOTH1, bool SMOOTH2>
    __aicore__ inline void QuantizeDual(LocalTensor<Y>& quant, LocalTensor<float>& scales, LocalTensor<float>& values,
                                        LocalTensor<T_X>& weights, uint32_t row, uint32_t count)
    {
        auto* dst = (__ubuf__ Y*)quant.GetPhyAddr();
        auto* src = (__ubuf__ float*)values.GetPhyAddr();
        auto* scale = (__ubuf__ float*)scales.GetPhyAddr() + row;
        __ubuf__ T_X* smooth = nullptr;
        if constexpr (SMOOTH1 || SMOOTH2) {
            smooth = (__ubuf__ T_X*)weights.GetPhyAddr() + (1 + beta_) * tile_;
        }
        const uint32_t stride = tile_;
        const uint16_t repeats = (count + V_LENGTH - 1) / V_LENGTH;
        __VEC_SCOPE__
        {
            RegTensor<float> norm, first, second, weight, scale1, scale2;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, scale);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale2, scale + B32_BLOCK_NUM);
            for (uint16_t idx = 0; idx < repeats; ++idx) {
                const uint32_t offset = static_cast<uint32_t>(idx) * V_LENGTH;
                MaskReg mask = UpdateMask<float>(count);
                LoadAlign(norm, src + offset);
                if constexpr (SMOOTH1) {
                    NormCommon::LoadCastRegVF(weight, smooth, idx, mask);
                    Mul(first, norm, weight, mask);
                } else {
                    first = norm;
                }
                if constexpr (SMOOTH2) {
                    NormCommon::LoadCastRegVF(weight, smooth + SMOOTH1 * stride, idx, mask);
                    Mul(second, norm, weight, mask);
                } else {
                    second = norm;
                }
                StoreQuantizedVF<T_Y>(dst, first, scale1, mask, offset);
                StoreQuantizedVF<T_Y>(dst + stride, second, scale2, mask, offset);
            }
        }
    }

    TPipe* pipe_;
    const AddRmsNormDynamicQuantRegbaseTilingData* tiling_;
    GlobalTensor<T_X> x1Gm_, x2Gm_, xGm_, gammaGm_, betaGm_, smooth1Gm_, smooth2Gm_, y4Gm_;
    GlobalTensor<Y> y1Gm_, y2Gm_;
    GlobalTensor<float> scale1Gm_, scale2Gm_, y3Gm_, partialGm_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xQueue_, weightQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueue_;
    TQue<QuePosition::VECOUT, 1> scaleQueue_, partOut_;
    TQue<QuePosition::VECIN, 1> partIn_;
    TBuf<TPosition::VECCALC> valuesBuf_, treeBuf_, workBuf_, rstdBuf_;
    LocalTensor<T_X> residentWeights_;
    uint64_t n_, startRow_, rows_, row_, cols_, tiles_;
    uint64_t startCol_{0};
    uint32_t group_{1};
    uint32_t rank_{0};
    uint32_t tile_, batch_, cached_, auxBytes_;
    bool beta_, smooth1_, smooth2_, dual_;
};
} // namespace AddRmsNormDynamicQuant
#endif // ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPLIT_REDUCE_H_
