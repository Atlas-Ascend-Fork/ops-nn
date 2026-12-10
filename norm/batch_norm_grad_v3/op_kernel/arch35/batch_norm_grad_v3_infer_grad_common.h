/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_v3_infer_grad_common.h
 * \brief Helpers shared by the inference parameter-gradient kernels.
 */

#ifndef BATCH_NORM_GRAD_V3_INFER_GRAD_COMMON_H_
#define BATCH_NORM_GRAD_V3_INFER_GRAD_COMMON_H_

#include "batch_norm_grad_v3_common.h"

namespace BatchNormGradV3 {
// AscendC and BatchNormGradV3 both declare names such as TWO or CeilDiv. The training kernels are members
// of BatchNormGradV3 and see its declarations first; the inference copies live in their own namespaces and
// only reach BatchNormGradV3 through a using-directive, which makes those names ambiguous. Importing the
// BatchNormGradV3 declarations explicitly restores the training lookup.
#define BNG_V3_INFER_GRAD_COMMON_USINGS             \
    using BatchNormGradV3::CeilDiv;                 \
    using BatchNormGradV3::CopyIn;                  \
    using BatchNormGradV3::CopyInGammaVarCommon;    \
    using BatchNormGradV3::CopyInNormParam;         \
    using BatchNormGradV3::CopyOut;                 \
    using BatchNormGradV3::CopyOutNormParam;        \
    using BatchNormGradV3::FOUR;                    \
    using BatchNormGradV3::GetCacheID;              \
    using BatchNormGradV3::LoadOneElement;          \
    using BatchNormGradV3::LoadOneTensor;           \
    using BatchNormGradV3::LoadTwoTensorSum;        \
    using BatchNormGradV3::MERGED_QUE_NODE_NUM;     \
    using BatchNormGradV3::ONE_BLK_SIZE;            \
    using BatchNormGradV3::ONE;                     \
    using BatchNormGradV3::OUTPUT_MASK_ALL;         \
    using BatchNormGradV3::OUTPUT_MASK_DBETA;       \
    using BatchNormGradV3::OUTPUT_MASK_DGAMMA;      \
    using BatchNormGradV3::OUTPUT_MASK_DX;          \
    using BatchNormGradV3::OUTPUT_MASK_NONE;        \
    using BatchNormGradV3::PackedBroadcastChannels; \
    using BatchNormGradV3::PackedCopyChannel;       \
    using BatchNormGradV3::PackedCopyInput;         \
    using BatchNormGradV3::PackedCopyOutput;        \
    using BatchNormGradV3::PackedFoldChannels;      \
    using BatchNormGradV3::RoundUpOneBlock;         \
    using BatchNormGradV3::RoundUpTwoBlock;         \
    using BatchNormGradV3::StoreOneElement;         \
    using BatchNormGradV3::StoreOneTensor;          \
    using BatchNormGradV3::THREE;                   \
    using BatchNormGradV3::TWO_BLK_SIZE;            \
    using BatchNormGradV3::TWO;                     \
    using BatchNormGradV3::VECTOR_LENGTH;           \
    using BatchNormGradV3::VL_FP32;
// The inference kernels keep the FP32 queue buffers of the training kernels. Running statistics are
// copied compactly into the first n*sizeof(T) bytes and converted in place afterwards.
template <typename T>
__aicore__ inline void CopyRunningStat(const LocalTensor<float>& dst, const GlobalTensor<T>& src, int64_t offset,
                                       uint64_t n)
{
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = n * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad<T, PaddingMode::Compact>(dst.template ReinterpretCast<T>(), src[offset], copyParams, padParams);
}

// Convert from the last vector to the first one so a write never covers data that is still to be read.
// TO_RSTD additionally turns the variance into rsqrt(var + eps).
template <typename T, bool TO_RSTD>
__aicore__ inline void ConvertRunningStatInPlace(const LocalTensor<float>& local, uint32_t n, float eps)
{
    if constexpr (IsSameType<T, float>::value && !TO_RSTD) {
        return;
    }
    __ubuf__ T* src = reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr());
    __ubuf__ float* dst = reinterpret_cast<__ubuf__ float*>(local.GetPhyAddr());
    uint16_t vectors = static_cast<uint16_t>((n + VL_FP32 - 1) / VL_FP32);
    __VEC_SCOPE__
    {
        for (uint16_t k = 0; k < vectors; ++k) {
            uint16_t i = vectors - 1 - k;
            uint32_t remain = n - static_cast<uint32_t>(i) * VL_FP32;
            uint32_t valid = remain < VL_FP32 ? remain : VL_FP32;
            Reg::MaskReg mask = Reg::UpdateMask<float>(valid);
            uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;
            Reg::RegTensor<float> value;
            LoadOneTensor<T>(src, value, mask, offset);
            if constexpr (TO_RSTD) {
                Reg::RegTensor<float> rstd;
                NormCommon::ComputeRstdNewtonRaphsonReg(value, rstd, mask, eps);
                StoreOneTensor<float>(dst, rstd, mask, offset);
            } else {
                StoreOneTensor<float>(dst, value, mask, offset);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

template <typename M>
__aicore__ inline void ConvertRunningMean(const LocalTensor<float>& mean, uint32_t n)
{
    ConvertRunningStatInPlace<M, false>(mean, n, 0.0f);
}

template <typename V>
__aicore__ inline void ConvertRunningVarToRstd(const LocalTensor<float>& rstd, uint32_t n, float eps)
{
    ConvertRunningStatInPlace<V, true>(rstd, n, eps);
}
} // namespace BatchNormGradV3
#endif // BATCH_NORM_GRAD_V3_INFER_GRAD_COMMON_H_
