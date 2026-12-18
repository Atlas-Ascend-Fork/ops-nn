/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {
// 量化基本块固定为 32*32
constexpr int64_t kBlockSize = 32;
// 输出末尾追加的长度 2 的 scale 对齐维
constexpr int64_t kMxScaleAlign = 2;
// FLOAT4_E2M1 / FLOAT4_E1M2 每字节打包 2 个元素
constexpr int64_t kFp4PackFactor = 2;
// x 仅支持 2 维或 3 维，与 tiling 校验保持一致
constexpr int64_t kMinInputDim = 2;
constexpr int64_t kMaxInputDim = 3;
// torch_npu 的 dtype 枚举值 = aclDataType + 256
constexpr int64_t kDstTypeOffset = 256;
constexpr int64_t kDstE5M2 = 291;
constexpr int64_t kDstE4M3FN = 292;
constexpr int64_t kDstE2M1 = 296;
constexpr int64_t kDstE1M2 = 297;
// scale 计算算法：0-OCP，1-cuBLAS ceil，2-DynamicDtypeRange
constexpr int64_t kScaleAlgCeil = 1;
constexpr int64_t kScaleAlgDynamic = 2;
// dst_type_max 仅在 scale_alg=2 时生效，支持 0.0 或 [6.0, 12.0]
constexpr double kDstTypeMaxMin = 6.0;
constexpr double kDstTypeMaxMax = 12.0;

inline int64_t CeilDiv(int64_t value, int64_t factor) { return (value + factor - 1) / factor; }

inline bool IsFp4DstType(int64_t dstType) { return dstType == kDstE2M1 || dstType == kDstE1M2; }

inline void CheckInputs(const at::Tensor& x, const std::string& roundMode, int64_t dstType, int64_t scaleAlg,
                        double dstTypeMax, const c10::optional<double>& maxLowBound)
{
    TORCH_CHECK(x.defined(), "x must be defined");
    TORCH_CHECK(x.numel() > 0, "x must not be an empty tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on NPU device");
    TORCH_CHECK(x.dim() == kMinInputDim || x.dim() == kMaxInputDim, "x must be 2 or 3-dimensional, but got ", x.dim());
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "x dtype must be float16, bfloat16 or float32, but got ", x.scalar_type());
    TORCH_CHECK(dstType == kDstE5M2 || dstType == kDstE4M3FN || dstType == kDstE2M1 || dstType == kDstE1M2,
                "dst_type must be 291/292/296/297, but got ", dstType);
    TORCH_CHECK(roundMode == "rint" || roundMode == "round" || roundMode == "floor",
                "round_mode must be 'rint', 'round' or 'floor', but got ", roundMode);
    if (!IsFp4DstType(dstType)) {
        TORCH_CHECK(roundMode == "rint", "round_mode only supports 'rint' when dst_type is FP8, but got ", roundMode);
    }
    if (IsFp4DstType(dstType)) {
        TORCH_CHECK(x.size(x.dim() - 1) % kFp4PackFactor == 0,
                    "x last dim must be even when dst_type is FLOAT4, but got ", x.size(x.dim() - 1));
    }
    TORCH_CHECK(scaleAlg >= 0 && scaleAlg <= kScaleAlgDynamic, "scale_alg must be 0, 1 or 2, but got ", scaleAlg);
    if (scaleAlg == kScaleAlgCeil) {
        TORCH_CHECK(dstType == kDstE5M2 || dstType == kDstE4M3FN,
                    "dst_type must be FLOAT8_E5M2 or FLOAT8_E4M3FN when scale_alg=1, but got ", dstType);
    }
    if (scaleAlg == kScaleAlgDynamic) {
        TORCH_CHECK(dstType == kDstE2M1, "dst_type must be FLOAT4_E2M1 when scale_alg=2, but got ", dstType);
        TORCH_CHECK(dstTypeMax == 0.0 ||
                        (std::isfinite(dstTypeMax) && dstTypeMax >= kDstTypeMaxMin && dstTypeMax <= kDstTypeMaxMax),
                    "dst_type_max must be 0.0 or within [", kDstTypeMaxMin, ", ", kDstTypeMaxMax,
                    "] when scale_alg=2, but got ", dstTypeMax);
    } else {
        TORCH_CHECK(dstTypeMax == 0.0, "dst_type_max must be 0.0 when scale_alg is not 2, but got ", dstTypeMax);
    }
    // max_low_bound：仅 V2 接口支持，且只对 scale_alg=1 生效
    if (maxLowBound.has_value()) {
        TORCH_CHECK(std::isfinite(*maxLowBound), "max_low_bound must be a finite number, but got ", *maxLowBound);
        TORCH_CHECK(*maxLowBound >= 0.0, "max_low_bound must be non-negative, but got ", *maxLowBound);
        TORCH_CHECK(scaleAlg == kScaleAlgCeil, "max_low_bound is only supported when scale_alg is 1, but got ",
                    scaleAlg);
    }
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> dynamic_block_mx_quant(const at::Tensor& x, const std::string& roundMode,
                                                                      int64_t dstType, int64_t scaleAlg,
                                                                      double dstTypeMax,
                                                                      const c10::optional<double>& maxLowBound)
{
    CheckInputs(x, roundMode, dstType, scaleAlg, dstTypeMax, maxLowBound);

    const int64_t rank = x.dim();
    const int64_t lastDim = x.size(rank - 1);
    const int64_t penultDim = x.size(rank - 2);
    const bool isFp4 = IsFp4DstType(dstType);
    const aclDataType aclDstType = static_cast<aclDataType>(dstType - kDstTypeOffset);

    // y：FLOAT4 输出以 uint8 承载（每字节 2 个元素），FP8 输出与 x 同 shape
    auto yShape = op_infer::array_to_small_vector(x.sizes());
    if (isFp4) {
        yShape[rank - 1] = lastDim / kFp4PackFactor;
    }
    at::Tensor y;
    if (isFp4) {
        y = at::empty(yShape, x.options().dtype(at::kByte));
    } else {
        y = at::empty(yShape, x.options().dtype(dstType == kDstE5M2 ? at::kFloat8_e5m2 : at::kFloat8_e4m3fn));
    }

    // scale1：-1 轴每 32 元素块一个 E8M0，成对存放（末维 2）
    auto scale1Shape = op_infer::array_to_small_vector(x.sizes());
    scale1Shape[rank - 1] = (CeilDiv(lastDim, kBlockSize) + kMxScaleAlign - 1) / kMxScaleAlign;
    scale1Shape.push_back(kMxScaleAlign);
    // scale2：-2 轴每 32 元素块一个 E8M0，成对存放（末维 2）
    auto scale2Shape = op_infer::array_to_small_vector(x.sizes());
    scale2Shape[rank - 2] = (CeilDiv(penultDim, kBlockSize) + kMxScaleAlign - 1) / kMxScaleAlign;
    scale2Shape.push_back(kMxScaleAlign);

    at::Tensor scale1 = at::empty(scale1Shape, x.options().dtype(at::ScalarType::Float8_e8m0fnu));
    at::Tensor scale2 = at::empty(scale2Shape, x.options().dtype(at::ScalarType::Float8_e8m0fnu));

    // FLOAT4 的 y 沿最后一维打包，显式声明 packedDim 以便还原逻辑元素数
    TensorWrapper yWrapper{y, aclDstType, isFp4 ? y.dim() - 1 : -1};
    if (maxLowBound.has_value()) {
        // 传入 max_low_bound 时走 V2 接口
        ACLNN_CMD(aclnnDynamicBlockMxQuantV2, x, roundMode, aclDstType, scaleAlg, dstTypeMax, *maxLowBound, yWrapper,
                  scale1, scale2);
    } else {
        // 未传 max_low_bound 时走 V1 接口，兼容旧版 CANN
        ACLNN_CMD(aclnnDynamicBlockMxQuant, x, roundMode, aclDstType, scaleAlg, dstTypeMax, yWrapper, scale1, scale2);
    }

    return std::make_tuple(std::move(y), std::move(scale1), std::move(scale2));
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("dynamic_block_mx_quant", &cann_ops_nn::quant::dynamic_block_mx_quant, "DynamicBlockMxQuant on NPU");
}
