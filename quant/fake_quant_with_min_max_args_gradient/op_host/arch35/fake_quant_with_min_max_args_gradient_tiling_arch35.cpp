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
 * \file fake_quant_with_min_max_args_gradient_tiling_arch35.cpp
 * \brief
 *
 * Host-side Nudge (per design §1.1 & §5):
 *   H2) zeroPointFromMin = qMin - fMin/scale  [division, NOT * scaleInv]
 *   H3) nudgedZeroPoint = std::round(zeroPointFromMin)  [round-half-away]
 *   H4) clip: <= qMin / >= qMax  [closed intervals]
 *   (gradient only needs nudgedMin/nudgedMax; H1 scaleInv and H5 quantZero not needed)
 */

#include "fake_quant_with_min_max_args_gradient_tiling_arch35.h"

#include <cmath>
#include <cstring>
#include <limits>

#include <graph/utils/type_utils.h>

#include "../../op_kernel/arch35/fake_quant_with_min_max_args_gradient_struct.h"

using namespace FakeQuantWithMinMaxArgsGradientOp;

namespace optiling {

constexpr size_t INPUT_GRAD_INDEX = 0;
constexpr size_t INPUT_X_INDEX = 1;
constexpr size_t ATTR_MIN_INDEX = 0;
constexpr size_t ATTR_MAX_INDEX = 1;
constexpr size_t ATTR_NUM_BITS_INDEX = 2;
constexpr size_t ATTR_NARROW_RANGE_INDEX = 3;
constexpr size_t SYNC_WORKSPACE_SIZE = 0;
constexpr int64_t DEFAULT_BASE_LEN = 8192;
constexpr int64_t BLOCK_ALIGN_FP32 = 8;
constexpr int64_t BUFF_NUM = 2;
constexpr int64_t MIN_BLOCK_FACTOR = 64;

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::GetCompileInfo()
{
    auto compileInfo = context_->GetCompileInfo<FakeQuantWithMinMaxArgsGradientCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    coreNum_ = compileInfo->vectorCoreNum;
    ubSize_ = compileInfo->ubSize;
    OP_CHECK_IF(
        (coreNum_ <= 0 || ubSize_ <= 0),
        OP_LOGE(context_->GetNodeName(),
                "FakeQuantWithMinMaxArgsGradient GetCompileInfo Failed, coreNum:%ld, ubSize:%lu.", coreNum_, ubSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::GetOpParam()
{
    // 跨输入一致性：gradients 与 x 必须 rank 与逐维完全一致（README 约束/spec boundary_conditions），
    // 独立 Tiling 调用入口不经过 InferShape，须在此拦截
    auto gShape = context_->GetInputShape(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gShape);
    auto xShape = context_->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    const gert::Shape& gS = gShape->GetStorageShape();
    const gert::Shape& xS = xShape->GetStorageShape();
    OP_CHECK_IF((gS.GetDimNum() != xS.GetDimNum()),
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context_->GetNodeName(), "gradients and x",
                    ("rank " + std::to_string(gS.GetDimNum()) + " vs rank " + std::to_string(xS.GetDimNum())).c_str(),
                    "gradients and x must have identical rank"),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < xS.GetDimNum(); ++i) {
        OP_CHECK_IF((gS.GetDim(i) != xS.GetDim(i)),
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        context_->GetNodeName(), "gradients and x",
                        ("dim " + std::to_string(i) + ": " + std::to_string(gS.GetDim(i)) + " vs " +
                         std::to_string(xS.GetDim(i)))
                            .c_str(),
                        "gradients and x must have identical shape"),
                    return ge::GRAPH_FAILED);
    }
    // spec.yaml rank_range [0,8]：tiling 门禁独立拒绝超秩输入
    OP_CHECK_IF(
        (xS.GetDimNum() > 8),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(xS.GetDimNum()).c_str(),
                                                 "the rank of x must be in [0, 8]"),
        return ge::GRAPH_FAILED);

    // 逐维累乘防溢出：各维 ≤ int64 极限时朴素累乘有符号溢出为 UB，先乘后查不可靠
    totalLen_ = 1;
    for (size_t i = 0; i < xS.GetDimNum(); ++i) {
        if (xS.GetDim(i) != 0 && totalLen_ > std::numeric_limits<int64_t>::max() / xS.GetDim(i)) {
            OP_LOGE(context_->GetNodeName(), "Input shape product overflows int64 at dim %zu (%ld).", i, xS.GetDim(i));
            return ge::GRAPH_FAILED;
        }
        totalLen_ *= xS.GetDim(i);
    }

    auto gDesc = context_->GetInputDesc(INPUT_GRAD_INDEX);
    auto xDesc = context_->GetInputDesc(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_IF((gDesc->GetDataType() != ge::DT_FLOAT || xDesc->GetDataType() != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "gradients and x",
                    ("gradients=" + ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()) +
                     ", x=" + ge::TypeUtils::DataTypeToSerialString(xDesc->GetDataType()))
                        .c_str(),
                    "only float32 inputs are supported"),
                return ge::GRAPH_FAILED);

    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const float* attrMin = attrs->GetAttrPointer<float>(ATTR_MIN_INDEX);
    const float* attrMax = attrs->GetAttrPointer<float>(ATTR_MAX_INDEX);
    const int64_t* attrNumBits = attrs->GetAttrPointer<int64_t>(ATTR_NUM_BITS_INDEX);
    const bool* attrNarrowRange = attrs->GetAttrPointer<bool>(ATTR_NARROW_RANGE_INDEX);

    fMin_ = (attrMin != nullptr) ? *attrMin : -6.0f;
    fMax_ = (attrMax != nullptr) ? *attrMax : 6.0f;
    numBits_ = (attrNumBits != nullptr) ? *attrNumBits : 8;
    narrowRange_ = (attrNarrowRange != nullptr) ? *attrNarrowRange : false;

    OP_CHECK_IF(
        (std::isnan(fMin_) || std::isnan(fMax_) || std::isinf(fMin_) || std::isinf(fMax_)),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "min and max",
            ("min=" + std::to_string(fMin_) + ", max=" + std::to_string(fMax_)).c_str(), "min and max must be finite"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (fMin_ >= fMax_),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "min and max",
            ("min=" + std::to_string(fMin_) + ", max=" + std::to_string(fMax_)).c_str(), "min must be less than max"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((numBits_ < 2 || numBits_ > 16),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "num_bits",
                                                      std::to_string(numBits_).c_str(), "num_bits must be in [2, 16]"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::CalcNudge()
{
    const float qMinF = narrowRange_ ? 1.0f : 0.0f;
    const float qMaxF = static_cast<float>((1ULL << static_cast<uint32_t>(numBits_)) - 1ULL);

    const float scale = (fMax_ - fMin_) / (qMaxF - qMinF);
    // H2: zeroPointFromMin uses division.
    const float zeroPointFromMin = qMinF - fMin_ / scale;

    float nudgedZeroPoint = 0.0f;
    if (zeroPointFromMin <= qMinF) {
        nudgedZeroPoint = qMinF;
    } else if (zeroPointFromMin >= qMaxF) {
        nudgedZeroPoint = qMaxF;
    } else {
        nudgedZeroPoint = std::round(zeroPointFromMin);
    }

    const float nudgedMin = (qMinF - nudgedZeroPoint) * scale;
    const float nudgedMax = (qMaxF - nudgedZeroPoint) * scale;

    // DESIGN §1.1 声明 scale 有限、nudged 边界有界；对满足声明约束但算术退化（scale 下溢为 0、
    // max-min 上溢为 Inf）的合法极端属性，显式拒绝而非产出 NaN 边界导致梯度整体清零
    OP_CHECK_IF((!std::isfinite(nudgedMin) || !std::isfinite(nudgedMax) || !std::isfinite(scale)),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    Ops::Base::GetOpInfo(context_), "min, max, num_bits",
                    std::to_string(fMin_) + ", " + std::to_string(fMax_) + ", " + std::to_string(numBits_),
                    "The resulting scale and adjusted bounds must be finite, but got scale=" + std::to_string(scale) +
                        ", adjusted min=" + std::to_string(nudgedMin) + ", adjusted max=" + std::to_string(nudgedMax)),
                return ge::GRAPH_FAILED);

    tilingData_.nudgedMin = nudgedMin;
    tilingData_.nudgedMax = nudgedMax;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::CalcTiling()
{
    // Reg Tensor 满向量加载宽度（float）：VECTOR_REG_WIDTH/sizeof(float) = 64。
    // baseLen 必须按 64 对齐——Compute 的无掩码 Reg::DataCopy 以 VL 为粒度读取，
    // baseLen 仅 8 对齐时（如 6944%64=32）整循环/尾块都会越界读本地缓冲。
    constexpr int64_t VL_FLOAT = 64;

    // UB 预算：3 队列 × BUFF_NUM=2 × fp32；divisor 7 保留 1 槽安全余量（与非空路径同规则）
    constexpr int64_t reservedUbBytes = 2048;
    constexpr int64_t bytesPerElement = 7 * sizeof(float);
    int64_t ubAvail = static_cast<int64_t>(ubSize_) - reservedUbBytes;
    int64_t maxBaseLen = ubAvail / bytesPerElement;
    maxBaseLen = (maxBaseLen / VL_FLOAT) * VL_FLOAT; // 64 对齐向下取，保证不越预算
    if (maxBaseLen <= 0) {
        OP_LOGE(context_->GetNodeName(), "Tiling requires at least %ld UB bytes, but got %lu bytes.",
                reservedUbBytes + VL_FLOAT * bytesPerElement, ubSize_);
        return ge::GRAPH_FAILED;
    }

    if (totalLen_ == 0) {
        // 空张量路径同样执行 UB 预算（原固定 8192 在 196608 平台恰超预算，FQR-F-04）
        numCore_ = 0;
        blockFactor_ = 0;
        blockTailFactor_ = 0;
        baseLen_ = (DEFAULT_BASE_LEN < maxBaseLen) ? DEFAULT_BASE_LEN : maxBaseLen;
        return ge::GRAPH_SUCCESS;
    }

    baseLen_ = (DEFAULT_BASE_LEN < maxBaseLen) ? DEFAULT_BASE_LEN : maxBaseLen;
    if (baseLen_ > totalLen_) {
        baseLen_ = ((totalLen_ + VL_FLOAT - 1) / VL_FLOAT) * VL_FLOAT;
        if (baseLen_ > maxBaseLen) {
            baseLen_ = maxBaseLen;
        }
    }

    int64_t coreUpper = (totalLen_ + MIN_BLOCK_FACTOR - 1) / MIN_BLOCK_FACTOR;
    numCore_ = (coreNum_ < coreUpper) ? coreNum_ : coreUpper;
    if (numCore_ < 1) {
        numCore_ = 1;
    }

    int64_t bf = (totalLen_ + numCore_ - 1) / numCore_;
    bf = ((bf + BLOCK_ALIGN_FP32 - 1) / BLOCK_ALIGN_FP32) * BLOCK_ALIGN_FP32;
    if (bf == 0) {
        bf = BLOCK_ALIGN_FP32;
    }
    numCore_ = (totalLen_ + bf - 1) / bf;
    if (numCore_ > coreNum_) {
        numCore_ = coreNum_;
    }
    blockFactor_ = bf;
    blockTailFactor_ = totalLen_ - blockFactor_ * (numCore_ - 1);

    OP_CHECK_IF(
        (blockTailFactor_ <= 0 || blockTailFactor_ > blockFactor_),
        OP_LOGE(context_->GetNodeName(),
                "Invalid tiling plan: total length=%ld, cores=%ld, main block length=%ld, tail block length=%ld",
                totalLen_, numCore_, blockFactor_, blockTailFactor_),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::WriteTilingData()
{
    tilingData_.totalLen = totalLen_;
    tilingData_.numCore = numCore_;
    tilingData_.blockFactor = blockFactor_;
    tilingData_.blockTailFactor = blockTailFactor_;
    tilingData_.baseLen = baseLen_;

    tilingKey_ = GET_TPL_TILING_KEY(static_cast<uint64_t>(FAKE_QUANT_WITH_MIN_MAX_ARGS_GRADIENT_TPL_DEFAULT));

    context_->SetBlockDim(static_cast<uint32_t>(numCore_ > 0 ? numCore_ : 1));
    context_->SetTilingKey(tilingKey_);

    const size_t dataSize = sizeof(tilingData_);
    auto rawTiling = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTiling);
    errno_t ret = memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(), reinterpret_cast<void*>(&tilingData_),
                           dataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s tiling failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    rawTiling->SetDataSize(dataSize);

    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = SYNC_WORKSPACE_SIZE;

    OP_LOGD(context_->GetNodeName(),
            "FakeQuantWithMinMaxArgsGradient tiling: totalLen=%ld numCore=%ld blockFactor=%ld blockTail=%ld "
            "baseLen=%ld nudgedMin=%f nudgedMax=%f tilingKey=%lu",
            totalLen_, numCore_, blockFactor_, blockTailFactor_, baseLen_, tilingData_.nudgedMin, tilingData_.nudgedMax,
            tilingKey_);
    OP_LOGI(context_->GetNodeName(),
            "FakeQuantWithMinMaxArgsGradient TilingData: totalLen=%ld numCore=%ld blockFactor=%ld blockTail=%ld "
            "baseLen=%ld nudgedMin=%f nudgedMax=%f tilingKey=%lu",
            totalLen_, numCore_, blockFactor_, blockTailFactor_, baseLen_, tilingData_.nudgedMin, tilingData_.nudgedMax,
            tilingKey_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsGradientTiling::DoTiling()
{
    OP_CHECK_IF((GetCompileInfo() != ge::GRAPH_SUCCESS),
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s",
                                       "GetCompileInfo failed, see the previously reported error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (GetOpParam() != ge::GRAPH_SUCCESS),
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "GetOpParam failed, see the previously reported error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (CalcNudge() != ge::GRAPH_SUCCESS),
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "CalcNudge failed, see the previously reported error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (CalcTiling() != ge::GRAPH_SUCCESS),
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "CalcTiling failed, see the previously reported error"),
        return ge::GRAPH_FAILED);
    return WriteTilingData();
}

static ge::graphStatus TilingForFakeQuantWithMinMaxArgsGradient(gert::TilingContext* context)
{
    OP_LOGD("FakeQuantWithMinMaxArgsGradientTiling", "Enter TilingForFakeQuantWithMinMaxArgsGradient");
    OP_CHECK_IF(context == nullptr, OP_LOGE("FakeQuantWithMinMaxArgsGradientTiling", "Tiling context is null."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    FakeQuantWithMinMaxArgsGradientTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForFakeQuantWithMinMaxArgsGradient(gert::TilingParseContext* context)
{
    OP_LOGD("FakeQuantWithMinMaxArgsGradientTiling", "Enter TilingPrepareForFakeQuantWithMinMaxArgsGradient");
    OP_CHECK_IF(context == nullptr, OP_LOGE("FakeQuantWithMinMaxArgsGradientTiling", "TilingParse context is null."),
                return ge::GRAPH_FAILED);

    auto compileInfo = context->GetCompiledInfo<FakeQuantWithMinMaxArgsGradientCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);

    OP_CHECK_IF((compileInfo->vectorCoreNum <= 0 || compileInfo->ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "GetHardwareInfo failed, vectorCoreNum:%d, ubSize:%lu.",
                        compileInfo->vectorCoreNum, compileInfo->ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FakeQuantWithMinMaxArgsGradient)
    .Tiling(TilingForFakeQuantWithMinMaxArgsGradient)
    .TilingParse<FakeQuantWithMinMaxArgsGradientCompileInfo>(TilingPrepareForFakeQuantWithMinMaxArgsGradient);

} // namespace optiling
