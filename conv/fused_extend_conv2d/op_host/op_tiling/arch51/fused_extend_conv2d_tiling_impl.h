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
 * \file fused_extend_conv2d_tiling_impl.h
 * \brief FusedExtendConv2D arch51 tiling specialization. All Fused-specific tiling rules live under this
 *        operator's arch51 directory; shared Conv2dBaseTiling only exposes narrow virtual hooks.
 */
#ifndef FUSED_EXTEND_CONV2D_ARCH51_TILING_H
#define FUSED_EXTEND_CONV2D_ARCH51_TILING_H

#include <cstddef>
#include <cstdint>
#include "conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include "fused_extend_conv2d_cache.h"
#include "fused_extend_conv2d_tiling_state.h"

namespace optiling {
namespace conv_ops_tiling {
// FusedExtendConv2D fuse_type describes only the vector Add(+Relu) tail; requantization is determined by the
// presence of scale_req / offset_req inputs, not encoded in fuse_type. Values written to tilingData.fuseType:
// NONE=0 (quant-only) / ADD=2 / ADD_RELU=4.
enum class FusedFuseType : std::uint8_t {
    NONE = 0,
    ADD = 2,
    ADD_RELU = 4,
};
constexpr char FUSE_TYPE_NONE[] = "none";
constexpr char FUSE_TYPE_ADD[] = "add";
constexpr char FUSE_TYPE_ADD_RELU[] = "add_relu";
constexpr bool FusedFuseTypeHasAdd(std::uint8_t fuseType)
{
    return fuseType == static_cast<std::uint8_t>(FusedFuseType::ADD) ||
           fuseType == static_cast<std::uint8_t>(FusedFuseType::ADD_RELU);
}
constexpr bool FusedFuseTypeHasRelu(std::uint8_t fuseType)
{
    return fuseType == static_cast<std::uint8_t>(FusedFuseType::ADD_RELU);
}
// Accepts "none" (quant-only), "add" / "add_relu"; legacy quant spellings and all other strings return false.
constexpr bool ParseFusedFuseType(const char* text, std::uint8_t& out)
{
    out = static_cast<std::uint8_t>(FusedFuseType::NONE);
    if (text == nullptr) {
        return false;
    }
    const char* names[] = {FUSE_TYPE_NONE, FUSE_TYPE_ADD, FUSE_TYPE_ADD_RELU};
    const std::uint8_t values[] = {static_cast<std::uint8_t>(FusedFuseType::NONE),
                                   static_cast<std::uint8_t>(FusedFuseType::ADD),
                                   static_cast<std::uint8_t>(FusedFuseType::ADD_RELU)};
    for (size_t n = 0; n < sizeof(names) / sizeof(names[0]); ++n) {
        const char* name = names[n];
        std::uint32_t i = 0;
        while (text[i] != '\0' && text[i] == name[i]) {
            ++i;
        }
        if (text[i] == '\0' && name[i] == '\0') {
            out = values[n];
            return true;
        }
    }
    return false;
}

// FusedExtendConv2D attribute/input indices (14 IR attributes, 9 inputs; private attrs at 14/15).
constexpr uint32_t FUSEDEXTENDCONV_ATTR_STRIDES_INDEX = 0;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_PADS_INDEX = 1;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_DILATIONS_INDEX = 2;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_GROUPS_INDEX = 3;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_DATA_FORMAT_INDEX = 4;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_OFFSET_X_INDEX = 5;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_ROUND_MODE_INDEX = 6;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_PAD_MODE_INDEX = 7;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_OP_IMPL_MODE_INDEX = 8;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_DUAL_OUTPUT_INDEX = 9;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_Y_DTYPE_INDEX = 10;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_Y_REQ_DTYPE_INDEX = 11;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_ACT_TYPE_INDEX = 12;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_FUSE_TYPE_INDEX = 13;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_FIXED_SHIFT_VALUE_INDEX = 15;
constexpr uint32_t FUSEDEXTENDCONV_ATTR_TOTAL_SHAPE_INDEX = 16;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_X2_INDEX = 3;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_RELU_WEIGHT_INDEX = 4;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_RELU_VALUE_INDEX = 5;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_SCALE_DEQ_INDEX = 6;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX = 7;
constexpr uint32_t FUSEDEXTENDCONV_INPUT_OFFSET_REQ_INDEX = 8;

class FusedExtendConv2dTiling : public Conv2dBaseTiling {
public:
    explicit FusedExtendConv2dTiling(gert::TilingContext* context) : Conv2dBaseTiling(context) {}
    ~FusedExtendConv2dTiling() override {}

protected:
    // Fused prototype attribute indices (14 IR attrs: dual_output=9, y_dtype=10, y_req_dtype=11, act_type=12,
    // fuse_type=13; fixed_shift_value=14, total_shape=15).
    uint32_t GetRoundModeAttrIndex() const override;
    uint32_t GetTotalShapeAttrIndex() const override;
    uint32_t GetFixedShiftValueAttrIndex() const override;
    const char* GetOutput0Name() const override { return "y"; }
    const char* GetOutput1Name() const override { return "y_req"; }
    const char* GetOutputPairName() const override { return "y, y_req"; }

    ge::graphStatus CheckExtendOptionalInputs() override;
    ge::graphStatus CheckOpSpecificParamsDtype() override;
    ge::graphStatus CheckExtendScaleLegal() override;
    ge::graphStatus CheckExtendReluLegal() override;
    ge::graphStatus CheckExtendDualOutputLegal() override;
    ge::graphStatus CheckExtendDtypeLegal() override;
    ge::graphStatus CheckActTypeLegal() override;
    ge::graphStatus CheckOpSpecificAttrsBeforeAct() override;
    ge::graphStatus CheckOpSpecificAttrsAfterAct() override;

    bool GetTilingFromCache() override;
    bool AddTilingToCache() override;
    RepoTilingResult ValidateRepoTiling() override;
    const char* GetKBTilingBankName() const override;
    bool AllowFeatureFlagFallbackToDma() const override { return false; }
    void GetTilingInputArgs(shared_ptr<void>& inputArgs, size_t& size) override;

    bool IsUbQuantFlowFor5162(bool dualOutput) const override;
    void AdjustSmallKernelUbTilingFor5162(uint64_t& nL0, uint64_t& hoL0) override;
    bool ValidateUbPostProcessTilingKey(uint64_t smallKernel) const override;
    ge::graphStatus PostTiling() override;

private:
    void FillFusedCacheTilingInputArgs();
    bool IsRepoShapeConsistent();
    FusedConvInputArgs fusedCacheInputArgs_;
    FusedExtendConv2dTilingState fusedState_;
    ge::graphStatus CheckFusedFuseTypeLegal();
    ge::graphStatus CheckFusedRequantLegal();
};
} // namespace conv_ops_tiling
} // namespace optiling

#endif // FUSED_EXTEND_CONV2D_ARCH51_TILING_H
