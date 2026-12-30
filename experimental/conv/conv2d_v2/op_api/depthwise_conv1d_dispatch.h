/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_DEPTHWISE_CONV1D_DISPATCH_H
#define OPS_NN_DEPTHWISE_CONV1D_DISPATCH_H

#include <algorithm>
#include <cstdint>
#include "op_common/op_host/util/op_const_def.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

namespace depthwise_conv1d {
struct DepthwiseLayout {
    bool nlc = false;
};

inline bool CanUseDepthwiseConv1d(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                  const aclIntArray* stride, const aclIntArray* padding, const aclIntArray* dilation,
                                  bool transposed, int64_t groups, aclTensor* output, DepthwiseLayout& layout)
{
    if (!input || !weight || !output || input->IsEmpty() || weight->IsEmpty() || output->IsEmpty()) {
        return false;
    }
    // Ascend 350 also uses this architecture. Only the Ascend 950 enum value registers this kernel.
    const auto& platform = op::GetCurrentPlatformInfo();
    const bool isAscend950 = platform.GetSocVersion() == op::SocVersion::ASCEND950;
    if (transposed || platform.GetCurNpuArch() != Ops::Base::DAV_3510 || !isAscend950) {
        return false;
    }
    const auto dtype = input->GetDataType();
    if ((dtype != op::DataType::DT_BF16 && dtype != op::DataType::DT_FLOAT) || weight->GetDataType() != dtype ||
        output->GetDataType() != dtype || (bias != nullptr && bias->GetDataType() != dtype)) {
        return false;
    }
    constexpr size_t rank = 3;
    const auto& xShape = input->GetViewShape();
    const auto& wShape = weight->GetViewShape();
    const auto& yShape = output->GetViewShape();
    if (xShape.GetDimNum() != rank || wShape.GetDimNum() != rank || yShape.GetDimNum() != rank) {
        return false;
    }
    if (stride == nullptr || stride->Size() != 1 || (*stride)[0] != 1 || dilation == nullptr || dilation->Size() != 1 ||
        (*dilation)[0] < 1 || (*dilation)[0] > 16 || padding == nullptr ||
        (padding->Size() != 1 && padding->Size() != 2)) {
        return false;
    }
    const int64_t padL = (*padding)[0];
    const int64_t padR = (padding->Size() == 2) ? (*padding)[1] : (*padding)[0];
    if (padL < 0 || padL != padR || padL > INT32_MAX) {
        return false;
    }
    const int64_t batches = xShape[0];
    const int64_t channels = xShape[1];
    const int64_t length = xShape[2];
    const int64_t taps = wShape[2];
    const int64_t maxTaps = 16;
    if (batches < 1 || channels < 1 || length < 1 || length > INT32_MAX || yShape[2] < 1 || groups != channels ||
        wShape[0] != channels || wShape[1] != 1 || taps < 1 || taps > maxTaps ||
        (bias && (bias->GetViewShape().GetDimNum() != 1 || bias->GetViewShape()[0] != channels))) {
        return false;
    }
    if (yShape[0] != batches || yShape[1] != channels || yShape[2] != length + 2 * padL - (taps - 1) * (*dilation)[0]) {
        return false;
    }
    if (!op::IsContiguous(weight) || !op::IsContiguous(output) || (bias != nullptr && !op::IsContiguous(bias)) ||
        input->GetViewOffset() != 0) {
        return false;
    }
    if (batches != 1 || length < taps) {
        return false;
    }
    if (length + 2 * padL > INT32_MAX || channels > INT32_MAX / taps ||
        batches > INT32_MAX / channels / std::max(length, yShape[2])) {
        return false;
    }
    // Each DataCopyPad side must fit in one 32-byte block.
    if (padL >= (dtype == op::DataType::DT_FLOAT ? 8 : 16)) {
        return false;
    }
    const bool nlc = !op::IsContiguous(input);
    const auto& strides = input->GetViewStrides();
    if (nlc && (strides.size() != 3 || strides[1] != 1 || strides[2] != channels || channels % 128 != 0 || taps != 4 ||
                padL > 3 || dtype != op::DataType::DT_BF16 || (*dilation)[0] != 1)) {
        return false;
    }
    layout.nlc = nlc;
    return true;
}
} // namespace depthwise_conv1d

#endif // OPS_NN_DEPTHWISE_CONV1D_DISPATCH_H
