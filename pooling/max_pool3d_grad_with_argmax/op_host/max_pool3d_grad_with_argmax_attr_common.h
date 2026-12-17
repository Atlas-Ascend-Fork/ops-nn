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
 * \file max_pool3d_grad_with_argmax_attr_common.h
 * \brief Shared defaults and attribute helpers for MaxPool3DGradWithArgmax host components.
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_MAX_POOL3D_GRAD_WITH_ARGMAX_ATTR_COMMON_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_MAX_POOL3D_GRAD_WITH_ARGMAX_ATTR_COMMON_H

#include <cstdint>
#include "register/op_impl_registry.h"
#include "../../pool_3d_common/op_host/arch22/max_pool3d_grad_tiling_constants.h"

namespace optiling {
// Default attribute values declared by the op definition.
constexpr int64_t DEFAULT_DILATION = 1;
constexpr bool DEFAULT_CEIL_MODE = false;
constexpr const char* DEFAULT_DATA_FORMAT = "NCDHW";
constexpr int32_t DILATION_DIM_NUM = 3;

// Dilation attribute view: dimNum is 1 or 3, and data points to dimNum values.
struct DilationAttr {
    int32_t dimNum = DILATION_DIM_NUM;
    const int64_t* data = nullptr;
};

// Read the OPTIONAL dilation attribute, falling back to the op-def defaults when it is absent.
inline DilationAttr GetDilationAttr(const gert::RuntimeAttrs* attrs)
{
    static constexpr int64_t DEFAULT_DILATION_VALUES[DILATION_DIM_NUM] = {DEFAULT_DILATION, DEFAULT_DILATION,
                                                                          DEFAULT_DILATION};
    if (attrs == nullptr) {
        return {DILATION_DIM_NUM, DEFAULT_DILATION_VALUES};
    }
    auto dilationAttr = attrs->GetListInt(DILATION_ATTR_INDEX);
    if (dilationAttr == nullptr) {
        return {DILATION_DIM_NUM, DEFAULT_DILATION_VALUES};
    }
    return {static_cast<int32_t>(dilationAttr->GetSize()), dilationAttr->GetData()};
}
} // namespace optiling

#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_MAX_POOL3D_GRAD_WITH_ARGMAX_ATTR_COMMON_H
