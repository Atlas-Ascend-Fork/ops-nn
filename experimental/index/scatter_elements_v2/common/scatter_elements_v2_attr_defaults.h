/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_ATTR_DEFAULTS_H
#define SCATTER_ELEMENTS_V2_ATTR_DEFAULTS_H

#include <cstdint>

namespace ScatterElementsV2AttrDefaults {
constexpr int64_t AXIS = 0;
constexpr const char* REDUCTION = "none";
constexpr bool INCLUDE_SELF = true;
constexpr int64_t SCALAR_BITS = -1;
} // namespace ScatterElementsV2AttrDefaults

#endif
