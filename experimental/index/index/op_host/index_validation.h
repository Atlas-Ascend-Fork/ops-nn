/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef EXPERIMENTAL_INDEX_OP_HOST_INDEX_VALIDATION_H_
#define EXPERIMENTAL_INDEX_OP_HOST_INDEX_VALIDATION_H_

#include <cstddef>
#include <cstdint>

namespace IndexValidation {
constexpr size_t MAX_RANK = 8;

// A short mask leaves all remaining axes unindexed. Only inference may defer unknown values.
inline bool IsValidMask(const int64_t* mask, int64_t length, size_t rank, size_t indices, bool allowUnknown)
{
    if (indices == 0 || indices > rank || length == 0 || length > static_cast<int64_t>(rank)) {
        return false;
    }
    if (length < 0 || mask == nullptr) {
        return allowUnknown && (length < 0 || static_cast<size_t>(length) >= indices);
    }
    size_t selected = 0;
    for (int64_t i = 0; i < length; ++i) {
        if (mask[i] != 0 && mask[i] != 1) {
            return false;
        }
        selected += mask[i];
    }
    return selected == indices;
}
} // namespace IndexValidation
#endif // EXPERIMENTAL_INDEX_OP_HOST_INDEX_VALIDATION_H_
