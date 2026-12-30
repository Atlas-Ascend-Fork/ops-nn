/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_ROW_CONFIG_H
#define INDEX_ROW_CONFIG_H

#include <cstdint>

namespace Index {
constexpr uint32_t NOCON_PARAM_DIM_NUM = 4;
constexpr uint32_t NONCON_THREAD_DIM = 256;
constexpr uint32_t NOCON_ROW_CHUNK = 8;
// Small outputs use the element loop to retain parallelism and skip row setup.
constexpr uint32_t NOCON_ELEMENT_LIMIT = 8192;
} // namespace Index
#endif
