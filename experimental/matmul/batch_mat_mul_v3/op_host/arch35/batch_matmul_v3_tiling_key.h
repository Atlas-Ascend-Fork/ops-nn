/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_tiling_key.h
 * \brief
 */

#pragma once

#include <sstream>
#include "op_host/tiling_key.h"
#include "matmul_v3_tiling_key.h"

namespace optiling {
namespace matmul_v3_advanced {
class BatchMatMulV3TilingKey : public MatMulV3TilingKey {
public:
    static uint64_t FastKey(bool transA, bool transB, bool oneWave);
    uint64_t GetTilingKey() const override;
};
} // namespace matmul_v3_advanced
} // namespace optiling
