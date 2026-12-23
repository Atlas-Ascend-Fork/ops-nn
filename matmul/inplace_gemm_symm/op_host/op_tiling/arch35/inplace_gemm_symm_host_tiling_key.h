/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#include "matmul/inplace_gemm_symm/op_kernel/arch35/inplace_gemm_symm_tiling_key.h"

namespace optiling {
namespace inplace_gemm_symm {

// Tiling-key builder for InplaceGemmSymm (cf. gemm_syrk). The key is composed
// of APILEVEL / TRANS_A / TRANS_B / FILL_MODE / SIDE.
class InplaceGemmSymmTilingKey {
public:
    InplaceGemmSymmTilingKey& SetApiLevel(uint32_t apiLevel)
    {
        apiLevel_ = apiLevel;
        return *this;
    }

    InplaceGemmSymmTilingKey& SetTransA(bool transA)
    {
        transA_ = transA ? SYMM_TRANS_TRUE : SYMM_TRANS_FALSE;
        return *this;
    }

    InplaceGemmSymmTilingKey& SetTransB(bool transB)
    {
        transB_ = transB ? SYMM_TRANS_TRUE : SYMM_TRANS_FALSE;
        return *this;
    }

    InplaceGemmSymmTilingKey& SetFillMode(uint32_t fillMode)
    {
        fillMode_ = fillMode;
        return *this;
    }

    InplaceGemmSymmTilingKey& SetSide(uint32_t side)
    {
        side_ = side;
        return *this;
    }

    uint64_t GetTilingKey() const;

private:
    uint64_t apiLevel_{SYMM_API_LEVEL_TENSOR};
    uint64_t transA_{SYMM_TRANS_FALSE};
    uint64_t transB_{SYMM_TRANS_FALSE};
    uint64_t fillMode_{SYMM_TPL_FILL_MODE_UP};
    uint64_t side_{SYMM_TPL_SIDE_LEFT};
};

} // namespace inplace_gemm_symm
} // namespace optiling
