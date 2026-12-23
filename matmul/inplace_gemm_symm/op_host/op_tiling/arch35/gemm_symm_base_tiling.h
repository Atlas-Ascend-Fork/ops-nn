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

#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_basic_tiling.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_cfg.h"

namespace optiling {
namespace inplace_gemm_symm {
using batch_matmul_v3_advanced::BatchMatMulV3AswBasicTiling;

// Symm basic tiling: runs the inherited BatchMatMulV3 ASW basic computation
// (M=m, K=m, N=n) and then keeps the A-side L1 image square (mL1 == kL1 ==
// block) so the block layer can fetch a symmetric (block x block) diagonal
// image; the L0 baseK is independent (thin for large M, == block for
// small/medium M). baseN / nL1 stay as the ASW N tiling (the dense output N is
// free), which keeps the N chunk large instead of collapsing it to the square
// block.
class GemmSymmInplaceBaseTiling : public BatchMatMulV3AswBasicTiling {
public:
    GemmSymmInplaceBaseTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : BatchMatMulV3AswBasicTiling(context, cfg) {};

    ~GemmSymmInplaceBaseTiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;
};
} // namespace inplace_gemm_symm
} // namespace optiling
