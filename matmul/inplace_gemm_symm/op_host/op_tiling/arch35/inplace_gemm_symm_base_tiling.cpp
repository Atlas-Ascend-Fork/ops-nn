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
 * \file inplace_gemm_symm_base_tiling.cpp
 * \brief GemmSymm basic tiling: DoOpTiling runs the inherited BatchMatMulV3
 * ASW basic tiling, then keeps the A-side L1 image square (mL1 == kL1 == block)
 * while keeping the ASW baseN (dense output N tiling free). The L0 baseK is
 * chosen independently: thin (< block, inner kL0 split) for large M, and
 * == block for small/medium M.
 */

#include "inplace_gemm_symm_base_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "inplace_gemm_symm_tiling_strategy.h"
#include "inplace_gemm_symm_host_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace optiling {
namespace inplace_gemm_symm {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(InplaceGemmSymm, GemmSymmInplaceBaseTiling, DAV_3510, SYMM_BASE);
MM_REGISTER_TILING_TEMPLATE(InplaceGemmSymm, GemmSymmInplaceBaseTiling, DAV_9201, SYMM_BASE);
MM_REGISTER_TILING_TEMPLATE(InplaceGemmSymm, GemmSymmInplaceBaseTiling, DAV_9202, SYMM_BASE);

bool GemmSymmInplaceBaseTiling::IsCapable()
{
    // CV pairing from the shared per-arch helper (same as gemm_syrk):
    // Arch3510 is 1 AIC : 2 AIV, Arch9201/9202 is 1 AIC : 1 AIV.
    const uint64_t aivPerAic = matmul_v3_advanced::MatMulV3TilingHelper::GetAivToAicRatio(compileInfo_);
    return compileInfo_.aicNum != 0UL && compileInfo_.aivNum == compileInfo_.aicNum * aivPerAic;
}

ge::graphStatus GemmSymmInplaceBaseTiling::DoOpTiling()
{
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::DoOpTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Symm only requires mL1 == kL1 (one square A L1 image); the L0 tiles
    // (baseM, baseK, baseN) are independent because the symmetric/triangle
    // reconstruction is finished in L1. With a thin L0A (block x baseK) the
    // square side is no longer capped by sqrt(L0A): pick the largest square
    // block that fits L1 (A + B per stage x stages), the single L0C tile and the
    // diagonal-prologue UB image (2 x block^2), then a thin baseK (<= block) for
    // the inner kL0 pipeline. Unified for all M (no small/large split).
    constexpr uint64_t STAGES = 2UL;     // L1 double buffering: A + B image per stage
    constexpr uint64_t MIN_BLOCK = 32UL; // smallest symmetric square block edge
    // UB scratch reserved in the diagonal prologue (per-image vector guards,
    // transpose scratch and alignment) after the two block^2 image buffers.
    constexpr uint64_t UB_RESERVE = 4096UL;

    // Dense output N chunk: ASW value, clamped to n and to the L0C tile budget.
    uint64_t baseN = runInfo_.baseN != 0UL ? runInfo_.baseN : BASIC_BLOCK_SIZE_256;
    baseN = std::max<uint64_t>(
        ops::FloorAlign(std::min<uint64_t>(baseN, ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16)),
                        BASIC_BLOCK_SIZE_16),
        BASIC_BLOCK_SIZE_16);

    // Largest square block fitting the A + B L1 image of one stage:
    //   block^2 + baseN * block <= quad, quad = l1Size / (STAGES * dtypeSize)
    // Solve the quadratic with its positive root:
    //   block = (-baseN + sqrt(baseN^2 + 4 * quad)) / 2
    // The 4.0 is the quadratic-discriminant coefficient of b^2 - 4ac
    // (a = 1, b = baseN, c = -quad).
    const uint64_t quad = compileInfo_.l1Size / (STAGES * args_.aDtypeSize);
    const double disc = static_cast<double>(baseN) * static_cast<double>(baseN) + 4.0 * static_cast<double>(quad);
    uint64_t block = static_cast<uint64_t>((std::sqrt(disc) - static_cast<double>(baseN)) / 2.0);
    // Single fp32 L0C accumulator: block^2 * sizeof(float) <= L0C_SIZE / 2.
    const uint64_t l0cBlockCap = std::max<uint64_t>(
        ops::FloorAlign(static_cast<uint64_t>(std::sqrt(static_cast<double>(compileInfo_.l0CSize) /
                                                        (2.0 * static_cast<double>(DATA_SIZE_FP32)))),
                        BASIC_BLOCK_SIZE_16),
        BASIC_BLOCK_SIZE_16);
    block = std::min<uint64_t>(block, l0cBlockCap);
    // Diagonal-prologue UB image: two block^2 images plus per-image vector guards/scratch.
    block = std::min<uint64_t>(block,
                               static_cast<uint64_t>(std::sqrt(static_cast<double>(compileInfo_.ubSize - UB_RESERVE) /
                                                               (2.0 * static_cast<double>(args_.aDtypeSize)))));
    block = std::min<uint64_t>(block, ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16));
    // Load balance: largest block <= cap whose grid slots divide the AIC count.
    block = std::max<uint64_t>(ops::FloorAlign(block, BASIC_BLOCK_SIZE_16), MIN_BLOCK);
    // MIN_BLOCK floor must still satisfy the single-L0C-accumulator budget.
    block = std::min<uint64_t>(block, l0cBlockCap);
    const uint64_t nBlocks = (args_.nValue + baseN - 1UL) / baseN;
    const uint64_t batchN = (batchInfo_ != nullptr && batchInfo_->batchC != 0UL) ? batchInfo_->batchC : 1UL;
    for (uint64_t cand = block; cand >= MIN_BLOCK; cand -= BASIC_BLOCK_SIZE_16) {
        const uint64_t mBlocks = (args_.mValue + cand - 1UL) / cand;
        if ((mBlocks * nBlocks * batchN) % compileInfo_.aicNum == 0UL) {
            block = cand;
            break;
        }
        if (cand == MIN_BLOCK) {
            break; // none divides: keep the capped block
        }
    }
    // Thin baseK (<= block): block*baseK*dtype <= l0A/2, baseK*baseN*dtype <= l0B/2.
    uint64_t baseK = std::min<uint64_t>(compileInfo_.l0BSize / (2UL * baseN * args_.bDtypeSize),
                                        compileInfo_.l0ASize / (2UL * block * args_.aDtypeSize));
    baseK = std::max<uint64_t>(ops::FloorAlign(std::min<uint64_t>(baseK, block), BASIC_BLOCK_SIZE_16),
                               BASIC_BLOCK_SIZE_16);

    OP_LOGI("GemmSymm", "symm tile: m=%lu n=%lu block=%lu baseK=%lu baseN=%lu.", args_.mValue, args_.nValue, block,
            baseK, baseN);
    runInfo_.baseM = block;
    runInfo_.baseK = baseK;
    runInfo_.baseN = baseN;
    return ge::GRAPH_SUCCESS;
}

uint64_t GemmSymmInplaceBaseTiling::GetTilingKey() const
{
    uint32_t fillCode = SYMM_TPL_FILL_MODE_UP;
    bool transB = false;
    const auto* attrs = context_ == nullptr ? nullptr : context_->GetAttrs();
    // Fill / transpose_b come from the op attrs (proto order: alpha, beta,
    // transpose_a, transpose_b, op_impl_mode, side, fill_mode =>
    // transpose_b=3, side=5, fill=6). transpose_a is a no-op here (A symmetric).
    // Only read the attributes by fixed index after confirming the count.
    if (attrs != nullptr && attrs->GetAttrNum() > 6UL) {
        const char* fillMode = attrs->GetAttrPointer<char>(6);
        if (fillMode != nullptr && std::string(fillMode) == "low") {
            fillCode = SYMM_TPL_FILL_MODE_LOW;
        }
        const bool* tb = attrs->GetAttrPointer<bool>(3);
        if (tb != nullptr) {
            transB = *tb;
        }
    }
    return InplaceGemmSymmTilingKey()
        .SetApiLevel(SYMM_API_LEVEL_TENSOR)
        .SetTransA(false)
        .SetTransB(transB)
        .SetFillMode(fillCode)
        .SetSide(SYMM_TPL_SIDE_LEFT)
        .GetTilingKey();
}

} // namespace inplace_gemm_symm
} // namespace optiling
