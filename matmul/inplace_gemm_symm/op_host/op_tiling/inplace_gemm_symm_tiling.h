/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_symm_inplace_tiling.h
 * \brief GemmSymm input-symmetric tiling (symm_type = "inplace",
 * cublas symm side = "left"): C_out = alpha * (A_sym @ B) + beta * C.
 *
 * a is [..., m, m] with only the fill_mode triangle valid; b is [..., m, n];
 * c (required, in-place) and y are [..., m, n]. The kernel is the Blaze
 * triangle-fetch symm assembly (MIX 1 AIC : 2 AIV): the (row-panel i,
 * N-chunk nc) grid is scheduled across cores and the block reduces over
 * a's M axis internally, so the tiling only picks ONE symmetric square
 * block (baseM == baseN == mL1 == nL1 == block) under the L0C / L1
 * contracts and the core budget.
 */

#pragma once

#include <cstring>
#include <string>

#include "exe_graph/runtime/tiling_context.h"
#include "matmul/inplace_gemm_symm/op_kernel/arch35/inplace_gemm_symm_tiling_data.h"
#include "matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"

namespace optiling {
namespace inplace_gemm_symm {

using matmul_v3_advanced::MatMulV3Args;
using matmul_v3_advanced::MatMulV3BatchInfo;

class GemmSymmInplaceTiling {
public:
    explicit GemmSymmInplaceTiling(gert::TilingContext* context) : context_(context) {}
    ~GemmSymmInplaceTiling() = default;

    ge::graphStatus DoTiling();

private:
    // Shape/attr phases
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus ExtractAttrs();
    ge::graphStatus ExtractShape();
    ge::graphStatus ValidateDtype() const;
    ge::graphStatus ValidateFormat() const;
    ge::graphStatus ValidateShape() const;
    ge::graphStatus ValidateAttrs() const;

    // Tiling phases: pick the symmetric square block under the hardware
    // contracts, then persist the flat tiling data, tiling key and block dim.
    // Reuse the BatchMatMulV3 ASW basic tiling (M=m, K=m, N=n): build the
    // matmul arg model, dispatch through the strategy registry, then read the
    // clamped baseM(=baseK) and baseN.
    ge::graphStatus InitPlatformInfo();
    ge::graphStatus SelectBaseBlock(uint64_t& baseM, uint64_t& baseN, uint64_t& baseK);
    uint64_t ComputePairsPerCore(uint64_t slots, uint64_t usedCoreNum, uint64_t nBlocks, uint64_t tpc) const;
    ge::graphStatus FillTilingData(uint64_t baseM, uint64_t baseN, uint64_t baseK);
    ge::graphStatus BuildMatmulArgs();
    ge::graphStatus RunBasicTilingByStrategy();
    ge::graphStatus PostTiling();

    gert::TilingContext* context_{nullptr};

    // Problem shape: a is [..., m, m] (one triangle valid), b is [..., m, n],
    // c is the optional beta addend, y is the dense [..., m, n] output.
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t batch_{1};
    float alpha_{1.0F};
    float beta_{1.0F};
    std::string side_{"left"};
    std::string fillMode_{"up"};
    bool transA_{false};
    bool transB_{false};
    ge::DataType aType_{ge::DT_FLOAT16};
    uint64_t dtypeSize_{0};
    // Diagonal-workspace sizing (host-only): the max number of (batch, mBlock)
    // diagonal images a single mix core builds; used by PostTiling to size the
    // workspace. Not needed by the kernel (it recomputes the same value).
    uint64_t pairsPerCore_{1};

    // Platform budgets (from the tiling parse / platform info).
    uint64_t aicNum_{0};
    uint64_t aivNum_{0};
    uint64_t l1Size_{0};
    uint64_t l0aSize_{0};
    uint64_t l0bSize_{0};
    uint64_t l0cSize_{0};
    uint64_t ubSize_{0};

    // Matmul arg model + compile info fed to the BatchMatMulV3 ASW basic tiling.
    // M = m (output rows), K = m (A's symmetric axis), N = n (dense output cols).
    MatmulV3CompileInfo mmCompileInfo_{};
    MatMulV3Args mmArgs_{};
    MatMulV3BatchInfo mmBatchInfo_{};
    BatchMatMulV3BasicTilingData bmmTiling_{};

    // Flat tiling result
    GemmSymmTilingData tilingData_{};
};

ge::graphStatus GemmSymmInplaceDoTiling(gert::TilingContext* context);

} // namespace inplace_gemm_symm
} // namespace optiling
