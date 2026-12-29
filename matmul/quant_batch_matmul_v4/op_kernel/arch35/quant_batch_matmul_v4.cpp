/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4.cpp
 * \brief
 */

#include "../../inc/macro.h"

#define K_MAX_SHAPE_DIM 0
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#if (defined(ORIG_DTYPE_X1) && defined(DT_INT8) && (ORIG_DTYPE_X1 == DT_INT8)) &&               \
    (defined(ORIG_DTYPE_X2) && defined(DT_INT8) && (ORIG_DTYPE_X2 == DT_INT8)) &&               \
    (defined(ORIG_DTYPE_X1_SCALE) && defined(DT_FLOAT) && (ORIG_DTYPE_X1_SCALE == DT_FLOAT)) && \
    (defined(ORIG_DTYPE_X2_SCALE) && defined(DT_FLOAT) && (ORIG_DTYPE_X2_SCALE == DT_FLOAT)) && \
    (defined(ORIG_DTYPE_Y) && defined(DT_BF16) && (ORIG_DTYPE_Y == DT_BF16))
#define CMCT_PRETILE_INT8_INT8_BF16 1
#else
#define CMCT_PRETILE_INT8_INT8_BF16 0
#endif

#if (defined(ORIG_DTYPE_X1) && defined(DT_INT4) && (ORIG_DTYPE_X1 == DT_INT4)) &&               \
    (defined(ORIG_DTYPE_X2) && defined(DT_INT4) && (ORIG_DTYPE_X2 == DT_INT4)) &&               \
    (defined(ORIG_DTYPE_X1_SCALE) && defined(DT_FLOAT) && (ORIG_DTYPE_X1_SCALE == DT_FLOAT)) && \
    (defined(ORIG_DTYPE_X2_SCALE) && defined(DT_FLOAT) && (ORIG_DTYPE_X2_SCALE == DT_FLOAT))
#define CMCT_PRETILE_INT4_INT4_ASYMMETRICAL 1
#else
#define CMCT_PRETILE_INT4_INT4_ASYMMETRICAL 0
#endif

// if run with ttk without bias, can't get DTYPE_BIAS macro
#ifndef DTYPE_BIAS
#if CMCT_PRETILE_INT8_INT8_BF16
#define DTYPE_BIAS float
#else
#define DTYPE_BIAS DTYPE_Y
#endif
#endif

#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
#define DTYPE_LOC_LOCAL int32_t
#else
#define DTYPE_LOC_LOCAL float
#endif
// "kernel_operator.h" should before defined(DT_FLOAT)
#if defined(ORIG_DTYPE_X2) && defined(DT_FLOAT) && ORIG_DTYPE_X2 == DT_FLOAT
#undef DTYPE_X2
#define DTYPE_X2 fp4x2_e2m1_t
#endif

#include "quant_batch_matmul_v4_tiling_key.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && !CMCT_PRETILE_INT4_INT4_ASYMMETRICAL)
#define QBMMV4_USE_920_KERNEL 1
#include "quant_batch_matmul_v4_920.h"
#elif !__FIXED_POINT_ONLY_CUBE_TO_L0C__
// define DTYPE_X2 should before cmct
#if CMCT_PRETILE_INT4_INT4_ASYMMETRICAL
#include "../quant_batch_matmul_v4_tiling_data.h"
#include "../../quant_batch_matmul_v3/arch35/qbmm_int4_to_int8_preprocess.h"
#include "../quant_batch_matmul_v4_constant.h"
#include "quant_batch_matmul_v4_pertoken_pergroup.h"
#else
#include "quant_batch_matmul_v4_weight_quant_pergroup_blaze.h"
#include "quant_batch_matmul_v4_weight_quant_mx_blaze.h"
#include "../../quant_batch_matmul_v3/arch35/qbmm_mix_pertile_cmct.h"
#endif
#else
#include "../../quant_batch_matmul_v3/quant_batch_matmul_v3_base.h"
#include "../../quant_batch_matmul_v3/arch35/qbmm_cube_on_the_fly.h"
#include "../../quant_batch_matmul_v3/arch35/qbmm_cube_on_the_fly_al1_full_load.h"
// DAV_RESV X2 per-group CMCT composition (shared with qbmmv3/fqmm); requant is carried by y_scale.
#include "../../quant_batch_matmul_v3/arch35/quant_batch_matmul_v3_pergroup.h"
using namespace AscendC;
#endif

#if !__FIXED_POINT_ONLY_CUBE_TO_L0C__
#if !CMCT_PRETILE_INT4_INT4_ASYMMETRICAL
using namespace QuantBatchMatmulV4;
#endif
#endif

#define QBMM_QUANT_GB_IMPL_CLASS(xLayout, wLayout, yLayout)                                                            \
    do {                                                                                                               \
        GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);                                                         \
        GET_TILING_DATA(tilingData, tiling);                                                                           \
        QbmmCmctPertileKernel<DTYPE_X1, DTYPE_X2, DTYPE_BIAS, float, float, DTYPE_Y, xLayout, wLayout, yLayout,        \
                              DTYPE_LOC_LOCAL>(tensors.x1, tensors.x2, tensors.bias, tensors.x2Scale, tensors.x1Scale, \
                                               tensors.y, userWS, &tilingData);                                        \
    } while (0)

#ifndef QBMMV4_USE_920_KERNEL
struct QuantMatmulTensors {
    GM_ADDR x1;
    GM_ADDR x2;
    GM_ADDR bias;
    GM_ADDR x1Scale;
    GM_ADDR x2Scale;
    GM_ADDR y;
};

#if !__FIXED_POINT_ONLY_CUBE_TO_L0C__
#if CMCT_PRETILE_INT8_INT8_BF16
template <int TRANS>
__aicore__ inline void InvokeCmctPertileKernel(const QuantMatmulTensors& tensors, GM_ADDR workspace, GM_ADDR tiling)
{
    if constexpr (TRANS == QBMMV4_NOT_TRANS || TRANS == QBMMV4_ALL_TRANS || TRANS == QBMMV4_A_TRANS ||
                  TRANS == QBMMV4_B_TRANS) {
        using Row = Cmct::Gemm::layout::RowMajor;
        using Col = Cmct::Gemm::layout::ColumnMajor;
        using LayoutA = AscendC::Std::conditional_t<TRANS == QBMMV4_A_TRANS || TRANS == QBMMV4_ALL_TRANS, Col, Row>;
        using LayoutB = AscendC::Std::conditional_t<TRANS == QBMMV4_B_TRANS || TRANS == QBMMV4_ALL_TRANS, Col, Row>;
        QBMM_QUANT_GB_IMPL_CLASS(LayoutA, LayoutB, Cmct::Gemm::layout::RowMajorAlign);
    }
}
#elif CMCT_PRETILE_INT4_INT4_ASYMMETRICAL
struct QuantOffsets {
    GM_ADDR x1;
    GM_ADDR x2;
    GM_ADDR y;
};

__aicore__ inline void InvokeInt4AsymmetricPergroupKernel(const QuantMatmulTensors& tensors, GM_ADDR yScale,
                                                          const QuantOffsets& offsets, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe tPipe;

    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    auto* tilingData_ = static_cast<QuantBatchMatmulV3TilingData*>(&tilingData);
    uint64_t m = tilingData_->matmulTiling.M;
    uint64_t n = tilingData_->matmulTiling.N;
    uint64_t k = tilingData_->matmulTiling.Ka;
    uint64_t batchC = tilingData_->params.batchC;
    QbmmInt4ToInt8Preprocess preprocessOp;
    if ASCEND_IS_AIV {
        preprocessOp.Init(tensors.x1, tensors.x2, userWS, tPipe, m, n, k, batchC);
        preprocessOp.Process();
        tPipe.Reset();
    }
    SyncAll<false>();

    constexpr uint64_t ALIGN_SIZE_128 = 128;
    uint64_t x1TotalElems = batchC * m * k;
    uint64_t x2TotalElems = batchC * k * n;
    uint64_t offsetA = 0;
    uint64_t offsetB = DequantBmm::Align(x1TotalElems * sizeof(int8_t), ALIGN_SIZE_128);
    uint64_t offsetMMOut = offsetB + DequantBmm::Align(x2TotalElems * sizeof(int8_t), ALIGN_SIZE_128);
    AscendC::QuantBatchMatmulV4Pergroup<int8_t, int8_t, float, float, DTYPE_Y> op;
    op.Init(userWS + offsetA, userWS + offsetB, tensors.bias, tensors.x1Scale, tensors.x2Scale, yScale, offsets.x1,
            offsets.x2, offsets.y, tensors.y, userWS + offsetMMOut, tilingData_, &tPipe);
    op.Process();
    tPipe.Destroy();
}
#endif
#else
template <int TRANS, int KERNEL_TEMPLATE_TYPE>
__aicore__ inline void InvokeX2PerGroupCmctKernel(const QuantMatmulTensors& tensors, GM_ADDR yScale, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
    // The pergroup checker enforces transpose_x1 == false; transpose_x2 is either way.
    constexpr bool transB = (TRANS == QBMMV4_B_TRANS) || (TRANS == QBMMV4_ALL_TRANS);
    constexpr uint64_t loadMode = KERNEL_TEMPLATE_TYPE == QBMMV4_X2_PERGROUP_AFULL ?
                                      Cmct::Gemm::A_FULL_LOAD_MODE :
                                      (KERNEL_TEMPLATE_TYPE == QBMMV4_X2_PERGROUP_BFULL ?
                                           Cmct::Gemm::B_FULL_LOAD_MODE :
                                           Cmct::Gemm::NONE_FULL_LOAD_MODE);
    // Keep this TPipe: its constructor sets and its destructor waits the M_MTE1 events 0/1/2;
    // the X2 per-group kernel owns its L0 events (M_MTE1 6/7) itself and runs either way.
    AscendC::TPipe tPipe;
    QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, loadMode, /*UbDequant=*/true>(
        tensors.x1, tensors.x2, tensors.x2Scale, tensors.bias, tensors.y, tilingData, yScale, /*hasRelu=*/false);
}

template <int KERNEL_TEMPLATE_TYPE>
__aicore__ inline void InvokeLutAswKernel(const QuantMatmulTensors& tensors, GM_ADDR x2Table, GM_ADDR userWS,
                                          GM_ADDR tiling)
{
    AscendC::TPipe tPipe;
    GET_TILING_DATA(tilingData, tiling);
    if constexpr (KERNEL_TEMPLATE_TYPE == QBMMV4_LUT_ASW || KERNEL_TEMPLATE_TYPE == QBMMV4_LUT_AL1FULL) {
        using Asw = MatMulASWKernel<DTYPE_X1, DTYPE_X2, uint64_t, int32_t, DTYPE_Y, CubeFormat::ND, CubeFormat::NZ,
                                    CubeFormat::ND, false, false, true, FusedOpType::NONE>;
        using AL1FullLoadKernel = QuantBatchMatmulV3::MatmulAswKernelAL1FullLoad<
            DTYPE_X1, DTYPE_X2, uint64_t, int32_t, DTYPE_Y, CubeFormat::ND, CubeFormat::NZ, CubeFormat::ND, false,
            false, true, FusedOpType::NONE>;
        AscendC::Std::conditional_t<KERNEL_TEMPLATE_TYPE == QBMMV4_LUT_ASW, Asw, AL1FullLoadKernel> op;
        op.Init(tensors.x1, tensors.x2, tensors.bias, tensors.x2Scale, tensors.x1Scale, x2Table, tensors.y, userWS,
                &tilingData, &tPipe);
        op.Process();
    }
}
#endif

#endif

template <int TRANS, int QUANT_TYPE, int OPTION_ATTRS, int WEIGHTNZ, int SCALEBNZ, int KERNEL_TEMPLATE_TYPE>
__global__ __aicore__ void quant_batch_matmul_v4(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                 GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                 GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR x2_table, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(QBMMV4_USE_920_KERNEL)
    QuantBatchMatmulV4::Arch35::InvokeWeightQuantMatmulOpImpl920<TRANS, QUANT_TYPE, KERNEL_TEMPLATE_TYPE>(
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, workspace, tiling);
#elif !__FIXED_POINT_ONLY_CUBE_TO_L0C__
#if CMCT_PRETILE_INT8_INT8_BF16
    REGISTER_TILING_DEFAULT(qbmmv4_tiling::QuantBatchMatmulV3BasicAPITilingData);
    const QuantMatmulTensors tensors{x1, x2, bias, x1_scale, x2_scale, y};
    InvokeCmctPertileKernel<TRANS>(tensors, workspace, tiling);
#elif CMCT_PRETILE_INT4_INT4_ASYMMETRICAL
    REGISTER_TILING_DEFAULT(QuantBatchMatmulV3TilingData);
    if (QUANT_TYPE == QBMMV4_INT4_ASYMMETRICAL) {
        const QuantMatmulTensors tensors{x1, x2, bias, x1_scale, x2_scale, y};
        InvokeInt4AsymmetricPergroupKernel(tensors, y_scale, {x1_offset, x2_offset, y_offset}, workspace, tiling);
    }
#else
    REGISTER_TILING_DEFAULT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams);
    if constexpr (QUANT_TYPE == QBMMV4_PER_GROUP) {
        QuantBatchMatmulV4::Arch35::InvokeWeightQuantPergroupBlaze<WEIGHTNZ>(
            x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, workspace, tiling);
    } else if constexpr (QUANT_TYPE == QBMMV4_MX) {
        QuantBatchMatmulV4::Arch35::InvokeWeightQuantMxBlazeSwat<WEIGHTNZ, SCALEBNZ>(
            x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, y, workspace, tiling);
    }
#endif
#else
    const QuantMatmulTensors tensors{x1, x2, bias, x1_scale, x2_scale, y};
    // DAV_RESV X2 per-group: AIC+AIV coupled CMCT kernel. Unlike the LUT route it has no
    // user-workspace dependency, so it runs before the workspace guard. The FP32 multi-dim
    // scale always selects the UbDequant variant; y_scale (absent -> nullptr) enables the
    // requant epilogue inside BlockEpilogueX2PerGroup.
    if constexpr (KERNEL_TEMPLATE_TYPE == QBMMV4_X2_PERGROUP || KERNEL_TEMPLATE_TYPE == QBMMV4_X2_PERGROUP_AFULL ||
                  KERNEL_TEMPLATE_TYPE == QBMMV4_X2_PERGROUP_BFULL) {
        InvokeX2PerGroupCmctKernel<TRANS, KERNEL_TEMPLATE_TYPE>(tensors, y_scale, tiling);
    } else {
        GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
        if (userWS == nullptr) {
            return;
        }
        // 复用DequantBmm::QuantBatchMatmulV3TilingDataParams
        REGISTER_TILING_DEFAULT(DequantBmm::QuantBatchMatmulV3TilingDataParams);
        InvokeLutAswKernel<KERNEL_TEMPLATE_TYPE>(tensors, x2_table, userWS, tiling);
    }
#endif
}
