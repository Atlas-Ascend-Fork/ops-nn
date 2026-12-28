/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_batch_matmul_v3.cpp
 * \brief
 */

#include "../../inc/macro.h"

#include "quant_batch_matmul_v3_tiling_data.h"
#include "quant_batch_matmul_v3_apt_tiling_key.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

// Select each implementation once for both its headers and its dispatch.
#if QBMMV3_FIXED_POINT_ONLY
#if QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL
#define QBMMV3_CUBE_CMCT
#else
#define QBMMV3_CUBE_ASW
#endif
#elif defined(__NPU_ARCH__) && __NPU_ARCH__ == 9202
#if QBMMV3_IS_NON_MX_CUBE_ND_TPL
#define QBMMV3_CUBE_CMCT
#elif QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL
#define QBMMV3_CUBE_ASW
#endif
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201) && !defined(QBMMV3_SKIP_CUBE) && \
    (QBMMV3_IS_NON_MX_CUBE_ND_TPL || QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL)
#define QBMMV3_CUBE_BLAZE
#endif

// IterBatch also uses DEQ_SCALE_MUL from qbmm_cube_on_the_fly.h.
#if defined(QBMMV3_CUBE_ASW) || QBMMV3_FIXED_POINT_ONLY
#include "qbmm_cube_on_the_fly.h"
#endif
#ifdef QBMMV3_CUBE_ASW
#include "qbmm_cube_on_the_fly_al1_full_load.h"
#if QBMMV3_FIXED_POINT_ONLY
#include "qbmm_cube_on_the_fly_bl1_full_load.h"
#include "qbmm_cube_on_the_fly_abl1_full_load.h"
#endif
#endif
#if QBMMV3_FIXED_POINT_ONLY
#include "qbmm_cube_on_the_fly_iterbatch.h"
#include "quant_batch_matmul_v3_pergroup.h"
#endif
#if !defined(QBMMV3_SKIP_MIX) && !SUPPORT_MIX_TILING_KEY && defined(ORIG_DTYPE_SCALE) && \
    ((defined(DT_FLOAT) && ORIG_DTYPE_SCALE == DT_FLOAT) || (defined(DT_BF16) && ORIG_DTYPE_SCALE == DT_BF16))
#define QBMMV3_MIX_HIGH
#include "qbmm_mix_online_dynamic.h"
#include "qbmm_mix_online_dynamic_al1_full_load.h"
#endif
#define SUPPORT_PERTILE SUPPORT_PERBLOCK
#if SUPPORT_PERTILE
#include "qbmm_mix_pertile_cmct.h"
#endif
#ifdef QBMMV3_CUBE_CMCT
#include "qbmm_cube_basic_api_cmct.h"
#endif

#if !QBMMV3_FIXED_POINT_ONLY
#include "tensor_api/tensor.h"
#ifdef QBMMV3_CUBE_BLAZE
#include "qbmm_cube_tensor_api_blaze.h"
#endif
#if SUPPORT_MIX_TILING_KEY
#include "qbmm_mix_tensor_api_blaze.h"
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
    SUPPORT_NON_MX_STREAMK_TILING_KEY && !defined(QBMMV3_SKIP_STREAMK)
#define QBMMV3_PERTENSOR_STREAMK
#include "qbmm_pertensor_streamk_tensor_api_blaze.h"
#endif
#if QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_HIF4_DTYPE_TPL
#define QBMMV3_MX_BLAZE
#include "qbmm_mx_tensor_api_blaze.h"
#include "qbmm_mx_l0c_pingpong.h"
#include "qbmm_mx_streamk_tensor_api_blaze.h"
#endif
#endif

#ifdef IS_A4W4I
#include "qbmm_int4_to_int8_preprocess.h"
#endif

#ifdef __CCE_KT_TEST__
#define UT_STATIC static
#else
#define UT_STATIC
#endif

// if run with ttk without bias, can't get DTYPE_BIAS macro
#undef DTYPE_BIAS
#if QBMMV3_FIXED_POINT_ONLY || (defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8)
#define DTYPE_BIAS int32_t
#else
#define DTYPE_BIAS float
#endif

#undef ORIG_DTYPE_PERTOKEN_SCALE
#undef DTYPE_PERTOKEN_SCALE
#define ORIG_DTYPE_PERTOKEN_SCALE DT_FLOAT
#define DTYPE_PERTOKEN_SCALE float

using namespace AscendC;

#if defined(QBMMV3_CUBE_ASW) || defined(QBMMV3_MIX_HIGH) || QBMMV3_FIXED_POINT_ONLY
using namespace matmul;

#if defined(FORMAT_X1) && FORMAT_X1 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x1 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x1 = CubeFormat::ND;
#endif

#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x2 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x2 = CubeFormat::ND;
#endif

#if defined(FORMAT_Y) && FORMAT_Y == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_y = CubeFormat::NZ;
#else
constexpr CubeFormat format_y = CubeFormat::ND;
#endif
#endif

// DTYPE_LOC_LOCAL的使用场景是: scale 是 float/bfloat16，mix场景
// supportMmadS8S4平台还没有mix场景，这里可以不做修改。将来有mix场景的话，注意此处适配
#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
#define DTYPE_LOC_LOCAL int32_t
#else
#define DTYPE_LOC_LOCAL float
#endif

#if defined(ORIG_DTYPE_X2) && defined(DT_INT32) && ORIG_DTYPE_X2 == DT_INT32
#undef DTYPE_X2
#define DTYPE_X2 AscendC::int4b_t
#endif

#define QUANT_BMMV3_IMPL_CLASS(formatX1, formatX2, formatY, transposeX1, transposeX2, templateClass, ...)             \
    do {                                                                                                              \
        templateClass<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_PERTOKEN_SCALE, DTYPE_Y, formatX1, formatX2, \
                      formatY, transposeX1, transposeX2, DTYPE_LOC_LOCAL, __VA_ARGS__>                                \
            op;                                                                                                       \
        op.Init(x1, x2, scale, offset, bias, pertokenScale, y, user1, &tilingData, &tPipe);                           \
        op.Process();                                                                                                 \
    } while (0)

#ifdef QBMMV3_MX_BLAZE
#define QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                               \
    do {                                                                                                       \
        if ASCEND_IS_AIC {                                                                                     \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling); \
            QbmmMxTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>(       \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                           \
        }                                                                                                      \
    } while (0)

#define QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                       \
    do {                                                                                                             \
        if ASCEND_IS_AIC {                                                                                           \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData,   \
                                        tiling);                                                                     \
            QbmmMxWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>( \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                                 \
        }                                                                                                            \
    } while (0)

#define QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)              \
    do {                                                                                                           \
        if ASCEND_IS_AIC {                                                                                         \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData, \
                                        tiling);                                                                   \
            QbmmMxL0CPingpongWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout,   \
                                                         fullLoadMode>(x1, x2, scale, bias, pertokenScale, y,      \
                                                                       &tilingData);                               \
        }                                                                                                          \
    } while (0)

#define QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                             \
    do {                                                                                                            \
        if ASCEND_IS_AIC {                                                                                          \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
            QbmmMxL0CPingpongTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>( \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                                \
        }                                                                                                           \
    } while (0)

#define QUANT_BMMV3_MX_STREAMK_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                          \
    do {                                                                                                          \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData, tilingData, tiling); \
        QbmmMxStreamKBasicApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>(        \
            x1, x2, scale, bias, pertokenScale, y, user1, &tilingData);                                           \
    } while (0)
#endif

#if !QBMMV3_FIXED_POINT_ONLY
#define QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                              \
    do {                                                                                                             \
        if ASCEND_IS_AIC {                                                                                           \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);       \
            QbmmCubeTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                                    fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
        }                                                                                                            \
    } while (0)
#define QUANT_BMMV3_CUBE_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                  \
    do {                                                                                                               \
        if ASCEND_IS_AIC {                                                                                             \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData,     \
                                        tiling);                                                                       \
            QbmmCubeWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout,         \
                                                bLayout, cLayout, fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, \
                                                                                &tilingData);                          \
        }                                                                                                              \
    } while (0)
#define QUANT_BMMV3_MIX_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                          \
    do {                                                                                                        \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
        QbmmMixTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                               fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
    } while (0)
#define QUANT_BMMV3_MIX_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                   \
    do {                                                                                                               \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData,         \
                                    tiling);                                                                           \
        QbmmMixWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,     \
                                           cLayout, fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData); \
    } while (0)

// Non-MX per-tensor StreamK template dtype combinations are selected by
// SUPPORT_NON_MX_STREAMK_TILING_KEY in quant_batch_matmul_v3_apt_tiling_key.h.
#define QUANT_BMMV3_PERTENSOR_STREAMK_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                     \
    do {                                                                                                            \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData, tilingData, tiling);   \
        QbmmPertensorStreamKTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, \
                                            cLayout, fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, user1,    \
                                                                   &tilingData);                                    \
    } while (0)
#endif

// ASCEND_IS_NOT_AIV 等价于 (分离架构ASCEND_IS_AIC OR 耦合架构)
#ifdef QBMMV3_CUBE_CMCT
#define QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                                   \
    do {                                                                                                            \
        if ASCEND_IS_NOT_AIV {                                                                                      \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
            QbmmCubeBasicApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                                   fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
        }                                                                                                           \
    } while (0)
#endif

template <int TPL_ATRANS, int TPL_BTRANS, int TPL_BATCHMODE, int TPL_KERNELTYPE, int TPL_APILEVEL>
UT_STATIC __global__ __aicore__ void quant_batch_matmul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset,
                                                           GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
                                                           GM_ADDR workSpace, GM_ADDR tiling)
{
    if (workSpace == nullptr) {
        return;
    }
    // Keep this TPipe: its constructor sets and its destructor waits the M_MTE1 events 0/1/2,
    // which the CMCT kernels rely on (the X2 per-group kernel owns its L0 events on 6/7 itself).
    TPipe tPipe;
    GM_ADDR user1 = GetUserWorkspace(workSpace);
    if (user1 == nullptr) {
        return;
    }

    REGISTER_NONE_TILING;
    constexpr bool transA = static_cast<bool>(TPL_ATRANS);
    constexpr bool transB = static_cast<bool>(TPL_BTRANS);
#if !QBMMV3_FIXED_POINT_ONLY
    using TeALayout = AscendC::Std::conditional_t<transA, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
    using TeBLayout = AscendC::Std::conditional_t<transB, asc::te::zn_layout_ptn, asc::te::nz_layout_ptn>;
#else
    using TeBLayout = AscendC::Std::conditional_t<transB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
#endif
#endif
#if defined(QBMMV3_CUBE_CMCT) || SUPPORT_PERTILE
    using CmctALayout = AscendC::Std::conditional_t<transA, Cmct::Gemm::layout::ColumnMajor,
                                                    Cmct::Gemm::layout::RowMajor>;
#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
    using CmctBLayout = AscendC::Std::conditional_t<transB, Cmct::Gemm::layout::Zn, Cmct::Gemm::layout::Nz>;
#else
    using CmctBLayout = AscendC::Std::conditional_t<transB, Cmct::Gemm::layout::ColumnMajor,
                                                    Cmct::Gemm::layout::RowMajor>;
#endif
#endif

#ifdef IS_A4W4I
#if defined(ORIG_DTYPE_SCALE) && (ORIG_DTYPE_SCALE == DT_UINT64 || ORIG_DTYPE_SCALE == DT_INT64)
    GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
    uint64_t m = tilingData.matmulTiling.m;
    uint64_t n = tilingData.matmulTiling.n;
    uint64_t k = tilingData.matmulTiling.k;
    uint64_t batchC = tilingData.params.batchC;
#else
    GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
    uint64_t m = tilingData.matmulTiling.M;
    uint64_t n = tilingData.matmulTiling.N;
    uint64_t k = tilingData.matmulTiling.Ka;
    uint64_t batchC = tilingData.params.batchC;
#endif
    if ASCEND_IS_AIV {
        QbmmInt4ToInt8Preprocess preprocessOp;
        preprocessOp.Init(x1, x2, user1, tPipe, m, n, k, batchC);
        preprocessOp.Process();
        tPipe.Reset();
    }
    x1 = user1;
    x2 = user1 + DequantBmm::Align(batchC * m * k * sizeof(int8_t), ALIGN_SIZE_128);
    SyncAll<false>();
#endif

#if SUPPORT_MIX_TILING_KEY
    if constexpr (TPL_APILEVEL == TPL_API_LEVEL_BLAZE &&
                  (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_MMAPI ||
                   TPL_KERNELTYPE == TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI)) {
        constexpr uint64_t fullLoadMode = TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_MMAPI ? 0 :
                                                                                          Blaze::Gemm::A_FULL_LOAD_MODE;
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH) {
            QUANT_BMMV3_MIX_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn,
                                                                fullLoadMode);
        } else if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
            QUANT_BMMV3_MIX_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, fullLoadMode);
        }
    }
#elif defined(QBMMV3_MIX_HIGH)
    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH && TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Batch Mode = WITH_BATCH;
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_MMAPI) {                     // Kernel Type = 2;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QUANT_BMMV3_IMPL_CLASS(format_x1, format_x2, format_y, transA, transB,
                                   QuantBatchMatmulV3::QuantBmmPertokenRegbaseKernel,
                                   QuantBatchMatmulV3::QuantBmmAswBlock, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG);
        }
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI) { // Kernel Type = 3;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QUANT_BMMV3_IMPL_CLASS(format_x1, format_x2, format_y, transA, transB,
                                   QuantBatchMatmulV3::QuantBmmPertokenAL1FullLoad,
                                   QuantBatchMatmulV3::QuantBmmAswBlock, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG);
        }
    }
#endif

#ifdef QBMMV3_MX_BLAZE
    if constexpr (TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
        constexpr bool isPingPong = TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG ||
                                    TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG;
        constexpr bool isRegular = TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI ||
                                   TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI;
        constexpr bool isAFullLoad = TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI ||
                                     TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG;
        constexpr uint64_t fullLoadMode = isAFullLoad ? Blaze::Gemm::A_FULL_LOAD_MODE : 0;
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH) {
            if constexpr (isRegular) {
                QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn,
                                                              fullLoadMode);
            } else if constexpr (isPingPong) {
                QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn,
                                                                     fullLoadMode);
            } else if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI) {
                QUANT_BMMV3_MX_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, 0);
            }
        } else if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
            if constexpr (isRegular) {
                QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, fullLoadMode);
            } else if constexpr (isPingPong) {
                QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, fullLoadMode);
            }
        }
    }
#endif
#ifdef QBMMV3_PERTENSOR_STREAMK
    // Non-MX per-tensor StreamK uses the no-batch tiling key; keep it outside the legacy with-batch dispatch.
    if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH && TPL_KERNELTYPE == TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI &&
                  TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
        QUANT_BMMV3_PERTENSOR_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, 0);
    }
#endif
#ifdef QBMMV3_CUBE_BLAZE
    if constexpr (TPL_APILEVEL == TPL_API_LEVEL_BLAZE &&
                  (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI ||
                   TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI)) {
        constexpr uint64_t fullLoadMode = TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI ?
                                              0 :
                                              Blaze::Gemm::A_FULL_LOAD_MODE;
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH) {
            QUANT_BMMV3_CUBE_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn,
                                                                 fullLoadMode);
        } else if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
            QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayout, asc::te::nd_ext_layout_ptn, fullLoadMode);
        }
    }
#endif

#define QBMM_QUANT_GB_IMPL_CLASS(xLayout, wLayout, yLayout)                                                           \
    do {                                                                                                              \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);            \
        QbmmCmctPertileKernel<DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_SCALE, float, DTYPE_Y, xLayout, wLayout, yLayout, \
                              DTYPE_LOC_LOCAL>(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData);            \
    } while (0)

#if SUPPORT_PERTILE
    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH && TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_CUSTOM_MM &&
                  TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Batch Mode = WITH_BATCH; Kernel Type = 4;
        QBMM_QUANT_GB_IMPL_CLASS(CmctALayout, CmctBLayout, Cmct::Gemm::layout::RowMajorAlign);
    }
#endif

#if QBMMV3_FIXED_POINT_ONLY
    // high api iterbatch
    if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_BMMAPI && TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
        QuantBatchMatmulV3::QbmmIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1,
                                                format_x2, format_y, transA, transB, MM_CFG_MULTI_BATCH>
            op;
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
        op.Process();
    }
    if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT &&
                  TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
        QuantBatchMatmulV3::QbmmIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1,
                                                format_x2, format_y, transA, transB, MM_CFG_MULTI_BATCH_NO_BATCH_OUT>
            op;
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
        op.Process();
    }

    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::NONE_FULL_LOAD_MODE>(
            x1, x2, scale, bias, y, tilingData);
    }
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::A_FULL_LOAD_MODE>(
            x1, x2, scale, bias, y, tilingData);
    }
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::B_FULL_LOAD_MODE>(
            x1, x2, scale, bias, y, tilingData);
    }

    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32 && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::NONE_FULL_LOAD_MODE, true>(
            x1, x2, scale, bias, y, tilingData);
    }
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_AFULL &&
                  TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::A_FULL_LOAD_MODE, true>(
            x1, x2, scale, bias, y, tilingData);
    }
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_BFULL &&
                  TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupCmctKernel<DTYPE_X2, transB, Cmct::Gemm::B_FULL_LOAD_MODE, true>(
            x1, x2, scale, bias, y, tilingData);
    }
#endif

#if defined(QBMMV3_CUBE_CMCT) || defined(QBMMV3_CUBE_ASW)
    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
#ifdef QBMMV3_CUBE_CMCT
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 0;
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayout, Cmct::Gemm::layout::RowMajorAlign, 0);
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 1;
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayout, Cmct::Gemm::layout::RowMajorAlign,
                                             Cmct::Gemm::A_FULL_LOAD_MODE);
        }
#if QBMMV3_FIXED_POINT_ONLY
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayout, Cmct::Gemm::layout::RowMajorAlign,
                                             Cmct::Gemm::B_FULL_LOAD_MODE);
        }
#endif
#else
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Kernel Type = 0;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            MatMulASWKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1, format_x2, format_y,
                            transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Kernel Type = 1;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelAL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                           format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
#if QBMMV3_FIXED_POINT_ONLY
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelABL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                            format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelBL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                           format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
#endif
#endif
    }
#endif
}
