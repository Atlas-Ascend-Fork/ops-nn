/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file conv2d_v2_tilingkey.h
 * \brief
 */

#ifndef CONV2D_V2_TILINGKEY_H
#define CONV2D_V2_TILINGKEY_H

#ifndef CONV_TILINGKEY_H
#include "../../common/arch35/conv_tilingkey.h"
#endif
#include "conv2d_v2_inner_batch_tilingkey.h"

namespace Conv2DV2Key {
using namespace ConvKey;

ASCENDC_TPL_ARGS_DECL(
    Conv2DV2,
    ASCENDC_TPL_UINT_DECL(FmapTiling, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1,
                          CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0, CONV_FMAP_TILING_OTHER),
    ASCENDC_TPL_UINT_DECL(WeightTiling, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1,
                          CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0, CONV_WEIGHT_TILING_OTHER),
    ASCENDC_TPL_UINT_DECL(L1PingPong, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE,
                          CONV_L1_PINGPONG_AL1_OPEN, CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),
    ASCENDC_TPL_UINT_DECL(L0PingPong, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE,
                          CONV_L0_PINGPONG_AL0_OPEN, CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),
    ASCENDC_TPL_UINT_DECL(OutputOrder, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE,
                          CONV_OUTPUT_ORDER_M_MODE),
    ASCENDC_TPL_UINT_DECL(GroupType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV,
                          CONV_GROUP_TYPE_ORI_GROUP_CONV, CONV_GROUP_TYPE_OPT_GROUP_CONV,
                          CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV),
    ASCENDC_TPL_UINT_DECL(EnableSmallChannel, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE,
                          CONV_ENABLE_SMALL_CHANNEL_OPEN),
    ASCENDC_TPL_UINT_DECL(WeightUbTrans, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE,
                          CONV_WEIGHT_UB_TRANS_OPEN),
    ASCENDC_TPL_UINT_DECL(FmapCopyMode, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE,
                          CONV_FMAP_DMA_MODE),
    ASCENDC_TPL_UINT_DECL(InnerBatch, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE,
                          CONV_INNER_BATCH_KERNEL_1X1_MULTI, CONV_INNER_BATCH_MULTI),
    ASCENDC_TPL_UINT_DECL(BatchOne, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_MULTI_BATCH, CONV_ONE_BATCH),
    ASCENDC_TPL_UINT_DECL(NoPad, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_HAS_PAD, CONV_NO_PAD),
    ASCENDC_TPL_UINT_DECL(SmallWeight, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_NOT_SMALL_WEIGHT,
                          CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0),
    ASCENDC_TPL_UINT_DECL(SmallKernel, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_NOT_SMALL_KERNEL, CONV_SMALL_KERNEL,
                          CONV_SMALL_KERNEL_FM_PARTLOAD, CONV_SMALL_KERNEL_WEIGHT_PARTLOAD),
    ASCENDC_TPL_UINT_DECL(IsASWT, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE, CONV_ASWT_ENABLE),
    ASCENDC_TPL_UINT_DECL(ConvToL1, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE,
                          CONV_TO_L1_ENABLE_WEIGHT_BY_PASS, CONV_TO_L1_ENABLE_L1, CONV_TO_L1_ENABLE_TILING_KH));

#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z || FORMAT_FILTER == FORMAT_FRACTAL_Z_C04)
#define CONV2D_SMALL_KERNEL_NCHW_SEL()
#else
#define CONV2D_SMALL_KERNEL_NCHW_SEL()                                                                               \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                        \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                    \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                           \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        CONV_ASWT_SEL() ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, 0),                                      \
        ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, 0),                                                         \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, CONV_SMALL_KERNEL),                                   \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE)
#endif

// Small kernel with weight partially loaded in L1 (dedicated key, decided first in
// GetSmallKernelVal). FRACTAL_Z builds only — matching the kernel's block loader (the
// [k1][n1][n0][k0] slice copy; C04 is rejected by IsSmallKernelBlocked on the host side,
// so registering C04 instances would be dead code). NOT gated on __DAV_35_FAMILY__:
// op_host includes this header without the device macro, and an arch-gated SEL would
// leave the host key table empty while the tiling still emits the key.
// SmallWeight is pinned for this key (it needs kBL1 < full K and/or nBL1 < singleCoreCo); the
// L0B full-load cross-cut lives in the SmallKernel SELs that dispatch to the small_case_opt pipelines.
#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_HEAD_SEL()                                                               \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1,                         \
                             CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0, CONV_FMAP_TILING_OTHER),                      \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0,          \
                             CONV_WEIGHT_TILING_OTHER),                                                              \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN)

// Non-folded key: every output order / group type / batch-one combination the host
// may emit when InnerBatch == SINGLE.
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()                                                                    \
    CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_HEAD_SEL(),                                                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE), \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV,                            \
                             CONV_GROUP_TYPE_OPT_GROUP_CONV),                                                        \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, CONV_MULTI_BATCH, CONV_ONE_BATCH),                       \
        ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, CONV_HAS_PAD, CONV_NO_PAD),                                 \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, CONV_SMALL_KERNEL_WEIGHT_PARTLOAD),                   \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE),                                        \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE)

// Folded key: InnerBatch > 1 (M-mode NORMAL conv). The fmap may be fully resident
// (FULLLOAD_AL1) or streamed over Cin (ONLY_M / OTHER => SPLIT); the fold kernel supports
// both, so all reachable FmapTiling values are registered. The remaining constraints
// mirror CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL on the M-mode / NORMAL-conv / multi-batch
// subspace.
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_IB_SEL()                                                                 \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1,                         \
                             CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0, CONV_FMAP_TILING_OTHER),                      \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0,          \
                             CONV_WEIGHT_TILING_OTHER),                                                              \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_KERNEL_1X1_MULTI,                     \
                             CONV_INNER_BATCH_MULTI),                                                                \
        ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, CONV_MULTI_BATCH),                                       \
        ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, CONV_HAS_PAD, CONV_NO_PAD),                                 \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, CONV_SMALL_KERNEL_WEIGHT_PARTLOAD),                   \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE),                                        \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE)
#else
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_IB_SEL()
#endif

// FM-partload + innerBatch fold: fmap K not fully resident, weight fully resident.
// The FmapTiling=OTHER variant is already covered by the generic innerBatch BL1-full
// SEL; this adds the missing ONLY_M + WEIGHT_FULLLOAD_BL1 combination (reachable when
// the fold group covers the whole singleCoreBatch).
#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
#define CONV2D_SMALL_KERNEL_FM_PARTLOAD_IB_SEL()                                                                     \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0),             \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                    \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_KERNEL_1X1_MULTI,                     \
                             CONV_INNER_BATCH_MULTI),                                                                \
        ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, CONV_MULTI_BATCH),                                       \
        ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, CONV_HAS_PAD, CONV_NO_PAD),                                 \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, CONV_SMALL_KERNEL_FM_PARTLOAD),                       \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE),                                        \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE)
#else
#define CONV2D_SMALL_KERNEL_FM_PARTLOAD_IB_SEL()
#endif

#define CONV2D_CONV_TO_L1_SEL()                                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1,                         \
                             CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0, CONV_FMAP_TILING_OTHER),                      \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1,                     \
                             CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0, CONV_WEIGHT_TILING_OTHER),                  \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),                           \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV,                            \
                             CONV_GROUP_TYPE_ORI_GROUP_CONV, CONV_GROUP_TYPE_OPT_GROUP_CONV),                        \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, 0), ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, 0), \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, CONV_NOT_SMALL_KERNEL),                               \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE),                                        \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, CONV_TO_L1_DISABLE, CONV_TO_L1_ENABLE_WEIGHT_BY_PASS,    \
                             CONV_TO_L1_ENABLE_L1, CONV_TO_L1_ENABLE_TILING_KH)

#define CONV2D_COMMON_C04_TPL_UINT_SEL()                                                            \
    ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),       \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),             \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),             \
        CONV_ASWT_SEL()                                                                             \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()                                                     \
    ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),       \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),             \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),             \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                        \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#if !defined(CONV_TPL_ASWT_DISABLE) && ((!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) || \
                                        (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)))
#define CONV2D_ASWT_EN_SEL_REG 1
#else
#define CONV2D_ASWT_EN_SEL_REG 0
#endif

#define CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()                                                   \
    ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_OPEN), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),      \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),            \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),            \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                       \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_ONLY_MN_FULLLOAD_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ONLY_MN_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_SEL()

#define CONV2D_NO_FULLLOAD_AL0_OPEN_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_NO_FULLLOAD_AL0_OPEN_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_NO_FULLLOAD_AL0_OPEN_ASWT_EN_SEL()                                                                    \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_NO_FULLLOAD_AL0_OPEN_ASWT_EN_SEL()
#endif

#define CONV2D_NO_FULLLOAD_BL0_OPEN_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_NO_FULLLOAD_BL0_OPEN_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_NO_FULLLOAD_BL0_OPEN_ASWT_EN_SEL()                                                                    \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_NO_FULLLOAD_BL0_OPEN_ASWT_EN_SEL()
#endif

#define CONV2D_NO_FULLLOAD_ALL_OPEN_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_NO_FULLLOAD_ALL_OPEN_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_NO_FULLLOAD_ALL_OPEN_ASWT_EN_SEL()                                                                    \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_NO_FULLLOAD_ALL_OPEN_ASWT_EN_SEL()
#endif

#define CONV2D_ONLY_AL1_FULLLOAD_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ONLY_AL1_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_ONLY_AL1_FULLLOAD_ASWT_EN_SEL()                                                                        \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                                \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                         \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                            \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_BL1_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                             \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                            \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),               \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                         \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                               \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                               \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                           \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_ONLY_AL1_FULLLOAD_ASWT_EN_SEL()
#endif

#define CONV2D_ONLY_BL1_FULLLOAD_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ONLY_BL1_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_ONLY_BL1_FULLLOAD_ASWT_EN_SEL()                                                                        \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                                \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                                \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                     \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                             \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                            \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),               \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                         \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                               \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                               \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                           \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_ONLY_BL1_FULLLOAD_ASWT_EN_SEL()
#endif

#define CONV2D_ABL1_FULLLOAD_M_FIRST_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ABL1_FULLLOAD_M_FIRST_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if CONV2D_ASWT_EN_SEL_REG
#define CONV2D_ABL1_FULLLOAD_M_FIRST_ASWT_EN_SEL()                                                                   \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                        \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                    \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                           \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                            \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_ENABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)
#else
#define CONV2D_ABL1_FULLLOAD_M_FIRST_ASWT_EN_SEL()
#endif

#define CONV2D_ABL1_FULLLOAD_N_FIRST_SEL()                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ABL1_FULLLOAD_N_FIRST_SEL(), \
        CONV2D_COMMON_C04_TPL_UINT_NOASWT_SEL()

#if (!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) || \
    (defined(ORIG_DTYPE_X) &&                                      \
     ((ORIG_DTYPE_X == DT_FLOAT16) || (ORIG_DTYPE_X == DT_BF16) || (ORIG_DTYPE_X == DT_FLOAT)))
#define CONV2D_ONLY_MN_FULLLOAD_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ONLY_MN_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_NO_FULLLOAD_AL0_OPEN_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_NO_FULLLOAD_AL0_OPEN_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_NO_FULLLOAD_BL0_OPEN_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_NO_FULLLOAD_BL0_OPEN_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_NO_FULLLOAD_ALL_OPEN_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_NO_FULLLOAD_ALL_OPEN_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_ONLY_AL1_FULLLOAD_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ONLY_AL1_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_ONLY_BL1_FULLLOAD_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ONLY_BL1_FULLLOAD_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_ABL1_FULLLOAD_M_FIRST_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ABL1_FULLLOAD_M_FIRST_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()

#define CONV2D_ABL1_FULLLOAD_N_FIRST_MIXCORE_SEL()                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_ABL1_FULLLOAD_N_FIRST_SEL(), \
        CONV2D_COMMON_C04_MIXCORE_TPL_UINT_SEL()
#else
#define CONV2D_ONLY_MN_FULLLOAD_MIXCORE_SEL()
#define CONV2D_NO_FULLLOAD_AL0_OPEN_MIXCORE_SEL()
#define CONV2D_NO_FULLLOAD_BL0_OPEN_MIXCORE_SEL()
#define CONV2D_NO_FULLLOAD_ALL_OPEN_MIXCORE_SEL()
#define CONV2D_ONLY_AL1_FULLLOAD_MIXCORE_SEL()
#define CONV2D_ONLY_BL1_FULLLOAD_MIXCORE_SEL()
#define CONV2D_ABL1_FULLLOAD_M_FIRST_MIXCORE_SEL()
#define CONV2D_ABL1_FULLLOAD_N_FIRST_MIXCORE_SEL()
#endif

#define CONV2D_OPT_GROUP_SEL()                                                                          \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV_COMMON_OPT_GROUP_SEL(),                 \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),           \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                 \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                 \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                            \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

// simplified depthwise conv2d tilingKey SEL
#if (!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) || \
    (defined(ORIG_DTYPE_X) && (ORIG_DTYPE_X == DT_FLOAT16 || ORIG_DTYPE_X == DT_BF16 || ORIG_DTYPE_X == DT_FLOAT))
#define CONV2D_OPT_GROUP_SIMPLIFIED_SEL()                                                                             \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                            \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                                \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                            \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_OPEN, CONV_L1_PINGPONG_ALL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN,  \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                   \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                             \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV),              \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),               \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                         \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                               \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                               \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#else
#define CONV2D_OPT_GROUP_SIMPLIFIED_SEL()
#endif
#define CONV2D_ORI_GROUP_SEL()                                                                          \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_COMMON_ORI_GROUP_SEL(),                     \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),           \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                 \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                 \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                            \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_OPT_GROUP_PRELOAD_SEL()                                                                                \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                            \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1, CONV_FMAP_TILING_OTHER), \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                     \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_OPEN),                             \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN,  \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                   \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE),  \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_OPT_GROUP_CONV),                         \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),               \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                         \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                               \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                               \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                                          \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

// Weight Ub Trans Mode TilingKey SEL
#if (!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) ||                                             \
    (defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW && \
     ((defined(FORMAT_Y) && FORMAT_Y == FORMAT_NCHW) || (defined(FORMAT_Y0) && FORMAT_Y0 == FORMAT_NCHW)))

#define CONV2D_COMMON_WEIGHT_UB_SEL()                                                                   \
    ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                  \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_OPEN),            \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                 \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                 \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)

#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL()                                                              \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                   \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0),     \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0), \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_BL1_OPEN),                    \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_OPEN),                    \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                    \
        CONV2D_COMMON_WEIGHT_UB_SEL()                                                                        \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
    (defined(ORIG_DTYPE_X) &&                                                  \
     ((ORIG_DTYPE_X == DT_FLOAT16) || (ORIG_DTYPE_X == DT_BF16) || (ORIG_DTYPE_X == DT_FLOAT)))
#define CONV2D_WEIGHT_UB_FULL_MN_TILING_STRUCT_SEL() \
    , ASCENDC_TPL_TILING_STRUCT_SEL(Ops::NN::Conv2dV2::Conv2DMNFullLoadKPartialTiling)
#else
#define CONV2D_WEIGHT_UB_FULL_MN_TILING_STRUCT_SEL()
#endif

#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_KERNEL_SEL()                                                       \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                   \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0),     \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0), \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_OPEN),                    \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_OPEN),                    \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),                    \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                   \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),      \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_OPEN),                 \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                      \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                      \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)                                 \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT) CONV2D_WEIGHT_UB_FULL_MN_TILING_STRUCT_SEL()

#define CONV2D_WEIGHT_UB_ONLY_AL1_FULLLOAD_SEL()                                                                      \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                            \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                         \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                            \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_BL1_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE),  \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_UB_NO_FULLLOAD_AL0_OPEN_SEL()                                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                           \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE), \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_UB_NO_FULLLOAD_BL0_OPEN_SEL()                                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                           \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE), \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_UB_NO_FULLLOAD_ALL_OPEN_SEL()                                                                  \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                           \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                               \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_OPEN),                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE), \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_5HD_ONLY_BL1_FULLLOAD_SEL()                                                                     \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                            \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                                \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                     \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE),  \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_M_FIRST_SEL()                                                                \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                           \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                        \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                    \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                           \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE), \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_N_FIRST_SEL()                                                                 \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),                                                            \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                                \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                            \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN), \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN,  \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                   \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE, CONV_OUTPUT_ORDER_M_MODE),  \
        CONV2D_COMMON_WEIGHT_UB_SEL() CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT)

#else
#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL()
#define CONV2D_WEIGHT_UB_FULL_MN_TILING_STRUCT_SEL()
#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_KERNEL_SEL()
#define CONV2D_WEIGHT_UB_ONLY_AL1_FULLLOAD_SEL()
#define CONV2D_WEIGHT_UB_NO_FULLLOAD_AL0_OPEN_SEL()
#define CONV2D_WEIGHT_UB_NO_FULLLOAD_BL0_OPEN_SEL()
#define CONV2D_WEIGHT_UB_NO_FULLLOAD_ALL_OPEN_SEL()
#define CONV2D_WEIGHT_5HD_ONLY_BL1_FULLLOAD_SEL()
#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_M_FIRST_SEL()
#define CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_N_FIRST_SEL()
#endif

// Fmap DMA Mode TilingKey SEL
#define CONV2D_COMMON_DMA_SEL()                                                                                        \
    ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV, CONV_GROUP_TYPE_ORI_GROUP_CONV), \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),                \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                          \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_DMA_MODE),                                   \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                                \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE)

#define CONV2D_DMA_L1_FULLLOAD_L0B_CLOSE_SEL()                                                                        \
    ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                             \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),                     \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                            \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN), \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),                            \
        CONV2D_COMMON_DMA_SEL()                                                                                       \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_DMA_L1_FULLLOAD_ONLY_L0B_OPEN_SEL()                                                \
    ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),         \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1), \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),        \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN),         \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),        \
        CONV2D_COMMON_DMA_SEL()                                                                   \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_DMA_L1_FULLLOAD_ALL_OPEN_SEL()                                                     \
    ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),         \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1), \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),        \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_OPEN),         \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),        \
        CONV2D_COMMON_DMA_SEL()                                                                   \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

// IterOrder moved to runtime: BL1_NO_FULLLOAD N_FIRST segment split by FmapTiling to avoid
// duplicated keys with this segment and DMA_L1_FULLLOAD segments (fmp=FULLLOAD_AL1+weight=BL1)
#define CONV2D_DMA_AL1_NO_FULLLOAD_M_FIRST_SEL()                                                                    \
    ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_OTHER),                                  \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1,                    \
                             CONV_WEIGHT_TILING_OTHER),                                                             \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                          \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN, CONV_L0_PINGPONG_BL0_OPEN, \
                             CONV_L0_PINGPONG_ALL_OPEN),                                                            \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),                          \
        CONV2D_COMMON_DMA_SEL()                                                                                     \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_DMA_BL1_NO_FULLLOAD_N_FIRST_SEL()                                                                     \
    ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),                            \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_OTHER),                           \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE),                           \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN), \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),                           \
        CONV2D_COMMON_DMA_SEL()                                                                                      \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#define CONV2D_ABL1_FULLLOAD_DB_OPEN_SEL()                                                              \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                  \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1),           \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1),       \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_AL1_OPEN),               \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_AL0_OPEN),               \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_M_MODE),               \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),              \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE), \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),           \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                 \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                 \
        CONV_ASWT_SEL()                                                                                 \
            CONV2D_SCALAR_OPT_SEL(CONV_NOT_SMALL_WEIGHT, CONV_FULLLOAD_KL1_NL0, CONV_WEIGHT_SMALLER_THAN_BL0)

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
// Tiling key of the smallkernel for this chip. The selections are listed explicitly because the common
// CONV2D_SCALAR_OPT_SEL macro does not include this chip. The SmallKernel value is passed in by sk and the ConvToL1
// value by ct: the cut-k template (khConv) keeps the SmallKernel value of full_load and is told apart by
// ConvToL1 = CONV_TO_L1_ENABLE_TILING_KH.
#if defined(FORMAT_FILTER) && (FORMAT_FILTER == FORMAT_FRACTAL_Z)
#define CONV2D_SMALL_KERNEL_5162_BODY(sk, ct)                                                                        \
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),                                                               \
        ASCENDC_TPL_UINT_SEL(FmapTiling, ASCENDC_TPL_UI_LIST, CONV_FMAP_TILING_FULLLOAD_AL1,                         \
                             CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0, CONV_FMAP_TILING_OTHER),                      \
        ASCENDC_TPL_UINT_SEL(WeightTiling, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_TILING_FULLLOAD_BL1,                     \
                             CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0, CONV_WEIGHT_TILING_OTHER),                  \
        ASCENDC_TPL_UINT_SEL(L1PingPong, ASCENDC_TPL_UI_LIST, CONV_L1_PINGPONG_ALL_CLOSE, CONV_L1_PINGPONG_AL1_OPEN, \
                             CONV_L1_PINGPONG_BL1_OPEN, CONV_L1_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(L0PingPong, ASCENDC_TPL_UI_LIST, CONV_L0_PINGPONG_ALL_CLOSE, CONV_L0_PINGPONG_AL0_OPEN, \
                             CONV_L0_PINGPONG_BL0_OPEN, CONV_L0_PINGPONG_ALL_OPEN),                                  \
        ASCENDC_TPL_UINT_SEL(OutputOrder, ASCENDC_TPL_UI_LIST, CONV_OUTPUT_ORDER_HW_MODE),                           \
        ASCENDC_TPL_UINT_SEL(GroupType, ASCENDC_TPL_UI_LIST, CONV_GROUP_TYPE_NORMAL_CONV),                           \
        ASCENDC_TPL_UINT_SEL(EnableSmallChannel, ASCENDC_TPL_UI_LIST, CONV_ENABLE_SMALL_CHANNEL_CLOSE),              \
        ASCENDC_TPL_UINT_SEL(WeightUbTrans, ASCENDC_TPL_UI_LIST, CONV_WEIGHT_UB_TRANS_CLOSE),                        \
        ASCENDC_TPL_UINT_SEL(FmapCopyMode, ASCENDC_TPL_UI_LIST, CONV_FMAP_LOAD3D_MODE),                              \
        ASCENDC_TPL_UINT_SEL(InnerBatch, ASCENDC_TPL_UI_LIST, CONV_INNER_BATCH_SINGLE),                              \
        ASCENDC_TPL_UINT_SEL(BatchOne, ASCENDC_TPL_UI_LIST, 0), ASCENDC_TPL_UINT_SEL(NoPad, ASCENDC_TPL_UI_LIST, 0), \
        ASCENDC_TPL_UINT_SEL(SmallWeight, ASCENDC_TPL_UI_LIST, 0),                                                   \
        ASCENDC_TPL_UINT_SEL(SmallKernel, ASCENDC_TPL_UI_LIST, sk),                                                  \
        ASCENDC_TPL_UINT_SEL(IsASWT, ASCENDC_TPL_UI_LIST, CONV_ASWT_DISABLE),                                        \
        ASCENDC_TPL_UINT_SEL(ConvToL1, ASCENDC_TPL_UI_LIST, ct)

#define CONV2D_SMALL_KERNEL_5162_SEL() CONV2D_SMALL_KERNEL_5162_BODY(CONV_SMALL_KERNEL, CONV_TO_L1_DISABLE)

#define CONV2D_SMALL_KERNEL_5162_WP_SEL() \
    CONV2D_SMALL_KERNEL_5162_BODY(CONV_SMALL_KERNEL_WEIGHT_PARTLOAD, CONV_TO_L1_DISABLE)

#define CONV2D_SMALL_KERNEL_5162_FM_SEL() \
    CONV2D_SMALL_KERNEL_5162_BODY(CONV_SMALL_KERNEL_FM_PARTLOAD, CONV_TO_L1_DISABLE)

// Cut-k template (khConv) of this chip. SmallKernel keeps CONV_SMALL_KERNEL (the 2-bit field tops at 3), so the
// template is told apart from full_load by ConvToL1 = CONV_TO_L1_ENABLE_TILING_KH and dispatched to
// CutKPipeline5162 by (SmallKernel, ConvToL1).
#define CONV2D_SMALL_KERNEL_5162_CK_SEL() CONV2D_SMALL_KERNEL_5162_BODY(CONV_SMALL_KERNEL, CONV_TO_L1_ENABLE_TILING_KH)
#else
#define CONV2D_SMALL_KERNEL_5162_SEL()
#define CONV2D_SMALL_KERNEL_5162_WP_SEL()
#define CONV2D_SMALL_KERNEL_5162_FM_SEL()
#define CONV2D_SMALL_KERNEL_5162_CK_SEL()
#endif
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(CONV2D_CONV_TO_L1_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_5162_SEL()),
                ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_5162_WP_SEL()),
                ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_5162_FM_SEL()),
                ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_5162_CK_SEL()), );
#else
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_MN_FULLLOAD_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_AL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_AL0_OPEN_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_BL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_BL0_OPEN_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_ALL_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_ALL_OPEN_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_AL1_FULLLOAD_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_AL1_FULLLOAD_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_BL1_FULLLOAD_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_BL1_FULLLOAD_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_M_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_M_FIRST_ASWT_EN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_NCHW_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_IB_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_SMALL_KERNEL_FM_PARTLOAD_IB_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_MN_FULLLOAD_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_AL0_OPEN_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_BL0_OPEN_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_ALL_OPEN_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_AL1_FULLLOAD_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_BL1_FULLLOAD_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_M_FIRST_MIXCORE_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_DB_OPEN_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_OPT_GROUP_SIMPLIFIED_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_OPT_GROUP_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_ORI_GROUP_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_OPT_GROUP_PRELOAD_SEL()), ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_KERNEL_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_ONLY_AL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_NO_FULLLOAD_AL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_NO_FULLLOAD_BL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_NO_FULLLOAD_ALL_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_5HD_ONLY_BL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_M_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_5HD_ABL1_FULLLOAD_N_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV2D_DMA_L1_FULLLOAD_L0B_CLOSE_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),
                         CONV2D_DMA_L1_FULLLOAD_ONLY_L0B_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO), CONV2D_DMA_L1_FULLLOAD_ALL_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),
                         CONV2D_DMA_AL1_NO_FULLLOAD_M_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_AUTO),
                         CONV2D_DMA_BL1_NO_FULLLOAD_N_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_UB_ONLY_AL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_UB_NO_FULLLOAD_AL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_UB_NO_FULLLOAD_BL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_UB_NO_FULLLOAD_ALL_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_5HD_ONLY_BL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_5HD_ABL1_FULLLOAD_M_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV2D_INNER_BATCH_WEIGHT_5HD_ABL1_FULLLOAD_N_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_INNER_BATCH_ONLY_MN_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         CONV_INNER_BATCH_NO_FULLLOAD_AL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         CONV_INNER_BATCH_NO_FULLLOAD_BL0_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         CONV_INNER_BATCH_NO_FULLLOAD_ALL_OPEN_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_INNER_BATCH_ONLY_AL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), CONV_INNER_BATCH_ONLY_BL1_FULLLOAD_SEL()),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         CONV_INNER_BATCH_ABL1_FULLLOAD_M_FIRST_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_ONLY_WEIGHT_FULLLOAD_L0_ALLCLOSE_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_ONLY_MN_FULLLOAD_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_NO_FULLLOAD_AL0_OPEN_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_NO_FULLLOAD_BL0_OPEN_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_NO_FULLLOAD_ALL_OPEN_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_ONLY_AL1_FULLLOAD_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_ONLY_BL1_FULLLOAD_ENABLE_C04_SEL()),
    ASCENDC_TPL_ARGS_SEL(CONV_INNER_BATCH_ABL1_FULLLOAD_M_FIRST_ENABLE_C04_SEL()));
#endif

} // namespace Conv2DV2Key

#endif // CONV2D_V2_TILINGKEY_H
