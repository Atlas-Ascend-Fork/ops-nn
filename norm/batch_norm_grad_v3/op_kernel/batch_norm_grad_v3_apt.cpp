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
 * \file batch_norm_grad_v3_apt.cpp
 * \brief
 */
// 本算子 kernel 侧不使用 ShapeInfo(无 GetShape/SetShapeInfo/DumpTensor),将其置 0 可让
// LocalTensor/GlobalTensor 内嵌的 ShapeInfo 数组退化为零长,省下每个 Tensor 对象的形状描述开销。
// 注意这是**文件级**开关,对本文件内 batch_norm_grad_v3 的所有 tilingKey 分支同时生效。
#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "arch35/batch_norm_grad_v3_full_load_regbase.h"
#include "arch35/batch_norm_grad_v3_recompute_split_r0_regbase.h"
#include "arch35/batch_norm_grad_v3_split_r1_regbase.h"
#include "arch35/batch_norm_grad_v3_ra_full_load_regbase.h"
#include "arch35/batch_norm_grad_v3_ra_recompute_regbase.h"
#include "arch35/batch_norm_grad_v3_ra_split_r_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_channel_last.h"
#include "arch35/batch_norm_grad_v3_infer.h"
#include "arch35/batch_norm_grad_v3_infer_grad_rar_full_load_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_grad_rar_recompute_split_r0_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_grad_rar_split_r1_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_grad_rar_split_core_r1.h"
#include "arch35/batch_norm_grad_v3_infer_grad_rar_split_core_r0.h"
#include "arch35/batch_norm_grad_v3_infer_grad_ra_full_load_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_grad_ra_recompute_regbase.h"
#include "arch35/batch_norm_grad_v3_infer_grad_ra_split_r_regbase.h"
#include "arch35/batch_norm_grad_v3_rar_split_core_r1.h"
#include "arch35/batch_norm_grad_v3_reduce_empty.h"

using namespace BatchNormGradV3;
using namespace BNGV3RARRecomputeSplitR0;
using namespace BNGV3InferGradRARFullLoad;
using namespace BNGV3InferGradRARRecomputeSplitR0;
using namespace BNGV3InferGradRARSplitR1;
using namespace BNGV3InferGradRARSplitCoreR1;
using namespace BNGV3InferGradRARSplitCoreR0;
using namespace BNGV3InferGradRAFullLoad;
using namespace BNGV3InferGradRARecompute;
namespace InferGradSplitR = BNGV3InferGradRASplitR;

#define BATCH_NORM_GRAD_V3_RAR_FULL_LOAD 10000000UL
#define BATCH_NORM_GRAD_V3_RAR_SPLIT_R1 31000000UL
#define BATCH_NORM_GRAD_V3_RAR_RECOMPUTE_SPLIT_R0 32000000UL
#define BATCH_NORM_GRAD_V3_RA_FULL_LOAD 20000000UL
#define BATCH_NORM_GRAD_V3_RA_FULL_LOAD_PACKED 21000000UL
#define BATCH_NORM_GRAD_V3_RA_RECOMPUTE 40000000UL
#define BATCH_NORM_GRAD_V3_RA_SPLIT_R_TILING_KEY 50000000UL
#define BATCH_NORM_GRAD_V3_RA_SPLIT_R_FUSED_SINGLE 51000000UL
#define BATCH_NORM_GRAD_V3_RA_SPLIT_R_FUSED_PAIR 52000000UL
#define BATCH_NORM_GRAD_V3_RA_SPLIT_R_PACKED 53000000UL
#define BATCH_NORM_GRAD_V3_RAR_SPLIT_CORE_R1 1000UL
#define BATCH_NORM_GRAD_V3_REDUCE_EMPTY 60000000UL
// Inference parameter gradients. Each key is the training key plus 100000000; the RAR split-core
// template (training key 1000) uses 1000 * 1000 + 100000000 instead. Keep in sync with
// batch_norm_grad_v3_tiling_infer_grad.h on the host side.
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_KEY 101000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_KEY 102000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_FULL_LOAD_KEY 110000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_FULL_LOAD_KEY 120000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_FULL_LOAD_PACKED_KEY 121000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R1_KEY 131000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R0_KEY 132000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_RECOMPUTE_KEY 140000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_KEY 150000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_FUSED_SINGLE_KEY 151000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_FUSED_PAIR_KEY 152000000UL
#define BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_PACKED_KEY 153000000UL
static constexpr int DOUBLE_BUFFER = 2;

// inference
#define BATCH_NORM_GRAD_V3_INFER_CHANNEL_LAST 900000UL
#define BATCH_NORM_GRAD_V3_INFER 910000UL

extern "C" __global__ __aicore__ void batch_norm_grad_v3(GM_ADDR dy, GM_ADDR x, GM_ADDR weight, GM_ADDR running_mean,
                                                         GM_ADDR running_var, GM_ADDR save_mean, GM_ADDR save_rstd,
                                                         GM_ADDR dx, GM_ADDR dweight, GM_ADDR dbias, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    TPipe pipe;
    GM_ADDR usrWorkspace = workspace;
    if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_REDUCE_EMPTY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3ReduceEmptyTilingData, tilingData, tiling);
        FillEmptyReductionGradients<DTYPE_WEIGHT>(dweight, dbias, tilingData.baseTilingData.aDim,
                                                  tilingData.baseTilingData.formerBlockDim, tilingData.tileChannels,
                                                  tilingData.outputMask, pipe);
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RAR_FULL_LOAD)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RARFullLoadTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RARFullLoadTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RARFullLoad<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RAR_RECOMPUTE_SPLIT_R0)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RARRecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RARRecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RARRecomputeSplitR0<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RAR_SPLIT_R1)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RARRecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RARRecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RARSplitR1<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_FULL_LOAD_PACKED)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RAFullLoadTilingData, tilingDataIn, tiling);
        BatchNormGradV3RAFullLoad<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER, true> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, &tilingDataIn);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_FULL_LOAD)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RAFullLoadTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RAFullLoadTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RAFullLoad<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_RECOMPUTE)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RARecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RARecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RARecompute<DTYPE_DY, DTYPE_WEIGHT, DOUBLE_BUFFER> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_FULL_LOAD_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARFullLoadTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRARFullLoadTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3InferGradRARFullLoad<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                            DOUBLE_BUFFER>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R0_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARRecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRARRecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3InferGradRARRecomputeSplitR0<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                                    DOUBLE_BUFFER>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R1_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARRecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRARRecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3InferGradRARSplitR1<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR, DOUBLE_BUFFER>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_FULL_LOAD_PACKED_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRAFullLoadTilingData, tilingDataIn, tiling);
        BatchNormGradV3InferGradRAFullLoad<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR, DOUBLE_BUFFER,
                                           true>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, &tilingDataIn);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_FULL_LOAD_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRAFullLoadTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRAFullLoadTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3InferGradRAFullLoad<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR, DOUBLE_BUFFER>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_RECOMPUTE_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARecomputeTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRARecomputeTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3InferGradRARecompute<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                            DOUBLE_BUFFER>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARSplitCoreR1TilingData, tiling_data_in, tiling);
        const BatchNormGradV3InferGradRARSplitCoreR1TilingData* __restrict tilingData = &tiling_data_in;
        BatchNormGradV3InferGradRARSplitCoreR1<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR> op(
            &pipe, tilingData);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRARSplitCoreR0TilingData, tiling_data_in, tiling);
        const BatchNormGradV3InferGradRARSplitCoreR0TilingData* __restrict tilingData = &tiling_data_in;
        BatchNormGradV3InferGradRARSplitCoreR0<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR> op(
            &pipe, tilingData);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRASplitRTilingData* __restrict tilingData = &tilingDataIn;
        InferGradSplitR::BatchNormGradV3InferGradRASplitR<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                                          InferGradSplitR::RA_SPLIT_R_MODE_GENERIC>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_FUSED_SINGLE_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRASplitRTilingData* __restrict tilingData = &tilingDataIn;
        InferGradSplitR::BatchNormGradV3InferGradRASplitR<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                                          InferGradSplitR::RA_SPLIT_R_MODE_FUSED_SINGLE>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_FUSED_PAIR_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRASplitRTilingData* __restrict tilingData = &tilingDataIn;
        InferGradSplitR::BatchNormGradV3InferGradRASplitR<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                                          InferGradSplitR::RA_SPLIT_R_MODE_FUSED_PAIR>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_GRAD_RA_SPLIT_R_PACKED_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferGradRASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3InferGradRASplitRTilingData* __restrict tilingData = &tilingDataIn;
        InferGradSplitR::BatchNormGradV3InferGradRASplitR<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN, DTYPE_RUNNING_VAR,
                                                          InferGradSplitR::RA_SPLIT_R_MODE_PACKED>
            op(&pipe);
        op.Init(dy, x, running_mean, running_var, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER_CHANNEL_LAST)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferChannelLastTilingData, tiling_data_in, tiling);
        const BatchNormGradV3InferChannelLastTilingData* __restrict tilingData = &tiling_data_in;
        BatchNormGradV3InferChannelLast<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_VAR> op(tilingData);
        op.Init(dy, weight, running_var, dx, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_INFER)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3InferTilingData, tiling_data_in, tiling);
        const BatchNormGradV3InferTilingData* __restrict tilingData = &tiling_data_in;
        BatchNormGradV3Infer<DTYPE_DY, DTYPE_WEIGHT, DTYPE_RUNNING_VAR> op(tilingData);
        op.Init(dy, weight, running_var, dx, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RAR_SPLIT_CORE_R1)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RARSplitCoreR1TilingData, tiling_data_in, tiling);
        const BatchNormGradV3RARSplitCoreR1TilingData* __restrict tilingData = &tiling_data_in;
        BatchNormGradV3RARSplitCoreR1<DTYPE_DY, DTYPE_WEIGHT> op(&pipe, tilingData);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_SPLIT_R_TILING_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RASplitRTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RASplitR<DTYPE_DY, DTYPE_WEIGHT, RA_SPLIT_R_MODE_GENERIC> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_SPLIT_R_FUSED_SINGLE)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RASplitRTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RASplitR<DTYPE_DY, DTYPE_WEIGHT, RA_SPLIT_R_MODE_FUSED_SINGLE> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_SPLIT_R_FUSED_PAIR)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RASplitRTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RASplitR<DTYPE_DY, DTYPE_WEIGHT, RA_SPLIT_R_MODE_FUSED_PAIR> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_NORM_GRAD_V3_RA_SPLIT_R_PACKED)) {
        GET_TILING_DATA_WITH_STRUCT(BatchNormGradV3RASplitRTilingData, tilingDataIn, tiling);
        const BatchNormGradV3RASplitRTilingData* __restrict tilingData = &tilingDataIn;
        BatchNormGradV3RASplitR<DTYPE_DY, DTYPE_WEIGHT, RA_SPLIT_R_MODE_PACKED> op(&pipe);
        op.Init(dy, x, save_mean, save_rstd, weight, dx, dweight, dbias, usrWorkspace, tilingData);
        op.Process();
    }
}
