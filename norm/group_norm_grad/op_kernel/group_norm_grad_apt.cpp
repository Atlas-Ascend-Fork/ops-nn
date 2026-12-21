/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_grad_apt.cpp
 * \brief
 */

#include "arch35/group_norm_grad_g_full_load.h"
#include "arch35/group_norm_grad_c_full_load.h"
#include "arch35/group_norm_grad_recompute.h"
#include "arch35/group_norm_grad_small_ng_c_full_load.h"
#include "arch35/group_norm_grad_empty_load.h"
#include "arch35/group_norm_grad_cpg_hw_recompute.h"
#include "arch35/group_norm_grad_batch_group_full_load.h"

using namespace GroupNormGrad;

namespace {
#define G_FULL_LOAD_FLOAT_FLOAT 101
#define G_FULL_LOAD_HALF_HALF 102
#define G_FULL_LOAD_BF16_BF16 103
#define G_FULL_LOAD_HALF_FLOAT 104
#define G_FULL_LOAD_BF16_FLOAT 105
#define C_FULL_LOAD_FLOAT_FLOAT 201
#define C_FULL_LOAD_HALF_HALF 202
#define C_FULL_LOAD_BF16_BF16 203
#define C_FULL_LOAD_HALF_FLOAT 204
#define C_FULL_LOAD_BF16_FLOAT 205
#define RECOMPUTE_FLOAT_FLOAT 301
#define RECOMPUTE_HALF_HALF 302
#define RECOMPUTE_BF16_BF16 303
#define RECOMPUTE_HALF_FLOAT 304
#define RECOMPUTE_BF16_FLOAT 305
#define SMALL_NG_C_FULL_LOAD_FLOAT_FLOAT 401
#define SMALL_NG_C_FULL_LOAD_HALF_HALF 402
#define SMALL_NG_C_FULL_LOAD_BF16_BF16 403
#define SMALL_NG_C_FULL_LOAD_HALF_FLOAT 404
#define SMALL_NG_C_FULL_LOAD_BF16_FLOAT 405
#define GROUP_NORM_GRAD_EMPTY_TENSOR_KEY 500
#define CPG_HW_RECOMPUTE_FLOAT_FLOAT 701
#define CPG_HW_RECOMPUTE_HALF_HALF 702
#define CPG_HW_RECOMPUTE_BF16_BF16 703
#define CPG_HW_RECOMPUTE_HALF_FLOAT 704
#define CPG_HW_RECOMPUTE_BF16_FLOAT 705
#define BATCH_GROUP_FULL_LOAD_FLOAT_FLOAT 601
#define BATCH_GROUP_FULL_LOAD_HALF_HALF 602
#define BATCH_GROUP_FULL_LOAD_BF16_BF16 603
#define BATCH_GROUP_FULL_LOAD_HALF_FLOAT 604
#define BATCH_GROUP_FULL_LOAD_BF16_FLOAT 605
} // namespace

extern "C" __global__ __aicore__ void group_norm_grad(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma,
                                                      GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace,
                                                      GM_ADDR tilingdata)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (TILING_KEY_IS(GROUP_NORM_GRAD_EMPTY_TENSOR_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(GroupNormGradEmptyTilingData, tiling_data_in, tilingdata);
        const GroupNormGradEmptyTilingData* __restrict tiling_data = &tiling_data_in;
        TPipe pipe;
        EmptyDgamma<DTYPE_DGAMMA, 2> opDG(&pipe, tiling_data);
        opDG.Init(dgamma, dbeta);
        opDG.Process();
        return;
    }
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    // batch_group 两模板（701~705 重计算 / 601~605 全载）各有独立 TilingData 结构，须先分派再取数
    if (TILING_KEY_IS(CPG_HW_RECOMPUTE_FLOAT_FLOAT)) {
        TPipe pipeCpgHwRecompute;
        GroupNormGrad::GroupNormGradCpgHwRecompute<float, float> opCpgHwRecomputeFp32;
        opCpgHwRecomputeFp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                  &pipeCpgHwRecompute);
        opCpgHwRecomputeFp32.Process();
    } else if (TILING_KEY_IS(CPG_HW_RECOMPUTE_HALF_HALF)) {
        TPipe pipeCpgHwRecompute;
        GroupNormGrad::GroupNormGradCpgHwRecompute<half, half> opCpgHwRecomputeFp16;
        opCpgHwRecomputeFp16.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                  &pipeCpgHwRecompute);
        opCpgHwRecomputeFp16.Process();
    } else if (TILING_KEY_IS(CPG_HW_RECOMPUTE_BF16_BF16)) {
        TPipe pipeCpgHwRecompute;
        GroupNormGrad::GroupNormGradCpgHwRecompute<bfloat16_t, bfloat16_t> opCpgHwRecomputeBf16;
        opCpgHwRecomputeBf16.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                  &pipeCpgHwRecompute);
        opCpgHwRecomputeBf16.Process();
    } else if (TILING_KEY_IS(CPG_HW_RECOMPUTE_HALF_FLOAT)) {
        TPipe pipeCpgHwRecompute;
        GroupNormGrad::GroupNormGradCpgHwRecompute<half, float> opCpgHwRecomputeF16Fp32;
        opCpgHwRecomputeF16Fp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                     &pipeCpgHwRecompute);
        opCpgHwRecomputeF16Fp32.Process();
    } else if (TILING_KEY_IS(CPG_HW_RECOMPUTE_BF16_FLOAT)) {
        TPipe pipeCpgHwRecompute;
        GroupNormGrad::GroupNormGradCpgHwRecompute<bfloat16_t, float> opCpgHwRecomputeBf16Fp32;
        opCpgHwRecomputeBf16Fp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                      &pipeCpgHwRecompute);
        opCpgHwRecomputeBf16Fp32.Process();
    } else if (TILING_KEY_IS(BATCH_GROUP_FULL_LOAD_FLOAT_FLOAT)) {
        TPipe pipeBatchGroupFullLoad;
        GroupNormGrad::GroupNormGradBatchGroupFullLoad<float, float> opBatchGroupFullLoadFp32;
        opBatchGroupFullLoadFp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                      &pipeBatchGroupFullLoad);
        opBatchGroupFullLoadFp32.Process();
    } else if (TILING_KEY_IS(BATCH_GROUP_FULL_LOAD_HALF_HALF)) {
        TPipe pipeBatchGroupFullLoad;
        GroupNormGrad::GroupNormGradBatchGroupFullLoad<half, half> opBatchGroupFullLoadFp16;
        opBatchGroupFullLoadFp16.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                      &pipeBatchGroupFullLoad);
        opBatchGroupFullLoadFp16.Process();
    } else if (TILING_KEY_IS(BATCH_GROUP_FULL_LOAD_BF16_BF16)) {
        TPipe pipeBatchGroupFullLoad;
        GroupNormGrad::GroupNormGradBatchGroupFullLoad<bfloat16_t, bfloat16_t> opBatchGroupFullLoadBf16;
        opBatchGroupFullLoadBf16.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                      &pipeBatchGroupFullLoad);
        opBatchGroupFullLoadBf16.Process();
    } else if (TILING_KEY_IS(BATCH_GROUP_FULL_LOAD_HALF_FLOAT)) {
        TPipe pipeBatchGroupFullLoad;
        GroupNormGrad::GroupNormGradBatchGroupFullLoad<half, float> opBatchGroupFullLoadF16Fp32;
        opBatchGroupFullLoadF16Fp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                         &pipeBatchGroupFullLoad);
        opBatchGroupFullLoadF16Fp32.Process();
    } else if (TILING_KEY_IS(BATCH_GROUP_FULL_LOAD_BF16_FLOAT)) {
        TPipe pipeBatchGroupFullLoad;
        GroupNormGrad::GroupNormGradBatchGroupFullLoad<bfloat16_t, float> opBatchGroupFullLoadBf16Fp32;
        opBatchGroupFullLoadBf16Fp32.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tilingdata,
                                          &pipeBatchGroupFullLoad);
        opBatchGroupFullLoadBf16Fp32.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(GroupNormGradRegBaseTilingData, tiling_data_in, tilingdata);
        const GroupNormGradRegBaseTilingData* __restrict tiling_data = &tiling_data_in;
        TPipe pipe;
        if (TILING_KEY_IS(SMALL_NG_C_FULL_LOAD_FLOAT_FLOAT)) {
            GroupNormGradSmallNGCFullLoad<float, float> opFP32Det;
            opFP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP32Det.Process();
        } else if (TILING_KEY_IS(SMALL_NG_C_FULL_LOAD_HALF_HALF)) {
            GroupNormGradSmallNGCFullLoad<half, half> opFP16Det;
            opFP16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP16Det.Process();
        } else if (TILING_KEY_IS(SMALL_NG_C_FULL_LOAD_BF16_BF16)) {
            GroupNormGradSmallNGCFullLoad<bfloat16_t, bfloat16_t> opBF16Det;
            opBF16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16Det.Process();
        } else if (TILING_KEY_IS(SMALL_NG_C_FULL_LOAD_HALF_FLOAT)) {
            GroupNormGradSmallNGCFullLoad<half, float> opF16FP32Det;
            opF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opF16FP32Det.Process();
        } else if (TILING_KEY_IS(SMALL_NG_C_FULL_LOAD_BF16_FLOAT)) {
            GroupNormGradSmallNGCFullLoad<bfloat16_t, float> opBF16FP32Det;
            opBF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16FP32Det.Process();
        } else if (TILING_KEY_IS(G_FULL_LOAD_FLOAT_FLOAT)) {
            GroupNormGradGFullLoad<float, float> opFP32Det;
            opFP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP32Det.Process();
        } else if (TILING_KEY_IS(G_FULL_LOAD_HALF_HALF)) {
            GroupNormGradGFullLoad<half, half> opFP16Det;
            opFP16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP16Det.Process();
        } else if (TILING_KEY_IS(G_FULL_LOAD_BF16_BF16)) {
            GroupNormGradGFullLoad<bfloat16_t, bfloat16_t> opBF16Det;
            opBF16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16Det.Process();
        } else if (TILING_KEY_IS(G_FULL_LOAD_HALF_FLOAT)) {
            GroupNormGradGFullLoad<half, float> opF16FP32Det;
            opF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opF16FP32Det.Process();
        } else if (TILING_KEY_IS(G_FULL_LOAD_BF16_FLOAT)) {
            GroupNormGradGFullLoad<bfloat16_t, float> opBF16FP32Det;
            opBF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16FP32Det.Process();
        } else if (TILING_KEY_IS(C_FULL_LOAD_FLOAT_FLOAT)) {
            GroupNormGradCFullLoad<float, float> opFP32Det;
            opFP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP32Det.Process();
        } else if (TILING_KEY_IS(C_FULL_LOAD_HALF_HALF)) {
            GroupNormGradCFullLoad<half, half> opFP16Det;
            opFP16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP16Det.Process();
        } else if (TILING_KEY_IS(C_FULL_LOAD_BF16_BF16)) {
            GroupNormGradCFullLoad<bfloat16_t, bfloat16_t> opBF16Det;
            opBF16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16Det.Process();
        } else if (TILING_KEY_IS(C_FULL_LOAD_HALF_FLOAT)) {
            GroupNormGradCFullLoad<half, float> opF16FP32Det;
            opF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opF16FP32Det.Process();
        } else if (TILING_KEY_IS(C_FULL_LOAD_BF16_FLOAT)) {
            GroupNormGradCFullLoad<bfloat16_t, float> opBF16FP32Det;
            opBF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16FP32Det.Process();
        } else if (TILING_KEY_IS(RECOMPUTE_FLOAT_FLOAT)) {
            GroupNormGradReCompute<float, float> opFP32Det;
            opFP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP32Det.Process();
        } else if (TILING_KEY_IS(RECOMPUTE_HALF_HALF)) {
            GroupNormGradReCompute<half, half> opFP16Det;
            opFP16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opFP16Det.Process();
        } else if (TILING_KEY_IS(RECOMPUTE_BF16_BF16)) {
            GroupNormGradReCompute<bfloat16_t, bfloat16_t> opBF16Det;
            opBF16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16Det.Process();
        } else if (TILING_KEY_IS(RECOMPUTE_HALF_FLOAT)) {
            GroupNormGradReCompute<half, float> opF16FP32Det;
            opF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opF16FP32Det.Process();
        } else if (TILING_KEY_IS(RECOMPUTE_BF16_FLOAT)) {
            GroupNormGradReCompute<bfloat16_t, float> opBF16FP32Det;
            opBF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
            opBF16FP32Det.Process();
        }
    }
}
