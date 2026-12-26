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
 * \file inplace_apply_adam.cpp
 * \brief Apply the Adam optimization algorithm to update variables, with
 * explicit m / v outputs
 */
#include "kernel_operator.h"
#include "inplace_apply_adam_tiling_key.h"
#include "inplace_apply_adam_dag.h"
#include "atvoss/elewise/elewise_sch.h"
#include "atvoss/util/dfx.h"
#include "inplace_apply_adam_tiling_struct.h"

using namespace AscendC;

template <uint64_t schMode>
__global__ __aicore__ void inplace_apply_adam(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1_power,
                                              GM_ADDR beta2_power, GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
                                              GM_ADDR epsilon, GM_ADDR grad, GM_ADDR var_out, GM_ADDR m_out,
                                              GM_ADDR v_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(InplaceApplyAdamTilingData);
    GET_TILING_DATA_WITH_STRUCT(InplaceApplyAdamTilingData, tilingData, tiling);

    if (GetBlockIdx() >= tilingData.baseTiling.blockNum) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    if (tilingData.useNesterov > 0) {
        ElementwiseSch<schMode, InplaceApplyAdamDagFusionNesterov<DTYPE_VAR>::OpDag> sch(&(tilingData.baseTiling),
                                                                                         &pipe);
        sch.Init(var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, var_out, m_out, v_out);
        sch.Process();
    } else {
        ElementwiseSch<schMode, InplaceApplyAdamDagFusion<DTYPE_VAR>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, var_out, m_out, v_out);
        sch.Process();
    }
}
