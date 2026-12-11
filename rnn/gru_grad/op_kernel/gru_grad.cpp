/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad.cpp
 * \brief GRU 反向算子 Kernel 入口 —— 基线 (arch22, KFC 高阶 API) 实现。
 *
 * 构建契约：
 *  - 入口源文件名 gru_grad.cpp = optype_snake("GruGrad") + ".cpp"，入口函数名 gru_grad =
 *    OpDef ExtendCfgInfo("opInterface.value")（生成构建脚本 main_func / origin_func_name 与
 *    get_kernel_source 的缺省查找名）；opFile.value = gru_grad（runtime 按 SoC 定位
 *    kernel/<soc>/gru_grad/ 下的二进制目录）。
 *  - KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)：显式声明混合核（Cube + Vector）核类型，
 *    与 KFC 自动推导结果一致（1:2）。
 *  - 按 DTYPE_X 实例化 half/float 两份二进制（框架按输入 dtype 分别编译）。
 */

#include "kernel_operator.h"
#include "arch22/gru_grad_arch22.h"
#include "lib/matmul_intf.h"

extern "C" __global__ __aicore__ void gru_grad(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden, GM_ADDR init_h,
                                               GM_ADDR output_h, GM_ADDR reset_gate, GM_ADDR update_gate,
                                               GM_ADDR new_gate, GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh,
                                               GM_ADDR batch_sizes, GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dw_input,
                                               GM_ADDR dw_hidden, GM_ADDR db_input, GM_ADDR db_hidden,
                                               GM_ADDR workspace, GM_ADDR gruGradTiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GruGradTilingData);

    GET_TILING_DATA_WITH_STRUCT(GruGradTilingData, tilingData, gruGradTiling);

    const TCubeTiling* dgateMMTiling = &(tilingData.dgateMMParam);
    const TCubeTiling* dwIhMMTiling = &(tilingData.dwIhMMParam);
    const TCubeTiling* dwHhMMTiling = &(tilingData.dwHhMMParam);
    const TCubeTiling* dxMMTiling = &(tilingData.dxMMParam);

#define GRU_GRAD_OP_IMPL(MM_GATE_CFG_VAL, MM_I_CFG_VAL)                                                              \
    do {                                                                                                             \
        GruGradKernel<DTYPE_X, MM_GATE_CFG_VAL, MM_I_CFG_VAL> gruGradOp;                                             \
        REGIST_MATMUL_OBJ(&gruGradOp.pipe, GetSysWorkSpacePtr(), gruGradOp.dgateMM, dgateMMTiling, gruGradOp.dwIhMM, \
                          dwIhMMTiling, gruGradOp.dwHhMM, dwHhMMTiling, gruGradOp.dxMM, dxMMTiling);                 \
        gruGradOp.Init(x, w_input, w_hidden, init_h, output_h, reset_gate, update_gate, new_gate, h_n, dy, dh,       \
                       batch_sizes, dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden, &tilingData, workspace);  \
        gruGradOp.Process();                                                                                         \
    } while (0)

    if (TILING_KEY_IS(0)) {
        GRU_GRAD_OP_IMPL(MM_CFG, MM_CFG);
    } else if (TILING_KEY_IS(1)) {
        // 大内轴: dxMM N 维 = inputSize >= 65535 时,使能 GM→L1 循环搬入保证精度
        GRU_GRAD_OP_IMPL(MM_CFG, MM_HUGE_CFG);
    }
}
