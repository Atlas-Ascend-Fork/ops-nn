/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Copyright (c) 2026 dhltat.
 */

/*!
 * \file quant_batch_matmul_int8_experiment.cpp
 * \brief QuantBatchMatmulInt8Experiment 算子 kernel 入口
 */

#include "quant_batch_matmul_int8_experiment.h"

enum class QuantBatchMatmulInt8ExperimentTilingKey : uint32_t {
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_0 = 0,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_1 = 1,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_2 = 2,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_3 = 3,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_4 = 4,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_5 = 5,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_6 = 6,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_7 = 7,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_8 = 8,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_9 = 9,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_10 = 10,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_11 = 11,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_12 = 12,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_13 = 13,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_14 = 14,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_15 = 15,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_16 = 16,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_17 = 17,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_18 = 18,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_19 = 19,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_20 = 20,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_21 = 21,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_22 = 22,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_23 = 23,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_24 = 24,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_25 = 25,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_26 = 26,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_27 = 27,
    TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_28 = 28,
};

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_matmul_int8_experiment(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                              GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
                                                              GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(6, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(7, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(8, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(9, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(11, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(14, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(20, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(24, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(27, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(28, KERNEL_TYPE_MIX_AIC_1_2);
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe tPipe;
    GET_TILING_DATA(tilingData, tiling);
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_0)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_1)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, true> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_2)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<true, false> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_3)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<true, true> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_4)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<false, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_5)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransBDirectFusion<> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_6)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.ProcessSingleColumnVector();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_7)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_8)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false, false, false, false, false,
                                                                               false, true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.ProcessSingleColumnVector();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_9)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransBDirectFusion<> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_10)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_12)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false, false, true, true> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_13)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<true, false, false, true> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_11)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransBDirectFusion<true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_14)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, true, true, false,
                                                                                           true, true, false, true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_15)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false, false, false, false, true>
            op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_16)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_17)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTallMAicLocalA1 op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_18)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false, false, false, false, false,
                                                                               true>
            op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.ProcessRowMajorMidNInt32Public();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_19)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentMatmul<false, false> op;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.ProcessRowMajorSingleRowInt32Public();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_20)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, false, false, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_21)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_22)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<false, false, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_23)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<false, false, false,
                                                                                                 true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_24)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, false, false, true,
                                                                                           true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_25)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransBDirectFusion<false, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_26)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentOriginalStrideAicLocalA1<false, false, false,
                                                                                                 false, true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_27)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, true, true, false,
                                                                                           false, false>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
    if constexpr (schMode ==
                  static_cast<uint32_t>(
                      QuantBatchMatmulInt8ExperimentTilingKey::TILING_KEY_QUANTBATCHMATMULINT8EXPERIMENT_MODE_28)) {
        NsQuantBatchMatmulInt8Experiment::QuantBatchMatmulInt8ExperimentTransADirectFusion<true, true, true, true, true>
            op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
        op.Process();
        tPipe.Destroy();
    }
}
