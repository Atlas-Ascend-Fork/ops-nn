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
 * \file single_layer_lstm_grad.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../single_layer_lstm_grad.h"
#include "../matmul_config.h"
#include "single_layer_lstm_grad_regbase_tiling_data.h"
#include "single_layer_lstm_grad_regbase_small.h"
#include "single_layer_lstm_grad_wide_adapter.h"
using namespace AscendC;

namespace {
constexpr int32_t TANHC_CACHE_PLANE = 4;
} // namespace

// CANN extracts tiling keys before C++ constant evaluation; keep macro-expanded integers.
#define TILING_KEY_WEIGHT_HUGE 10
#define TILING_KEY_GATE_WEIGHT_HUGE 11
#define TILING_KEY_CONCAT_SMALL_BASE 100
#define TILING_KEY_CONCAT_SMALL_GATE_HUGE 101
#define TILING_KEY_CONCAT_SMALL_WEIGHT_HUGE 110
#define TILING_KEY_CONCAT_SMALL_GATE_WEIGHT_HUGE 111
#define TILING_KEY_SPLIT_SMALL_BASE 1000
#define TILING_KEY_SPLIT_SMALL_GATE_HUGE 1001
#define TILING_KEY_SPLIT_SMALL_WEIGHT_HUGE 1010
#define TILING_KEY_SPLIT_SMALL_GATE_WEIGHT_HUGE 1011
#define TILING_KEY_CONCAT_SPLIT_SMALL_BASE 1100
#define TILING_KEY_CONCAT_SPLIT_SMALL_GATE_HUGE 1101
#define TILING_KEY_CONCAT_SPLIT_SMALL_WEIGHT_HUGE 1110
#define TILING_KEY_CONCAT_SPLIT_SMALL_GATE_WEIGHT_HUGE 1111
#define LSTM_GRAD_REGBASE_SMALL_TASK_KEY 20000
static_assert(LSTM_GRAD_REGBASE_SMALL_TASK_KEY == LSTM_GRAD_TILING_KEY_REGBASE_SMALL);

// Hundreds select XH_HUGE; thousands select DXH_HUGE.
#define LSTM_KEY_CONCAT_SMALL_FLAGS false, true
#define LSTM_KEY_SPLIT_SMALL_FLAGS true, false

#define GENERAL_OP_IMPL(templateClass, ...)                                                                        \
    do {                                                                                                           \
        templateClass<__VA_ARGS__, true> op;                                                                       \
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.dwMM, dwMMTiling, op.dgateMM, dgateMMTiling);            \
        op.Init(x, w, b, y, init_h, init_c, h, c, dy, dh, dc, i, j, f, o, tanhct, seq_length, dw, db, dx, dh_prev, \
                dc_prev, &tiling_data, workspace, &pipe);                                                          \
        op.Process();                                                                                              \
    } while (0)

extern "C" __global__ __aicore__ void single_layer_lstm_grad(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR init_h,
                                                             GM_ADDR init_c, GM_ADDR h, GM_ADDR c, GM_ADDR dy,
                                                             GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j, GM_ADDR f,
                                                             GM_ADDR o, GM_ADDR tanhct, GM_ADDR seq_length, GM_ADDR dw,
                                                             GM_ADDR db, GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev,
                                                             GM_ADDR workspace, GM_ADDR rnnGradTiling)
{
    // Ascend960 mix kernels run AIC:AIV = 1:1; Ascend950 and earlier run 1:2.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    KERNEL_TASK_TYPE(LSTM_GRAD_REGBASE_SMALL_TASK_KEY, KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(LSTM_GRAD_REGBASE_SMALL_TASK_KEY)) {
        // Path S owns an accumulator workspace for narrow weights. The public
        // framework pointer includes a reserved prefix; never use it as data.
        if (g_coreType == AscendC::AIC) {
            return;
        }
        GET_TILING_DATA_WITH_STRUCT(LstmGradRegbaseSmallTilingData, tilingDataSmall, rnnGradTiling);
        SetSysWorkspace(workspace);
        GM_ADDR userWorkspace = GetUserWorkspace(workspace);
        TPipe pipeSmall;
        // Floating IO share DTYPE_W; accumulation and UB staging use FP32.
        LstmGradRegbase::LstmGradRegbaseSmall<DTYPE_W> op;
        op.Init(x, w, b, init_h, init_c, h, c, dy, dh, dc, i, j, f, o, tanhct, dw, db, dx, dh_prev, dc_prev,
                userWorkspace, &tilingDataSmall, &pipeSmall);
        op.Process();
        return;
    }
    GET_TILING_DATA(tiling_data, rnnGradTiling);
    /* No rows -- an empty batch or an empty sequence -- leaves every weight and bias gradient
     * exactly zero. Nothing downstream computes them in that case, so the zeros are written here
     * instead of leaving the outputs at whatever the allocation happened to hold. */
    if (tiling_data.timeStep * tiling_data.batch == 0 || tiling_data.hiddenSize == 0) {
        if (g_coreType == AscendC::AIC) {
            return;
        }
        constexpr int32_t LSTM_GRAD_GATE_COUNT = 4;
        constexpr uint32_t LSTM_GRAD_ZERO_BYTES = 32 * 1024;
        AscendC::TPipe pipeEmpty;
        AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuf;
        pipeEmpty.InitBuffer(zeroBuf, LSTM_GRAD_ZERO_BYTES);
        AscendC::LocalTensor<DTYPE_W> zeroLocal = zeroBuf.Get<DTYPE_W>();
        AscendC::Duplicate(zeroLocal, static_cast<DTYPE_W>(0), LSTM_GRAD_ZERO_BYTES / sizeof(DTYPE_W));
        // the copies below read what the vector unit has just written
        AscendC::TEventID zeroEvent = static_cast<AscendC::TEventID>(
            pipeEmpty.FetchEventID(AscendC::HardEvent::V_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(zeroEvent);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(zeroEvent);
        const int32_t blockNum = static_cast<int32_t>(AscendC::GetBlockNum());
        const int32_t blockIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
        const int64_t per = LSTM_GRAD_ZERO_BYTES / sizeof(DTYPE_W);
        const int64_t gates = static_cast<int64_t>(LSTM_GRAD_GATE_COUNT) * tiling_data.hiddenSize;
        const int64_t dwTotal = (tiling_data.hiddenSize == 0) ?
                                    0 :
                                    gates * (tiling_data.inputSize + tiling_data.hiddenSize);
        // privateBiasComponents is 0 at fp32; isBias is the one that says whether db exists
        const int64_t dbTotal = (tiling_data.isBias != 0) ? gates : 0;
        AscendC::GlobalTensor<DTYPE_W> dwZeroGm;
        dwZeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_W*>(dw));
        AscendC::GlobalTensor<DTYPE_W> dbZeroGm;
        dbZeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_W*>(db));
        for (int64_t off = static_cast<int64_t>(blockIdx) * per; off < dwTotal;
             off += static_cast<int64_t>(blockNum) * per) {
            const int64_t n = (dwTotal - off < per) ? (dwTotal - off) : per;
            AscendC::DataCopyPad(dwZeroGm[off], zeroLocal,
                                 AscendC::DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(DTYPE_W)), 0, 0, 0});
        }
        for (int64_t off = static_cast<int64_t>(blockIdx) * per; off < dbTotal;
             off += static_cast<int64_t>(blockNum) * per) {
            const int64_t n = (dbTotal - off < per) ? (dbTotal - off) : per;
            AscendC::DataCopyPad(dbZeroGm[off], zeroLocal,
                                 AscendC::DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(DTYPE_W)), 0, 0, 0});
        }
        return;
    }
    const SingleLayerLstmGradTilingData* __restrict tilingData = &tiling_data;
    const TCubeTiling* __restrict dwMMTiling = &(tilingData->dwMMParam);
    const TCubeTiling* __restrict dgateMMTiling = &(tilingData->dgateMMParam);
    TPipe pipe;
    GM_ADDR outputDx = dx;
    GM_ADDR outputDw = dw;
    GM_ADDR outputDb = db;
    GM_ADDR outputDh = dh_prev;
    GM_ADDR outputDc = dc_prev;
    LstmGradWide::Adapter<DTYPE_W> replay;
    if constexpr (!std::is_same<DTYPE_W, float>::value) {
        SetSysWorkspace(workspace);
        // The sequence-mask plane is reserved on the tiling flag alone, exactly as the host workspace
        // plan does, so the device layout stays identical to it even when an absent optional input
        // carries a non-null placeholder address. The mask pointer is only consulted for widening
        // and for handing the widened plane to the kernel.
        const bool hasSeq = tilingData->isSeqLength != 0;
        replay.Init(GetUserWorkspace(workspace), tilingData->timeStep, tilingData->batch, tilingData->inputSize,
                    tilingData->hiddenSize, tilingData->privateBiasComponents, tilingData->direction,
                    tilingData->gateOrder, &pipe, hasSeq);
        replay.Prepare(x, w, b, init_h, init_c, dy, dh, dc, i, j, f, o, tanhct, c, h, seq_length);
        x = replay.At(replay.layout.x);
        w = replay.At(replay.layout.w);
        b = replay.At(replay.layout.bias);
        init_h = replay.At(replay.layout.initH);
        init_c = replay.At(replay.layout.initC);
        dy = replay.At(replay.layout.dy);
        dh = replay.At(replay.layout.dh);
        dc = replay.At(replay.layout.dc);
        if (hasSeq && seq_length != nullptr) {
            seq_length = replay.At(replay.layout.seq);
        }
        i = replay.Plane(0);
        j = replay.Plane(1);
        f = replay.Plane(LstmGradWide::GATE_SLOT_F);
        o = replay.Plane(LstmGradWide::GATE_SLOT_O);
        tanhct = replay.Plane(TANHC_CACHE_PLANE);
        c = replay.Plane(LstmGradWide::CELL_CACHE_PLANE);
        h = replay.Plane(LstmGradWide::HIDDEN_CACHE_PLANE);
        y = h;
        dx = replay.At(replay.layout.dx);
        dw = replay.At(replay.layout.dw);
        db = replay.At(replay.layout.db);
        dh_prev = replay.At(replay.layout.dhPrev);
        dc_prev = replay.At(replay.layout.dcPrev);
        workspace = replay.At(replay.layout.legacy);
    }
    if (TILING_KEY_IS(0)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_CFG, false, false);
    } else if (TILING_KEY_IS(1)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_CFG, false, false);
    } else if (TILING_KEY_IS(TILING_KEY_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_HUGE_CFG, false, false);
    } else if (TILING_KEY_IS(TILING_KEY_GATE_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_HUGE_CFG, false, false);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SMALL_BASE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_CFG, LSTM_KEY_CONCAT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SMALL_GATE_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_CFG, LSTM_KEY_CONCAT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SMALL_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_HUGE_CFG, LSTM_KEY_CONCAT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SMALL_GATE_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_HUGE_CFG, LSTM_KEY_CONCAT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_SPLIT_SMALL_BASE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_CFG, LSTM_KEY_SPLIT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_SPLIT_SMALL_GATE_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_CFG, LSTM_KEY_SPLIT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_SPLIT_SMALL_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_HUGE_CFG, LSTM_KEY_SPLIT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_SPLIT_SMALL_GATE_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_HUGE_CFG, LSTM_KEY_SPLIT_SMALL_FLAGS);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SPLIT_SMALL_BASE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_CFG, true, true);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SPLIT_SMALL_GATE_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_CFG, true, true);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SPLIT_SMALL_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_CFG, MM_HUGE_CFG, true, true);
    } else if (TILING_KEY_IS(TILING_KEY_CONCAT_SPLIT_SMALL_GATE_WEIGHT_HUGE)) {
        GENERAL_OP_IMPL(RNNGrad, float, MM_HUGE_CFG, MM_HUGE_CFG, true, true);
    }
    if constexpr (!std::is_same<DTYPE_W, float>::value) {
        replay.Finish(outputDx, outputDw, outputDb, outputDh, outputDc);
    }

#ifdef __CCE_KT_TEST__
    EmptyTestFunc();
#endif // __CCE_KT_TEST__
}
