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
 * \file test_cross_entropy_loss_grad.cpp
 * \brief
 */
#include <array>
#include <cmath>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "cross_entropy_loss_grad_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void cross_entropy_loss_grad(GM_ADDR grad_loss, GM_ADDR log_prob, GM_ADDR target,
                                                              GM_ADDR weight, GM_ADDR grad_zloss, GM_ADDR lse_for_zloss,
                                                              GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling);
class cross_entropy_loss_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "cross_entropy_loss_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "cross_entropy_loss_grad_test TearDown\n" << endl; }
};

TEST_F(cross_entropy_loss_grad_test, test_case_weight_not_none_fp16)
{
    size_t gradLossByteSize = 1 * sizeof(half);
    size_t logProbByteSize = 30 * 1024 * sizeof(half);
    size_t targetByteSize = 30 * sizeof(int64_t);
    size_t weightByteSize = 1024 * sizeof(float);
    // output
    size_t xGradByteSize = 30 * 1024 * sizeof(half);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 224);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);
    uint32_t blockDim = 30;

    CrossEntropyLossGradTilingData* tilingDatafromBin = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);

    tilingDatafromBin->reduction = 1;
    tilingDatafromBin->ignoreIndex = -100;
    tilingDatafromBin->labelSmoothing = 0;
    tilingDatafromBin->rowVal = 30;
    tilingDatafromBin->colVal = 1024;
    tilingDatafromBin->frontCoreNum = 30;
    tilingDatafromBin->tailCoreNum = 0;
    tilingDatafromBin->usedCoreNum = 30;
    tilingDatafromBin->frontRowNum = 1;
    tilingDatafromBin->tailRowNum = 0;
    tilingDatafromBin->alignColLoopNum = 1024;
    tilingDatafromBin->colLoop = 1;
    tilingDatafromBin->colLoopNumTail = 0;
    tilingDatafromBin->targetSize = 32;
    tilingDatafromBin->targetCastSize = 32;
    tilingDatafromBin->gradLossSize = 0;
    tilingDatafromBin->gradLossFp32Size = 0;
    tilingDatafromBin->ignoreSize = 32;
    tilingDatafromBin->maskSize = 32;
    tilingDatafromBin->targetWeightSize = 32;
    tilingDatafromBin->tBuf2Size = 32;
    tilingDatafromBin->tBuf3Size = 192;

    ICPU_SET_TILING_KEY(21);
    ICPU_RUN_KF(cross_entropy_loss_grad, blockDim, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss,
                x_grad, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_weight_none_bf16)
{
    size_t gradLossByteSize = 1 * sizeof(bfloat16_t);
    size_t logProbByteSize = 30 * 1024 * sizeof(bfloat16_t);
    size_t targetByteSize = 30 * sizeof(int64_t);
    size_t weightByteSize = 1024 * sizeof(float);
    // output
    size_t xGradByteSize = 30 * 1024 * sizeof(bfloat16_t);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 224);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);
    uint32_t blockDim = 30;

    CrossEntropyLossGradTilingData* tilingDatafromBin = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);

    tilingDatafromBin->reduction = 1;
    tilingDatafromBin->ignoreIndex = -100;
    tilingDatafromBin->labelSmoothing = 0;
    tilingDatafromBin->rowVal = 30;
    tilingDatafromBin->colVal = 1024;
    tilingDatafromBin->frontCoreNum = 30;
    tilingDatafromBin->tailCoreNum = 0;
    tilingDatafromBin->usedCoreNum = 30;
    tilingDatafromBin->frontRowNum = 1;
    tilingDatafromBin->tailRowNum = 0;
    tilingDatafromBin->alignColLoopNum = 1024;
    tilingDatafromBin->colLoop = 1;
    tilingDatafromBin->colLoopNumTail = 0;
    tilingDatafromBin->targetSize = 32;
    tilingDatafromBin->targetCastSize = 32;
    tilingDatafromBin->gradLossSize = 0;
    tilingDatafromBin->gradLossFp32Size = 0;
    tilingDatafromBin->ignoreSize = 32;
    tilingDatafromBin->maskSize = 32;
    tilingDatafromBin->targetWeightSize = 0;
    tilingDatafromBin->tBuf2Size = 32;
    tilingDatafromBin->tBuf3Size = 192;

    ICPU_SET_TILING_KEY(10);
    ICPU_RUN_KF(cross_entropy_loss_grad, blockDim, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss,
                x_grad, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_weight_none_fp32)
{
    size_t gradLossByteSize = 1 * sizeof(float);
    size_t logProbByteSize = 30 * 1024 * sizeof(float);
    size_t targetByteSize = 30 * sizeof(int64_t);
    size_t weightByteSize = 1024 * sizeof(float);
    // output
    size_t xGradByteSize = 30 * 1024 * sizeof(float);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 224);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);
    uint32_t blockDim = 30;

    CrossEntropyLossGradTilingData* tilingDatafromBin = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);

    tilingDatafromBin->reduction = 1;
    tilingDatafromBin->ignoreIndex = -100;
    tilingDatafromBin->labelSmoothing = 0;
    tilingDatafromBin->rowVal = 30;
    tilingDatafromBin->colVal = 1024;
    tilingDatafromBin->frontCoreNum = 30;
    tilingDatafromBin->tailCoreNum = 0;
    tilingDatafromBin->usedCoreNum = 30;
    tilingDatafromBin->frontRowNum = 1;
    tilingDatafromBin->tailRowNum = 0;
    tilingDatafromBin->alignColLoopNum = 1024;
    tilingDatafromBin->colLoop = 1;
    tilingDatafromBin->colLoopNumTail = 0;
    tilingDatafromBin->targetSize = 32;
    tilingDatafromBin->targetCastSize = 32;
    tilingDatafromBin->gradLossSize = 0;
    tilingDatafromBin->gradLossFp32Size = 0;
    tilingDatafromBin->ignoreSize = 32;
    tilingDatafromBin->maskSize = 32;
    tilingDatafromBin->targetWeightSize = 0;
    tilingDatafromBin->tBuf2Size = 32;
    tilingDatafromBin->tBuf3Size = 192;

    ICPU_SET_TILING_KEY(30);
    ICPU_RUN_KF(cross_entropy_loss_grad, blockDim, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss,
                x_grad, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_weight_not_none_fp32)
{
    size_t gradLossByteSize = 1 * sizeof(float);
    size_t logProbByteSize = 30 * 1024 * sizeof(float);
    size_t targetByteSize = 30 * sizeof(int64_t);
    size_t weightByteSize = 1024 * sizeof(float);
    // output
    size_t xGradByteSize = 30 * 1024 * sizeof(float);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 224);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);
    uint32_t blockDim = 30;

    CrossEntropyLossGradTilingData* tilingDatafromBin = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);

    tilingDatafromBin->reduction = 1;
    tilingDatafromBin->ignoreIndex = -100;
    tilingDatafromBin->labelSmoothing = 0;
    tilingDatafromBin->rowVal = 30;
    tilingDatafromBin->colVal = 1024;
    tilingDatafromBin->frontCoreNum = 30;
    tilingDatafromBin->tailCoreNum = 0;
    tilingDatafromBin->usedCoreNum = 30;
    tilingDatafromBin->frontRowNum = 1;
    tilingDatafromBin->tailRowNum = 0;
    tilingDatafromBin->alignColLoopNum = 1024;
    tilingDatafromBin->colLoop = 1;
    tilingDatafromBin->colLoopNumTail = 0;
    tilingDatafromBin->targetSize = 32;
    tilingDatafromBin->targetCastSize = 32;
    tilingDatafromBin->gradLossSize = 0;
    tilingDatafromBin->gradLossFp32Size = 0;
    tilingDatafromBin->ignoreSize = 32;
    tilingDatafromBin->maskSize = 32;
    tilingDatafromBin->targetWeightSize = 128;
    tilingDatafromBin->tBuf2Size = 32;
    tilingDatafromBin->tBuf3Size = 192;

    ICPU_SET_TILING_KEY(31);
    ICPU_RUN_KF(cross_entropy_loss_grad, blockDim, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss,
                x_grad, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_all_ignored_mean_and_small_col_fp32)
{
    const uint64_t rows = 4;
    const uint64_t cols = 64; // < 128 so alignColLoopNum == 0, colLoop == 0, colLoopNumTail == 64
    size_t gradLossByteSize = 1 * sizeof(float);
    size_t logProbByteSize = rows * cols * sizeof(float);
    size_t targetByteSize = rows * sizeof(int64_t);
    size_t weightByteSize = cols * sizeof(float);
    size_t xGradByteSize = rows * cols * sizeof(float);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 256);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);

    *(float*)grad_loss = 1.0f;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        ((float*)log_prob)[i] = -4.158883f; // log(1/64)
        ((float*)x_grad)[i] = 123.0f;
    }
    for (uint64_t r = 0; r < rows; ++r) {
        ((int64_t*)target)[r] = 255; // positive ignore_index >= C
    }
    for (uint64_t c = 0; c < cols; ++c) {
        ((float*)weight)[c] = 1.0f;
    }

    auto* td = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);
    td->reduction = 1; // mean
    td->ignoreIndex = 255;
    td->labelSmoothing = 0.0f;
    td->rowVal = rows;
    td->colVal = cols;
    td->frontCoreNum = 1;
    td->tailCoreNum = 0;
    td->usedCoreNum = 1;
    td->frontRowNum = rows;
    td->tailRowNum = 0;
    td->alignColLoopNum = 0;
    td->colLoop = 0;
    td->colLoopNumTail = cols;
    td->targetSize = 32;
    td->targetCastSize = 32;
    td->gradLossSize = 0;
    td->gradLossFp32Size = 0;
    td->ignoreSize = 32;
    td->maskSize = 32;
    td->targetWeightSize = 32;
    td->tBuf2Size = 32;
    td->tBuf3Size = 64;

    // WeightNone (tilingKey 30)
    ICPU_SET_TILING_KEY(30);
    ICPU_RUN_KF(cross_entropy_loss_grad, 1, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, x_grad,
                workspace, (uint8_t*)td);
    for (uint64_t i = 0; i < rows * cols; ++i) {
        EXPECT_FLOAT_EQ(((float*)x_grad)[i], 0.0f) << "weight_none idx=" << i;
    }

    // WeightNotNone (tilingKey 31) with positive ignore_index = 255 >= cols (must not read weightGm[255] or NaN)
    for (uint64_t i = 0; i < rows * cols; ++i) {
        ((float*)x_grad)[i] = 123.0f;
    }
    ICPU_SET_TILING_KEY(31);
    ICPU_RUN_KF(cross_entropy_loss_grad, 1, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, x_grad,
                workspace, (uint8_t*)td);
    for (uint64_t i = 0; i < rows * cols; ++i) {
        EXPECT_FLOAT_EQ(((float*)x_grad)[i], 0.0f) << "weight_not_none idx=" << i;
    }

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_tile_boundary_target_fp32)
{
    // 2 tiles of 128 cols each (C=256), target == 128 (exact boundary cloopOffset + calcLen of tile 0).
    // Must subtract nllLossGradScalar ONLY in tile 1 (posIdx=0), not OOB at posIdx=128 in tile 0.
    const uint64_t rows = 2;
    const uint64_t cols = 256;
    size_t gradLossByteSize = 1 * sizeof(float);
    size_t logProbByteSize = rows * cols * sizeof(float);
    size_t targetByteSize = rows * sizeof(int64_t);
    size_t weightByteSize = cols * sizeof(float);
    size_t xGradByteSize = rows * cols * sizeof(float);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 256);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);

    *(float*)grad_loss = 1.0f;
    const float uniformLogP = -5.5451774f; // log(1/256)
    const float uniformP = 1.0f / 256.0f;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        ((float*)log_prob)[i] = uniformLogP;
    }
    ((int64_t*)target)[0] = 128; // exact tile boundary
    ((int64_t*)target)[1] = 300; // positive ignore_index > C
    for (uint64_t c = 0; c < cols; ++c) {
        ((float*)weight)[c] = 2.0f;
    }

    auto* td = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);
    td->reduction = 1; // mean
    td->ignoreIndex = 300;
    td->labelSmoothing = 0.0f;
    td->rowVal = rows;
    td->colVal = cols;
    td->frontCoreNum = 1;
    td->tailCoreNum = 0;
    td->usedCoreNum = 1;
    td->frontRowNum = rows;
    td->tailRowNum = 0;
    td->alignColLoopNum = 128;
    td->colLoop = 2;
    td->colLoopNumTail = 0;
    td->targetSize = 32;
    td->targetCastSize = 32;
    td->gradLossSize = 0;
    td->gradLossFp32Size = 0;
    td->ignoreSize = 32;
    td->maskSize = 32;
    td->targetWeightSize = 32;
    td->tBuf2Size = 32;
    td->tBuf3Size = 64;

    ICPU_SET_TILING_KEY(31);
    ICPU_RUN_KF(cross_entropy_loss_grad, 1, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, x_grad,
                workspace, (uint8_t*)td);

    float* xg = (float*)x_grad;
    for (uint64_t c = 0; c < cols; ++c) {
        float expectedRow0 = (c == 128) ? (uniformP - 1.0f) : uniformP;
        EXPECT_NEAR(xg[c], expectedRow0, 1e-4f) << "row0 col=" << c;
        EXPECT_FLOAT_EQ(xg[cols + c], 0.0f) << "row1 col=" << c;
    }

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(cross_entropy_loss_grad_test, test_case_zero_weight_valid_and_mixed_ignore_fp32)
{
    const uint64_t rows = 2;
    const uint64_t cols = 64;
    size_t gradLossByteSize = 1 * sizeof(float);
    size_t logProbByteSize = rows * cols * sizeof(float);
    size_t targetByteSize = rows * sizeof(int64_t);
    size_t weightByteSize = cols * sizeof(float);
    size_t xGradByteSize = rows * cols * sizeof(float);
    size_t tilingDataSize = sizeof(CrossEntropyLossGradTilingData);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* grad_loss = (uint8_t*)AscendC::GmAlloc(gradLossByteSize + 32);
    uint8_t* log_prob = (uint8_t*)AscendC::GmAlloc(logProbByteSize + 32);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize + 32);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize + 32);
    uint8_t* grad_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* lse_for_zloss = (uint8_t*)AscendC::GmAlloc(0);
    uint8_t* x_grad = (uint8_t*)AscendC::GmAlloc(xGradByteSize + 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024 + 256);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize + 32);

    *(float*)grad_loss = 1.0f;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        ((float*)log_prob)[i] = -4.158883f;
    }
    for (uint64_t c = 0; c < cols; ++c) {
        ((float*)weight)[c] = (c < 2) ? 0.0f : 1.0f;
    }

    auto* td = reinterpret_cast<CrossEntropyLossGradTilingData*>(tiling);
    td->reduction = 1; // mean
    td->ignoreIndex = 255;
    td->labelSmoothing = 0.0f;
    td->rowVal = rows;
    td->colVal = cols;
    td->frontCoreNum = 1;
    td->tailCoreNum = 0;
    td->usedCoreNum = 1;
    td->frontRowNum = rows;
    td->tailRowNum = 0;
    td->alignColLoopNum = 0;
    td->colLoop = 0;
    td->colLoopNumTail = cols;
    td->targetSize = 32;
    td->targetCastSize = 32;
    td->gradLossSize = 0;
    td->gradLossFp32Size = 0;
    td->ignoreSize = 32;
    td->maskSize = 32;
    td->targetWeightSize = 32;
    td->tBuf2Size = 32;
    td->tBuf3Size = 64;

    // Case 1: all valid targets have zero weight -> weightSum == 0, PyTorch produces NaN
    ((int64_t*)target)[0] = 0;
    ((int64_t*)target)[1] = 1;
    ICPU_SET_TILING_KEY(31);
    ICPU_RUN_KF(cross_entropy_loss_grad, 1, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, x_grad,
                workspace, (uint8_t*)td);
    float* xg = (float*)x_grad;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        EXPECT_TRUE(std::isnan(xg[i])) << "valid_zero_weight idx=" << i;
    }

    // Case 2: row 0 valid with zero weight -> NaN; row 1 ignored -> 0.0f
    ((int64_t*)target)[0] = 0;
    ((int64_t*)target)[1] = 255;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        xg[i] = 123.0f;
    }
    ICPU_SET_TILING_KEY(31);
    ICPU_RUN_KF(cross_entropy_loss_grad, 1, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, x_grad,
                workspace, (uint8_t*)td);
    for (uint64_t c = 0; c < cols; ++c) {
        EXPECT_TRUE(std::isnan(xg[c])) << "mixed row0 col=" << c;
        EXPECT_FLOAT_EQ(xg[cols + c], 0.0f) << "mixed row1 col=" << c;
    }

    AscendC::GmFree(grad_loss);
    AscendC::GmFree(log_prob);
    AscendC::GmFree(target);
    AscendC::GmFree(weight);
    AscendC::GmFree(x_grad);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
