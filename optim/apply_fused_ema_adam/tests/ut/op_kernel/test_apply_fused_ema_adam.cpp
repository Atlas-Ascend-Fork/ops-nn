/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_apply_fused_ema_adam_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void apply_fused_ema_adam(GM_ADDR grad, GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR s,
                                                           GM_ADDR step, GM_ADDR var_ref, GM_ADDR m_ref, GM_ADDR v_ref,
                                                           GM_ADDR s_ref, GM_ADDR workspace, GM_ADDR tiling);

class apply_fused_ema_adam_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "apply_fused_ema_adam_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "apply_fused_ema_adam_test TearDown\n" << std::endl; }
};

template <typename T>
void VerifyApplyFusedEmaAdamOutputs(const T* grad, const T* var, const T* m, const T* v, const T* s,
                                    const int64_t* step, const T* varOut, const T* mOut, const T* vOut, const T* sOut,
                                    size_t count, uint64_t mode, uint64_t biasCorrection, float tolerance)
{
    constexpr float lr = 1e-3f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float eps = 1e-8f;
    constexpr float emaDecay = 0.5f;
    constexpr float weightDecay = 0.5f;
    const float stepValue = static_cast<float>(step[0]);
    const float beta1Correction = biasCorrection == 1 ? 1.0f - std::pow(beta1, stepValue) : 1.0f;
    const float beta2Correction = biasCorrection == 1 ? 1.0f - std::pow(beta2, stepValue) : 1.0f;
    float maxVarError = 0.0f;
    float maxMError = 0.0f;
    float maxVError = 0.0f;
    float maxSError = 0.0f;

    auto updateMaxError = [](T actual, float expected, float& maxError) {
        const float actualValue = static_cast<float>(actual);
        const float expectedValue = static_cast<float>(static_cast<T>(expected));
        if (!std::isfinite(actualValue) || !std::isfinite(expectedValue)) {
            maxError = std::numeric_limits<float>::infinity();
            return;
        }
        const float scaledError = std::fabs(actualValue - expectedValue) / std::max(1.0f, std::fabs(expectedValue));
        maxError = std::max(maxError, scaledError);
    };

    for (size_t i = 0; i < count; ++i) {
        const float varValue = static_cast<float>(var[i]);
        float gradValue = static_cast<float>(grad[i]);
        if (mode == 0) {
            gradValue += weightDecay * varValue;
        }

        const float nextM = beta1 * static_cast<float>(m[i]) + (1.0f - beta1) * gradValue;
        const float gradSquared = gradValue * gradValue;
        const float nextV = beta2 * static_cast<float>(v[i]) + (1.0f - beta2) * gradSquared;
        float update = (nextM * (1.0f / beta1Correction)) / (std::sqrt(nextV * (1.0f / beta2Correction)) + eps);
        if (mode == 1) {
            update += weightDecay * varValue;
        }

        const float nextVar = varValue - lr * update;
        const float nextS = emaDecay * static_cast<float>(s[i]) + (1.0f - emaDecay) * nextVar;
        updateMaxError(varOut[i], nextVar, maxVarError);
        updateMaxError(mOut[i], nextM, maxMError);
        updateMaxError(vOut[i], nextV, maxVError);
        updateMaxError(sOut[i], nextS, maxSError);
    }

    EXPECT_LE(maxVarError, tolerance) << "var output mismatch";
    EXPECT_LE(maxMError, tolerance) << "m output mismatch";
    EXPECT_LE(maxVError, tolerance) << "v output mismatch";
    EXPECT_LE(maxSError, tolerance) << "s output mismatch";
}

static void InitDefaultTilingData(uint8_t* tiling)
{
    ApplyFusedEmaAdamUtTilingData defaultTiling;
    memcpy(tiling, &defaultTiling, sizeof(defaultTiling));
}

TEST_F(apply_fused_ema_adam_test, test_case_float32_mode_0_bias_0)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'f32' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(float);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(float);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 0;
    tilingData->biasCorrection = 0;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 8;
    tilingData->coreCalcMax = 5448;
    tilingData->frontCalcExtra = 4718;
    tilingData->tailCalcExtra = 4717;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(102);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<float>(
        reinterpret_cast<const float*>(grad), reinterpret_cast<const float*>(var), reinterpret_cast<const float*>(m),
        reinterpret_cast<const float*>(v), reinterpret_cast<const float*>(s), reinterpret_cast<const int64_t*>(step),
        reinterpret_cast<const float*>(var_ref), reinterpret_cast<const float*>(m_ref),
        reinterpret_cast<const float*>(v_ref), reinterpret_cast<const float*>(s_ref), 32 * 64280, 0, 0, 1e-4f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(apply_fused_ema_adam_test, test_case_float32_mode_1_bias_1)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'f32' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(float);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(float);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 1;
    tilingData->biasCorrection = 1;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 7;
    tilingData->coreCalcMax = 6128;
    tilingData->frontCalcExtra = 6086;
    tilingData->tailCalcExtra = 6085;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(102);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<float>(
        reinterpret_cast<const float*>(grad), reinterpret_cast<const float*>(var), reinterpret_cast<const float*>(m),
        reinterpret_cast<const float*>(v), reinterpret_cast<const float*>(s), reinterpret_cast<const int64_t*>(step),
        reinterpret_cast<const float*>(var_ref), reinterpret_cast<const float*>(m_ref),
        reinterpret_cast<const float*>(v_ref), reinterpret_cast<const float*>(s_ref), 32 * 64280, 1, 1, 1e-4f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(apply_fused_ema_adam_test, test_case_float16_mode_0_bias_1)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'f16' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(half);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(half);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 0;
    tilingData->biasCorrection = 1;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 12;
    tilingData->coreCalcMax = 3632;
    tilingData->frontCalcExtra = 2902;
    tilingData->tailCalcExtra = 2901;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(101);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<half>(
        reinterpret_cast<const half*>(grad), reinterpret_cast<const half*>(var), reinterpret_cast<const half*>(m),
        reinterpret_cast<const half*>(v), reinterpret_cast<const half*>(s), reinterpret_cast<const int64_t*>(step),
        reinterpret_cast<const half*>(var_ref), reinterpret_cast<const half*>(m_ref),
        reinterpret_cast<const half*>(v_ref), reinterpret_cast<const half*>(s_ref), 32 * 64280, 0, 1, 2e-3f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(apply_fused_ema_adam_test, test_case_float16_mode_1_bias_0)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'f16' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(half);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(half);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 1;
    tilingData->biasCorrection = 0;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 11;
    tilingData->coreCalcMax = 4080;
    tilingData->frontCalcExtra = 2054;
    tilingData->tailCalcExtra = 2053;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(101);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<half>(
        reinterpret_cast<const half*>(grad), reinterpret_cast<const half*>(var), reinterpret_cast<const half*>(m),
        reinterpret_cast<const half*>(v), reinterpret_cast<const half*>(s), reinterpret_cast<const int64_t*>(step),
        reinterpret_cast<const half*>(var_ref), reinterpret_cast<const half*>(m_ref),
        reinterpret_cast<const half*>(v_ref), reinterpret_cast<const half*>(s_ref), 32 * 64280, 1, 0, 2e-3f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(apply_fused_ema_adam_test, test_case_bfloat16_mode_0_bias_0)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'bf16' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(DT_BF16);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(DT_BF16);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 0;
    tilingData->biasCorrection = 0;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 12;
    tilingData->coreCalcMax = 3632;
    tilingData->frontCalcExtra = 2902;
    tilingData->tailCalcExtra = 2901;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(100);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<DT_BF16>(
        reinterpret_cast<const DT_BF16*>(grad), reinterpret_cast<const DT_BF16*>(var),
        reinterpret_cast<const DT_BF16*>(m), reinterpret_cast<const DT_BF16*>(v), reinterpret_cast<const DT_BF16*>(s),
        reinterpret_cast<const int64_t*>(step), reinterpret_cast<const DT_BF16*>(var_ref),
        reinterpret_cast<const DT_BF16*>(m_ref), reinterpret_cast<const DT_BF16*>(v_ref),
        reinterpret_cast<const DT_BF16*>(s_ref), 32 * 64280, 0, 0, 1e-2f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(apply_fused_ema_adam_test, test_case_bfloat16_mode_1_bias_1)
{
    system("cp -rf "
           "../../../../optim/apply_fused_ema_adam/tests/ut/op_kernel/apply_fused_ema_adam_data ./");
    system("chmod -R 755 ./apply_fused_ema_adam_data/");
    ASSERT_EQ(system("cd ./apply_fused_ema_adam_data/ && python3 gen_data.py 'bf16' '[32, 64280]' '[1, 8]' '[-5, 5]' "),
              0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    size_t inputSize = 32 * 64280 * sizeof(DT_BF16);
    size_t inputStepSize = 1 * 8 * sizeof(int64_t);
    size_t outputSize = 32 * 64280 * sizeof(DT_BF16);
    size_t tilingSize = sizeof(ApplyFusedEmaAdamUtTilingData);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* m = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* v = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* s = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* step = (uint8_t*)AscendC::GmAlloc(inputStepSize);

    uint8_t* var_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* m_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* v_ref = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* s_ref = (uint8_t*)AscendC::GmAlloc(outputSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    InitDefaultTilingData(tiling);
    uint32_t blockDim = 48;

    ApplyFusedEmaAdamUtTilingData* tilingData = reinterpret_cast<ApplyFusedEmaAdamUtTilingData*>(tiling);
    tilingData->mode = 1;
    tilingData->biasCorrection = 1;
    tilingData->frontCoreNum = 16;
    tilingData->tailCoreNum = 32;
    tilingData->coreCalcNum = 42854;
    tilingData->loopNum = 11;
    tilingData->coreCalcMax = 4080;
    tilingData->frontCalcExtra = 2054;
    tilingData->tailCalcExtra = 2053;

    ReadFile("./apply_fused_ema_adam_data/grad.bin", inputSize, grad, inputSize);
    ReadFile("./apply_fused_ema_adam_data/var.bin", inputSize, var, inputSize);
    ReadFile("./apply_fused_ema_adam_data/m.bin", inputSize, m, inputSize);
    ReadFile("./apply_fused_ema_adam_data/v.bin", inputSize, v, inputSize);
    ReadFile("./apply_fused_ema_adam_data/s.bin", inputSize, s, inputSize);
    ReadFile("./apply_fused_ema_adam_data/step.bin", inputStepSize, step, inputStepSize);

    ICPU_SET_TILING_KEY(100);
    ICPU_RUN_KF(apply_fused_ema_adam, blockDim, grad, var, m, v, s, step, var_ref, m_ref, v_ref, s_ref, workspace,
                tiling);

    WriteFile("./apply_fused_ema_adam_data/out_var.bin", var_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_m.bin", m_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_v.bin", v_ref, outputSize);
    WriteFile("./apply_fused_ema_adam_data/out_s.bin", s_ref, outputSize);
    VerifyApplyFusedEmaAdamOutputs<DT_BF16>(
        reinterpret_cast<const DT_BF16*>(grad), reinterpret_cast<const DT_BF16*>(var),
        reinterpret_cast<const DT_BF16*>(m), reinterpret_cast<const DT_BF16*>(v), reinterpret_cast<const DT_BF16*>(s),
        reinterpret_cast<const int64_t*>(step), reinterpret_cast<const DT_BF16*>(var_ref),
        reinterpret_cast<const DT_BF16*>(m_ref), reinterpret_cast<const DT_BF16*>(v_ref),
        reinterpret_cast<const DT_BF16*>(s_ref), 32 * 64280, 1, 1, 1e-2f);

    AscendC::GmFree(grad);
    AscendC::GmFree(var);
    AscendC::GmFree(m);
    AscendC::GmFree(v);
    AscendC::GmFree(s);
    AscendC::GmFree(step);
    AscendC::GmFree(var_ref);
    AscendC::GmFree(m_ref);
    AscendC::GmFree(v_ref);
    AscendC::GmFree(s_ref);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
