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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "fake_quant_affine_cachemask_fp32.h"
#include "fake_quant_affine_cachemask_fp16.h"

using namespace std;

static_assert(sizeof(FakeQuantAffineCachemaskTilingData) == 72, "tiling ABI size mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, quantMin) == 0, "quantMin offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, quantMax) == 8, "quantMax offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, loopNum) == 16, "loopNum offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, remainNum) == 24, "remainNum offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, calcLength) == 32, "calcLength offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, headNum) == 40, "headNum offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, dataPerRepeat) == 48, "dataPerRepeat offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, totalLengthAligned) == 56,
              "totalLengthAligned offset mismatch");
static_assert(offsetof(FakeQuantAffineCachemaskTilingData, tileLength) == 64, "tileLength offset mismatch");

extern "C" __global__ __aicore__ void fake_quant_affine_cachemask(GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point,
                                                                  GM_ADDR y, GM_ADDR mask, GM_ADDR workspace,
                                                                  GM_ADDR tiling);

extern "C" __global__ __aicore__ void fake_quant_affine_cachemask_zp_matrix_ut(GM_ADDR x, GM_ADDR scale,
                                                                               GM_ADDR zero_point, GM_ADDR y,
                                                                               GM_ADDR mask, GM_ADDR workspace,
                                                                               GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        FakeQuantAffineCachemaskN::FakeQuantAffineCachemaskFp32<float, int32_t> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        FakeQuantAffineCachemaskN::FakeQuantAffineCachemaskFp32<float, float> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        FakeQuantAffineCachemaskN::FakeQuantAffineCachemaskFp16<half, int32_t> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(4)) {
        FakeQuantAffineCachemaskN::FakeQuantAffineCachemaskFp16<half, half> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    }
}
class fake_quant_affine_achemask_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "fake_quant_affine_achemask_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "fake_quant_affine_achemask_test TearDown\n" << endl; }
};

TEST_F(fake_quant_affine_achemask_test, test_case_fp32)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t totalLength = 1;

    // inputs
    size_t x_size = totalLength * sizeof(float);
    size_t scale_size = sizeof(float);
    size_t zero_point_size = sizeof(int32_t);
    size_t y_size = totalLength * sizeof(float);
    size_t mask_size = totalLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    system("cp -r "
           "../../../../quant/fake_quant_affine_cachemask/tests/ut/op_kernel/fake_quant_affine_cachemask_data ./");
    system("chmod -R 755 ./fake_quant_affine_cachemask_data/");
    system("cd ./fake_quant_affine_cachemask_data/ && rm -rf ./*bin");
    system("cd ./fake_quant_affine_cachemask_data/ && python3 gen_data.py 1 float32");
    system("cd ./fake_quant_affine_cachemask_data/ && python3 gen_tiling.py 1 float32 1 1");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/fake_quant_affine_cachemask_data/data.bin", x_size, x, x_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/scale.bin", scale_size, scale, scale_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/zero_point.bin", zero_point_size, zero_point, zero_point_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

    FakeQuantAffineCachemaskTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(
        tiling);
    tilingDatafromBin->quantMin = -200;
    tilingDatafromBin->quantMax = 200;
    tilingDatafromBin->loopNum = 1;
    tilingDatafromBin->remainNum = 0;
    tilingDatafromBin->calcLength = 1;
    tilingDatafromBin->headNum = 1;
    tilingDatafromBin->dataPerRepeat = 64;
    tilingDatafromBin->totalLengthAligned = 8;
    tilingDatafromBin->tileLength = 2688;

    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(fake_quant_affine_cachemask, blockDim, x, scale, zero_point, y, mask, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(fake_quant_affine_achemask_test, test_case_fp16)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t totalLength = 1;

    // inputs
    size_t x_size = totalLength * sizeof(half);
    size_t scale_size = sizeof(half);
    size_t zero_point_size = sizeof(int32_t);
    size_t y_size = totalLength * sizeof(half);
    size_t mask_size = totalLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    system("cp -r "
           "../../../../quant/fake_quant_affine_cachemask/tests/ut/op_kernel/fake_quant_affine_cachemask_data ./");
    system("chmod -R 755 ./fake_quant_affine_cachemask_data/");
    system("cd ./fake_quant_affine_cachemask_data/ && rm -rf ./*bin");
    system("cd ./fake_quant_affine_cachemask_data/ && python3 gen_data.py 1 float16");
    system("cd ./fake_quant_affine_cachemask_data/ && python3 gen_tiling.py 1 float16 1 1");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/fake_quant_affine_cachemask_data/data.bin", x_size, x, x_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/scale.bin", scale_size, scale, scale_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/zero_point.bin", zero_point_size, zero_point, zero_point_size);
    ReadFile(path + "/fake_quant_affine_cachemask_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

    FakeQuantAffineCachemaskTilingData* tilingDatafromBin = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(
        tiling);
    tilingDatafromBin->quantMin = -200;
    tilingDatafromBin->quantMax = 200;
    tilingDatafromBin->loopNum = 1;
    tilingDatafromBin->remainNum = 0;
    tilingDatafromBin->calcLength = 1;
    tilingDatafromBin->headNum = 1;
    tilingDatafromBin->dataPerRepeat = 128;
    tilingDatafromBin->totalLengthAligned = 16;
    tilingDatafromBin->tileLength = 3968;

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(fake_quant_affine_cachemask, blockDim, x, scale, zero_point, y, mask, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(fake_quant_affine_achemask_test, test_case_fp16_mask_range_beyond_half_precision)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    const uint32_t totalLength = 4;

    size_t x_size = totalLength * sizeof(half);
    size_t scale_size = sizeof(half);
    size_t zero_point_size = sizeof(int32_t);
    size_t y_size = totalLength * sizeof(half);
    size_t mask_size = totalLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    const float xHost[4] = {327.6f, 327.7f, 327.7f, 328.0f};
    for (uint32_t i = 0; i < totalLength; i++) {
        ((half*)x)[i] = (half)xHost[i];
    }
    ((half*)scale)[0] = (half)0.01f;
    ((int32_t*)zero_point)[0] = 0;
    for (uint32_t i = 0; i < totalLength; i++) {
        mask[i] = 0xFF;
    }

    FakeQuantAffineCachemaskTilingData* tilingData = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    tilingData->quantMin = 0;
    tilingData->quantMax = 32767;
    tilingData->loopNum = 1;
    tilingData->remainNum = 0;
    tilingData->calcLength = totalLength;
    tilingData->headNum = 1;
    tilingData->dataPerRepeat = 128;
    tilingData->totalLengthAligned = 16;
    tilingData->tileLength = 3968;

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(fake_quant_affine_cachemask, blockDim, x, scale, zero_point, y, mask, workspace,
                (uint8_t*)(tilingData));

    EXPECT_EQ(mask[0], 1);
    EXPECT_EQ(mask[1], 0);
    EXPECT_EQ(mask[2], 0);
    EXPECT_EQ(mask[3], 0);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(fake_quant_affine_achemask_test, test_case_fp16_nan_inf)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // 260 elements = one full 256-element tile (2 repeats) + a 4-element tail.
    // Allocate by the 32B-aligned length to match totalLengthAligned.
    const uint32_t totalLength = 260;
    const uint32_t alignedLength = 272;
    size_t x_size = alignedLength * sizeof(half);
    size_t scale_size = sizeof(half);
    size_t zero_point_size = sizeof(float);
    size_t y_size = alignedLength * sizeof(half);
    size_t mask_size = alignedLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (uint32_t i = 0; i < alignedLength; ++i) {
        ((half*)x)[i] = (half)1.0f;
    }
    // Use explicit half bit patterns: casting float NaN to half on this toolchain yields +Inf.
    // Head of the first tile.
    ((uint16_t*)x)[0] = 0x3C00U; // 1.0
    ((uint16_t*)x)[1] = 0x7E00U; // NaN
    ((uint16_t*)x)[2] = 0x7C00U; // +Inf
    ((uint16_t*)x)[3] = 0xFC00U; // -Inf
    // Tail tile: offset 256, length 4.
    ((uint16_t*)x)[256] = 0x3C00U; // 1.0
    ((uint16_t*)x)[257] = 0x7E00U; // NaN
    ((uint16_t*)x)[258] = 0x7C00U; // +Inf
    ((uint16_t*)x)[259] = 0xFC00U; // -Inf
    ((half*)scale)[0] = (half)0.05f;
    *(float*)zero_point = 120.0f;
    for (uint32_t i = 0; i < alignedLength; ++i) {
        mask[i] = 0xFF;
    }

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = 0;
    td->quantMax = 255;
    td->loopNum = 1;
    td->remainNum = 0;
    td->calcLength = totalLength;
    td->headNum = 1;
    td->dataPerRepeat = 128;
    td->totalLengthAligned = alignedLength;
    td->tileLength = 256;

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    half* yh = (half*)y;
    EXPECT_NEAR((float)yh[0], 1.0f, 1e-3f);
    // PyTorch semantics: NaN -> quant_min, i.e. (0 - 120) * 0.05 = -6.0.
    EXPECT_NEAR((float)yh[1], -6.0f, 1e-3f);
    EXPECT_NEAR((float)yh[2], 6.75f, 1e-3f);
    EXPECT_NEAR((float)yh[3], -6.0f, 1e-3f);
    EXPECT_EQ(mask[0], 1);
    EXPECT_EQ(mask[1], 0);
    EXPECT_EQ(mask[2], 0);
    EXPECT_EQ(mask[3], 0);

    // Tail tile must use the same NaN/Inf semantics.
    EXPECT_NEAR((float)yh[256], 1.0f, 1e-3f);
    EXPECT_NEAR((float)yh[257], -6.0f, 1e-3f);
    EXPECT_NEAR((float)yh[258], 6.75f, 1e-3f);
    EXPECT_NEAR((float)yh[259], -6.0f, 1e-3f);
    EXPECT_EQ(mask[256], 1);
    EXPECT_EQ(mask[257], 0);
    EXPECT_EQ(mask[258], 0);
    EXPECT_EQ(mask[259], 0);

    // Negative quant_min distinguishes NaN -> quant_min from NaN -> 0.
    *(float*)zero_point = 0.0f;
    td->quantMin = -128;
    td->quantMax = 127;
    for (uint32_t i = 0; i < alignedLength; ++i) {
        mask[i] = 0xFF;
    }
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    EXPECT_NEAR((float)yh[0], 1.0f, 1e-3f);
    EXPECT_NEAR((float)yh[1], -6.4f, 1e-2f); // NaN -> quant_min
    EXPECT_NEAR((float)yh[2], 6.35f, 1e-2f); // +Inf -> quant_max
    EXPECT_NEAR((float)yh[3], -6.4f, 1e-2f); // -Inf -> quant_min
    EXPECT_EQ(mask[0], 1);
    EXPECT_EQ(mask[1], 0);
    EXPECT_EQ(mask[2], 0);
    EXPECT_EQ(mask[3], 0);
    EXPECT_NEAR((float)yh[256], 1.0f, 1e-3f);
    EXPECT_NEAR((float)yh[257], -6.4f, 1e-2f);
    EXPECT_NEAR((float)yh[258], 6.35f, 1e-2f);
    EXPECT_NEAR((float)yh[259], -6.4f, 1e-2f);
    EXPECT_EQ(mask[256], 1);
    EXPECT_EQ(mask[257], 0);
    EXPECT_EQ(mask[258], 0);
    EXPECT_EQ(mask[259], 0);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(fake_quant_affine_achemask_test, test_case_fp32_nan_inf)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // 260 elements = one full 256-element tile (4 repeats) + a 4-element tail.
    // Allocate by the 32B-aligned length to match totalLengthAligned.
    const uint32_t totalLength = 260;
    const uint32_t alignedLength = 264;
    size_t x_size = alignedLength * sizeof(float);
    size_t scale_size = sizeof(float);
    size_t zero_point_size = sizeof(float);
    size_t y_size = alignedLength * sizeof(float);
    size_t mask_size = alignedLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (uint32_t i = 0; i < alignedLength; ++i) {
        ((float*)x)[i] = 1.0f;
    }
    // Head of the first tile.
    ((float*)x)[0] = 1.0f;
    ((float*)x)[1] = std::numeric_limits<float>::quiet_NaN();
    ((float*)x)[2] = std::numeric_limits<float>::infinity();
    ((float*)x)[3] = -std::numeric_limits<float>::infinity();
    // Tail tile: offset 256, length 4.
    ((float*)x)[256] = 1.0f;
    ((float*)x)[257] = std::numeric_limits<float>::quiet_NaN();
    ((float*)x)[258] = std::numeric_limits<float>::infinity();
    ((float*)x)[259] = -std::numeric_limits<float>::infinity();
    ((float*)scale)[0] = 0.05f;
    *(float*)zero_point = 120.0f;
    for (uint32_t i = 0; i < alignedLength; ++i) {
        mask[i] = 0xFF;
    }

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = 0;
    td->quantMax = 255;
    td->loopNum = 1;
    td->remainNum = 0;
    td->calcLength = totalLength;
    td->headNum = 1;
    td->dataPerRepeat = 64;
    td->totalLengthAligned = alignedLength;
    td->tileLength = 256;

    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    float* yf = (float*)y;
    EXPECT_NEAR(yf[0], 1.0f, 1e-5f);
    // PyTorch semantics: NaN -> quant_min, i.e. (0 - 120) * 0.05 = -6.0.
    EXPECT_NEAR(yf[1], -6.0f, 1e-5f);
    EXPECT_NEAR(yf[2], 6.75f, 1e-5f);
    EXPECT_NEAR(yf[3], -6.0f, 1e-5f);
    EXPECT_EQ(mask[0], 1);
    EXPECT_EQ(mask[1], 0);
    EXPECT_EQ(mask[2], 0);
    EXPECT_EQ(mask[3], 0);

    // Tail tile must use the same NaN/Inf semantics.
    EXPECT_NEAR(yf[256], 1.0f, 1e-5f);
    EXPECT_NEAR(yf[257], -6.0f, 1e-5f);
    EXPECT_NEAR(yf[258], 6.75f, 1e-5f);
    EXPECT_NEAR(yf[259], -6.0f, 1e-5f);
    EXPECT_EQ(mask[256], 1);
    EXPECT_EQ(mask[257], 0);
    EXPECT_EQ(mask[258], 0);
    EXPECT_EQ(mask[259], 0);

    // Negative quant_min distinguishes NaN -> quant_min from NaN -> 0.
    *(float*)zero_point = 0.0f;
    td->quantMin = -128;
    td->quantMax = 127;
    for (uint32_t i = 0; i < alignedLength; ++i) {
        mask[i] = 0xFF;
    }
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    EXPECT_NEAR(yf[0], 1.0f, 1e-5f);
    EXPECT_NEAR(yf[1], -6.4f, 1e-5f); // NaN -> quant_min
    EXPECT_NEAR(yf[2], 6.35f, 1e-5f); // +Inf -> quant_max
    EXPECT_NEAR(yf[3], -6.4f, 1e-5f); // -Inf -> quant_min
    EXPECT_EQ(mask[0], 1);
    EXPECT_EQ(mask[1], 0);
    EXPECT_EQ(mask[2], 0);
    EXPECT_EQ(mask[3], 0);
    EXPECT_NEAR(yf[256], 1.0f, 1e-5f);
    EXPECT_NEAR(yf[257], -6.4f, 1e-5f);
    EXPECT_NEAR(yf[258], 6.35f, 1e-5f);
    EXPECT_NEAR(yf[259], -6.4f, 1e-5f);
    EXPECT_EQ(mask[256], 1);
    EXPECT_EQ(mask[257], 0);
    EXPECT_EQ(mask[258], 0);
    EXPECT_EQ(mask[259], 0);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(fake_quant_affine_achemask_test, test_case_fp16_nan_multi_fp32_repeat_and_empty_tile)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    const uint32_t totalLength = 256;
    size_t x_size = totalLength * sizeof(half);
    size_t scale_size = sizeof(half);
    size_t zero_point_size = sizeof(float);
    size_t y_size = totalLength * sizeof(half);
    size_t mask_size = totalLength * sizeof(uint8_t);
    size_t tiling_data_size = sizeof(FakeQuantAffineCachemaskTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(zero_point_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(mask_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (uint32_t i = 0; i < totalLength; ++i) {
        if ((i % 2) == 0) {
            ((uint16_t*)x)[i] = 0x7E00U; // NaN across all four 64-element FP32 repeats
        } else {
            ((half*)x)[i] = (half)5.0f;
        }
        mask[i] = 0xFF;
    }
    ((half*)scale)[0] = (half)1.0f;
    *(float*)zero_point = 0.0f;

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = -128;
    td->quantMax = 127;
    td->loopNum = 1;
    td->remainNum = 0;
    td->calcLength = totalLength;
    td->headNum = 1;
    td->dataPerRepeat = 128;
    td->totalLengthAligned = totalLength;
    td->tileLength = 256;

    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    half* yh = (half*)y;
    for (uint32_t i = 0; i < totalLength; ++i) {
        if ((i % 2) == 0) {
            EXPECT_NEAR((float)yh[i], -128.0f, 1e-2f) << "idx=" << i;
            EXPECT_EQ(mask[i], 0) << "idx=" << i;
        } else {
            EXPECT_NEAR((float)yh[i], 5.0f, 1e-2f) << "idx=" << i;
            EXPECT_EQ(mask[i], 1) << "idx=" << i;
        }
    }

    // Empty calcLength == 0 must return immediately without uint32_t tileNum - 1 underflow.
    td->calcLength = 0;
    td->totalLengthAligned = 0;
    ICPU_SET_TILING_KEY(2);
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);
    ICPU_SET_TILING_KEY(1);
    td->dataPerRepeat = 64;
    ICPU_RUN_KF(fake_quant_affine_cachemask, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(fake_quant_affine_achemask_test, test_case_sub_channel_multicore_fp32_and_fp16)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // Part 1: FP32 per-tensor (headNum=1, calcLength=3107) across 4 sub-cores (3-4 tiles/core with
    // double-buffer slot reuse, partial final tile, and NaN/Inf).
    {
        const uint32_t calcLen = 3107;
        const uint32_t blockDim = 4;
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(float));
        uint8_t* scale = (uint8_t*)AscendC::GmAlloc(sizeof(float));
        uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(sizeof(float));
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(float));
        uint8_t* mask = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(uint8_t));
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

        auto* xf = reinterpret_cast<float*>(x);
        for (uint32_t i = 0; i < calcLen; ++i) {
            xf[i] = static_cast<float>(static_cast<int32_t>(i % 400) - 200) * 0.05f;
            mask[i] = 0xFF;
        }
        xf[1] = std::numeric_limits<float>::quiet_NaN();
        xf[2] = std::numeric_limits<float>::infinity();
        xf[3] = -std::numeric_limits<float>::infinity();
        xf[calcLen - 3] = std::numeric_limits<float>::quiet_NaN();
        xf[calcLen - 2] = std::numeric_limits<float>::infinity();
        xf[calcLen - 1] = -std::numeric_limits<float>::infinity();
        *reinterpret_cast<float*>(scale) = 0.05f;
        *reinterpret_cast<float*>(zero_point) = 0.0f;

        auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
        td->quantMin = -128;
        td->quantMax = 127;
        td->loopNum = 1;
        td->remainNum = 0;
        td->calcLength = calcLen;
        td->headNum = 1;
        td->dataPerRepeat = 64;
        td->totalLengthAligned = ((calcLen + 7U) / 8U) * 8U;
        td->tileLength = 256;

        ICPU_SET_TILING_KEY(1);
        ICPU_RUN_KF(fake_quant_affine_cachemask, blockDim, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

        auto* yf = reinterpret_cast<float*>(y);
        for (uint32_t i = 0; i < calcLen; ++i) {
            float xi = xf[i];
            float refY = 0.0f;
            uint8_t refM = 0;
            if (std::isnan(xi)) {
                refY = -128.0f * 0.05f;
                refM = 0;
            } else if (std::isinf(xi)) {
                refY = (xi > 0.0f ? 127.0f : -128.0f) * 0.05f;
                refM = 0;
            } else {
                float q = std::nearbyint(xi / 0.05f);
                refM = (q >= -128.0f && q <= 127.0f) ? 1 : 0;
                float qc = q < -128.0f ? -128.0f : (q > 127.0f ? 127.0f : q);
                refY = qc * 0.05f;
            }
            EXPECT_NEAR(yf[i], refY, 1e-5f) << "fp32 idx=" << i;
            EXPECT_EQ(mask[i], refM) << "fp32 idx=" << i;
        }

        AscendC::GmFree(x);
        AscendC::GmFree(scale);
        AscendC::GmFree(zero_point);
        AscendC::GmFree(y);
        AscendC::GmFree(mask);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }

    // Part 2: FP16 small-channel (headNum=3, 32-aligned calcLength=1600) across 6 cores (2 sub-cores/channel,
    // 800 elems/core = 4 tiles with slot reuse and 32-elem partial tail).
    {
        const uint32_t headNum = 3;
        const uint32_t calcLen = 1600;
        const uint32_t totalLen = headNum * calcLen;
        const uint32_t blockDim = 6;
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(half));
        uint8_t* scale = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(half));
        uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(float));
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(half));
        uint8_t* mask = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(uint8_t));
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

        const float scales[3] = {0.0625f, 0.125f, 0.25f};
        const float zps[3] = {10.0f, 0.0f, -5.0f};
        for (uint32_t h = 0; h < headNum; ++h) {
            ((half*)scale)[h] = (half)scales[h];
            ((float*)zero_point)[h] = zps[h];
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                ((half*)x)[idx] = (half)(static_cast<float>(static_cast<int32_t>(c % 300) - 150) * scales[h]);
                mask[idx] = 0xFF;
            }
            const uint16_t nanBits = 0x7E00U;
            std::memcpy(x + (h * calcLen + 1) * sizeof(half), &nanBits, sizeof(nanBits));           // NaN in sub-core 0
            std::memcpy(x + (h * calcLen + calcLen - 1) * sizeof(half), &nanBits, sizeof(nanBits)); // NaN in sub-core 1
        }

        auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
        td->quantMin = -128;
        td->quantMax = 127;
        td->loopNum = 1;
        td->remainNum = 0;
        td->calcLength = calcLen;
        td->headNum = headNum;
        td->dataPerRepeat = 128;
        td->totalLengthAligned = ((calcLen + 15U) / 16U) * 16U;
        td->tileLength = 256;

        ICPU_SET_TILING_KEY(2);
        ICPU_RUN_KF(fake_quant_affine_cachemask, blockDim, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

        auto* yh = reinterpret_cast<half*>(y);
        for (uint32_t h = 0; h < headNum; ++h) {
            float sc = static_cast<float>(((half*)scale)[h]);
            float zp = zps[h];
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                if (c == 1 || c == calcLen - 1) {
                    EXPECT_NEAR((float)yh[idx], (-128.0f - zp) * sc, 5e-2f) << "fp16 nan h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp16 nan h=" << h << " c=" << c;
                } else {
                    float xi = static_cast<float>(((half*)x)[idx]);
                    float q = std::nearbyint(xi / sc + zp);
                    uint8_t refM = (q >= -128.0f && q <= 127.0f) ? 1 : 0;
                    float qc = q < -128.0f ? -128.0f : (q > 127.0f ? 127.0f : q);
                    float refY = static_cast<float>(static_cast<half>((qc - zp) * sc));
                    EXPECT_NEAR((float)yh[idx], refY, 1e-2f) << "fp16 h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], refM) << "fp16 h=" << h << " c=" << c;
                }
            }
        }

        AscendC::GmFree(x);
        AscendC::GmFree(scale);
        AscendC::GmFree(zero_point);
        AscendC::GmFree(y);
        AscendC::GmFree(mask);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }

    // Part 3: True IEEE-754 division half-integer boundary (87.5 / 7.0 == 12.5 -> rint = 12, not 13) plus
    // multi-chunk (> 2048) SelectTensorTensor NaN/Inf mask parity using production tile lengths (5184 / 7168)
    // and guard bytes on unaligned multi-channel.
    {
        const uint32_t headNum = 3;
        const uint32_t calcLen = 2051;
        const uint32_t totalLen = headNum * calcLen;
        const uint32_t guardBytes = 64;
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(float));
        uint8_t* scale = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(float));
        uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(float));
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(float) + guardBytes);
        uint8_t* mask = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(uint8_t) + guardBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

        for (uint32_t i = 0; i < totalLen; ++i) {
            ((float*)x)[i] = 87.5f;
        }
        for (uint32_t h = 0; h < headNum; ++h) {
            uint32_t base = h * calcLen;
            ((float*)x)[base + 1] = std::numeric_limits<float>::quiet_NaN();
            ((float*)x)[base + 2] = std::numeric_limits<float>::infinity();
            ((float*)x)[base + 3] = -std::numeric_limits<float>::infinity();
            ((float*)x)[base + calcLen - 3] = std::numeric_limits<float>::quiet_NaN();
            ((float*)x)[base + calcLen - 2] = std::numeric_limits<float>::infinity();
            ((float*)x)[base + calcLen - 1] = -std::numeric_limits<float>::infinity();
            ((float*)scale)[h] = 7.0f;
            ((float*)zero_point)[h] = 0.0f;
        }
        std::memset(y, 0xA5, totalLen * sizeof(float) + guardBytes);
        std::memset(mask, 0xA5, totalLen + guardBytes);

        auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
        td->quantMin = 0;
        td->quantMax = 12;
        td->loopNum = 1;
        td->remainNum = 0;
        td->calcLength = calcLen;
        td->headNum = headNum;
        td->dataPerRepeat = 64;
        td->totalLengthAligned = ((calcLen + 7U) / 8U) * 8U;
        td->tileLength = 5184;

        ICPU_SET_TILING_KEY(1);
        ICPU_RUN_KF(fake_quant_affine_cachemask, headNum, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);
        for (uint32_t h = 0; h < headNum; ++h) {
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                if (c == 1 || c == 3 || c == calcLen - 3 || c == calcLen - 1) {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 0.0f) << "fp32 qmax=12 special h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp32 qmax=12 special h=" << h << " c=" << c;
                } else if (c == 2 || c == calcLen - 2) {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 84.0f) << "fp32 qmax=12 +inf h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp32 qmax=12 +inf h=" << h << " c=" << c;
                } else {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 84.0f) << "fp32 div tie qmax=12 idx=" << idx;
                    EXPECT_EQ(mask[idx], 1) << "fp32 div tie qmax=12 idx=" << idx;
                }
            }
        }
        for (uint32_t g = 0; g < guardBytes; ++g) {
            EXPECT_EQ(y[totalLen * sizeof(float) + g], 0xA5U) << "fp32 y guard=" << g;
            EXPECT_EQ(mask[totalLen + g], 0xA5U) << "fp32 mask guard=" << g;
        }

        td->quantMax = 127;
        ICPU_RUN_KF(fake_quant_affine_cachemask, headNum, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);
        for (uint32_t h = 0; h < headNum; ++h) {
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                if (c == 1 || c == 3 || c == calcLen - 3 || c == calcLen - 1) {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 0.0f) << "fp32 qmax=127 special h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp32 qmax=127 special h=" << h << " c=" << c;
                } else if (c == 2 || c == calcLen - 2) {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 889.0f) << "fp32 qmax=127 +inf h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp32 qmax=127 +inf h=" << h << " c=" << c;
                } else {
                    EXPECT_FLOAT_EQ(((float*)y)[idx], 84.0f) << "fp32 div tie qmax=127 idx=" << idx;
                    EXPECT_EQ(mask[idx], 1) << "fp32 div tie qmax=127 idx=" << idx;
                }
            }
        }

        // FP16 production tileLength = 7168 with 87.5 / 7.0 == 12.5 exact tie + multi-chunk NaN/Inf.
        uint8_t* xFp16 = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(half));
        uint8_t* scaleFp16 = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(half));
        uint8_t* yFp16 = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(half) + guardBytes);
        for (uint32_t i = 0; i < totalLen; ++i) {
            ((half*)xFp16)[i] = (half)87.5f;
        }
        for (uint32_t h = 0; h < headNum; ++h) {
            uint32_t base = h * calcLen;
            // Use explicit half bit patterns: casting float NaN to half on this toolchain yields +Inf.
            const uint16_t nanBits = 0x7E00U;
            const uint16_t posInfBits = 0x7C00U;
            const uint16_t negInfBits = 0xFC00U;
            std::memcpy(xFp16 + (base + 1) * sizeof(half), &nanBits, sizeof(nanBits));
            std::memcpy(xFp16 + (base + 2) * sizeof(half), &posInfBits, sizeof(posInfBits));
            std::memcpy(xFp16 + (base + 3) * sizeof(half), &negInfBits, sizeof(negInfBits));
            std::memcpy(xFp16 + (base + calcLen - 3) * sizeof(half), &nanBits, sizeof(nanBits));
            std::memcpy(xFp16 + (base + calcLen - 2) * sizeof(half), &posInfBits, sizeof(posInfBits));
            std::memcpy(xFp16 + (base + calcLen - 1) * sizeof(half), &negInfBits, sizeof(negInfBits));
            ((half*)scaleFp16)[h] = (half)7.0f;
        }
        std::memset(yFp16, 0xA5, totalLen * sizeof(half) + guardBytes);
        std::memset(mask, 0xA5, totalLen + guardBytes);
        td->quantMax = 12;
        td->dataPerRepeat = 128;
        td->totalLengthAligned = ((calcLen + 15U) / 16U) * 16U;
        td->tileLength = 7168;

        ICPU_SET_TILING_KEY(2);
        ICPU_RUN_KF(fake_quant_affine_cachemask, headNum, xFp16, scaleFp16, zero_point, yFp16, mask, workspace,
                    (uint8_t*)td);
        for (uint32_t h = 0; h < headNum; ++h) {
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                if (c == 1 || c == 3 || c == calcLen - 3 || c == calcLen - 1) {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 0.0f, 1e-2f)
                        << "fp16 qmax=12 special h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp16 qmax=12 special h=" << h << " c=" << c;
                } else if (c == 2 || c == calcLen - 2) {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 84.0f, 1e-2f) << "fp16 qmax=12 +inf h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp16 qmax=12 +inf h=" << h << " c=" << c;
                } else {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 84.0f, 1e-2f) << "fp16 div tie qmax=12 idx=" << idx;
                    EXPECT_EQ(mask[idx], 1) << "fp16 div tie qmax=12 idx=" << idx;
                }
            }
        }
        for (uint32_t g = 0; g < guardBytes; ++g) {
            EXPECT_EQ(yFp16[totalLen * sizeof(half) + g], 0xA5U) << "fp16 y guard=" << g;
            EXPECT_EQ(mask[totalLen + g], 0xA5U) << "fp16 mask guard=" << g;
        }

        td->quantMax = 127;
        ICPU_RUN_KF(fake_quant_affine_cachemask, headNum, xFp16, scaleFp16, zero_point, yFp16, mask, workspace,
                    (uint8_t*)td);
        for (uint32_t h = 0; h < headNum; ++h) {
            for (uint32_t c = 0; c < calcLen; ++c) {
                uint32_t idx = h * calcLen + c;
                if (c == 1 || c == 3 || c == calcLen - 3 || c == calcLen - 1) {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 0.0f, 1e-2f)
                        << "fp16 qmax=127 special h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp16 qmax=127 special h=" << h << " c=" << c;
                } else if (c == 2 || c == calcLen - 2) {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 889.0f, 1.0f) << "fp16 qmax=127 +inf h=" << h << " c=" << c;
                    EXPECT_EQ(mask[idx], 0) << "fp16 qmax=127 +inf h=" << h << " c=" << c;
                } else {
                    EXPECT_NEAR((float)((half*)yFp16)[idx], 84.0f, 1e-2f) << "fp16 div tie qmax=127 idx=" << idx;
                    EXPECT_EQ(mask[idx], 1) << "fp16 div tie qmax=127 idx=" << idx;
                }
            }
        }

        AscendC::GmFree(xFp16);
        AscendC::GmFree(scaleFp16);
        AscendC::GmFree(yFp16);
        AscendC::GmFree(x);
        AscendC::GmFree(scale);
        AscendC::GmFree(zero_point);
        AscendC::GmFree(y);
        AscendC::GmFree(mask);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
}

namespace {
template <typename ElemT>
void SetSpecialBits(ElemT* buf, uint32_t idx, int kind)
{
    // kind: 0=+0.0, 1=-0.0, 2=NaN, 3=+Inf, 4=-Inf
    if constexpr (sizeof(ElemT) == sizeof(float)) {
        static const uint32_t kBits[5] = {0x00000000U, 0x80000000U, 0x7FC00000U, 0x7F800000U, 0xFF800000U};
        std::memcpy(static_cast<void*>(buf + idx), &kBits[kind], sizeof(float));
    } else {
        static const uint16_t kBits[5] = {0x0000U, 0x8000U, 0x7E00U, 0x7C00U, 0xFC00U};
        std::memcpy(static_cast<void*>(buf + idx), &kBits[kind], sizeof(uint16_t));
    }
}

template <typename ElemT, typename ZpT>
void RunOddZpTieAndSpecialCase(uint64_t tilingKey, bool isIntZp)
{
    const uint32_t calcLen = 64;
    const uint32_t guardBytes = 64;
    const bool isFp16 = (sizeof(ElemT) == sizeof(half));
    const uint32_t alignElem = isFp16 ? 16U : 8U;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(ElemT));
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(sizeof(ElemT));
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(sizeof(ZpT));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(ElemT) + guardBytes);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(uint8_t) + guardBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

    auto* xPtr = reinterpret_cast<ElemT*>(x);
    for (uint32_t i = 0; i < calcLen; ++i) {
        xPtr[i] = static_cast<ElemT>(87.5f);
    }
    SetSpecialBits(xPtr, 1, 2); // NaN
    SetSpecialBits(xPtr, 2, 3); // +Inf
    SetSpecialBits(xPtr, 3, 4); // -Inf
    xPtr[4] = static_cast<ElemT>(-7.0f);
    xPtr[5] = static_cast<ElemT>(-14.0f);
    *reinterpret_cast<ElemT*>(scale) = static_cast<ElemT>(7.0f);
    *reinterpret_cast<ZpT*>(zero_point) = static_cast<ZpT>(1.0f);

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = 0;
    td->quantMax = 13;
    td->loopNum = 1;
    td->remainNum = 0;
    td->calcLength = calcLen;
    td->headNum = 1;
    td->dataPerRepeat = isFp16 ? 128U : 64U;
    td->totalLengthAligned = ((calcLen + alignElem - 1U) / alignElem) * alignElem;
    td->tileLength = isFp16 ? 7168U : 5184U;

    const float tol = isFp16 ? 1e-2f : 1e-5f;
    // Pass 1: [0, 13] — int32 zp gives round(12.5)+1=13 (y=84, mask=1); float/half zp gives round(13.5)=14 (y=84,
    // mask=0).
    std::memset(y, 0xA5, calcLen * sizeof(ElemT) + guardBytes);
    std::memset(mask, 0xA5, calcLen + guardBytes);
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(fake_quant_affine_cachemask_zp_matrix_ut, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    auto* yPtr = reinterpret_cast<ElemT*>(y);
    for (uint32_t i = 0; i < calcLen; ++i) {
        if (i == 1 || i == 3) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=13 i=" << i;
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=13 i=" << i;
        } else if (i == 2) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), 84.0f, tol) << "key=" << tilingKey << " qmax=13 +inf";
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=13 +inf";
        } else if (i == 4) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=13 lower_eq";
            EXPECT_EQ(mask[i], 1) << "key=" << tilingKey << " qmax=13 lower_eq";
        } else if (i == 5) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=13 lower_lt";
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=13 lower_lt";
        } else {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), 84.0f, tol) << "key=" << tilingKey << " qmax=13 tie i=" << i;
            EXPECT_EQ(mask[i], isIntZp ? 1 : 0) << "key=" << tilingKey << " qmax=13 tie i=" << i;
        }
    }
    for (uint32_t g = 0; g < guardBytes; ++g) {
        EXPECT_EQ(y[calcLen * sizeof(ElemT) + g], 0xA5U) << "key=" << tilingKey << " y guard=" << g;
        EXPECT_EQ(mask[calcLen + g], 0xA5U) << "key=" << tilingKey << " mask guard=" << g;
    }

    // Pass 2: [0, 127] — int32 zp gives y=84, mask=1; float/half zp gives y=91, mask=1.
    td->quantMax = 127;
    std::memset(y, 0xA5, calcLen * sizeof(ElemT) + guardBytes);
    std::memset(mask, 0xA5, calcLen + guardBytes);
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(fake_quant_affine_cachemask_zp_matrix_ut, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    const float expectTieY = isIntZp ? 84.0f : 91.0f;
    for (uint32_t i = 0; i < calcLen; ++i) {
        if (i == 1 || i == 3) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=127 i=" << i;
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=127 i=" << i;
        } else if (i == 2) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), 882.0f, tol) << "key=" << tilingKey << " qmax=127 +inf";
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=127 +inf";
        } else if (i == 4) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=127 lower_eq";
            EXPECT_EQ(mask[i], 1) << "key=" << tilingKey << " qmax=127 lower_eq";
        } else if (i == 5) {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), -7.0f, tol) << "key=" << tilingKey << " qmax=127 lower_lt";
            EXPECT_EQ(mask[i], 0) << "key=" << tilingKey << " qmax=127 lower_lt";
        } else {
            EXPECT_NEAR(static_cast<float>(yPtr[i]), expectTieY, tol) << "key=" << tilingKey << " qmax=127 tie i=" << i;
            EXPECT_EQ(mask[i], 1) << "key=" << tilingKey << " qmax=127 tie i=" << i;
        }
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

template <typename ElemT, typename ZpT>
void RunFractionalZpCase(uint64_t tilingKey)
{
    const uint32_t calcLen = 64;
    const bool isFp16 = (sizeof(ElemT) == sizeof(half));
    const uint32_t alignElem = isFp16 ? 16U : 8U;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(ElemT));
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(sizeof(ElemT));
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(sizeof(ZpT));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(ElemT));
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(calcLen * sizeof(uint8_t));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

    auto* xPtr = reinterpret_cast<ElemT*>(x);
    for (uint32_t i = 0; i < calcLen; ++i) {
        xPtr[i] = static_cast<ElemT>(2.0f);
    }
    xPtr[0] = static_cast<ElemT>(2.0f);  // 2/2 + 0.5 = 1.5 -> 2, y = 3.0, mask = 1
    xPtr[1] = static_cast<ElemT>(4.0f);  // 4/2 + 0.5 = 2.5 -> 2, y = 3.0, mask = 1
    xPtr[2] = static_cast<ElemT>(20.0f); // 20/2 + 0.5 = 10.5 -> 10, y = 19.0, mask = 1
    xPtr[3] = static_cast<ElemT>(22.0f); // 22/2 + 0.5 = 11.5 -> 12, y = 19.0, mask = 0
    xPtr[4] = static_cast<ElemT>(-2.0f); // -2/2 + 0.5 = -0.5 -> 0, y = -1.0, mask = 1
    xPtr[5] = static_cast<ElemT>(-4.0f); // -4/2 + 0.5 = -1.5 -> -2, y = -1.0, mask = 0
    SetSpecialBits(xPtr, 6, 2);          // NaN -> y = -1.0, mask = 0
    SetSpecialBits(xPtr, 7, 3);          // +Inf -> y = 19.0, mask = 0
    SetSpecialBits(xPtr, 8, 4);          // -Inf -> y = -1.0, mask = 0
    *reinterpret_cast<ElemT*>(scale) = static_cast<ElemT>(2.0f);
    *reinterpret_cast<ZpT*>(zero_point) = static_cast<ZpT>(0.5f);
    std::memset(mask, 0xFF, calcLen);

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = 0;
    td->quantMax = 10;
    td->loopNum = 1;
    td->remainNum = 0;
    td->calcLength = calcLen;
    td->headNum = 1;
    td->dataPerRepeat = isFp16 ? 128U : 64U;
    td->totalLengthAligned = ((calcLen + alignElem - 1U) / alignElem) * alignElem;
    td->tileLength = isFp16 ? 7168U : 5184U;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(fake_quant_affine_cachemask_zp_matrix_ut, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    const float tol = isFp16 ? 1e-2f : 1e-5f;
    const float expectY[9] = {3.0f, 3.0f, 19.0f, 19.0f, -1.0f, -1.0f, -1.0f, 19.0f, -1.0f};
    const uint8_t expectM[9] = {1, 1, 1, 0, 1, 0, 0, 0, 0};
    auto* yPtr = reinterpret_cast<ElemT*>(y);
    for (uint32_t i = 0; i < 9; ++i) {
        EXPECT_NEAR(static_cast<float>(yPtr[i]), expectY[i], tol) << "fracZp key=" << tilingKey << " i=" << i;
        EXPECT_EQ(mask[i], expectM[i]) << "fracZp key=" << tilingKey << " i=" << i;
    }
    for (uint32_t i = 9; i < calcLen; ++i) {
        EXPECT_NEAR(static_cast<float>(yPtr[i]), 3.0f, tol) << "fracZp key=" << tilingKey << " i=" << i;
        EXPECT_EQ(mask[i], 1) << "fracZp key=" << tilingKey << " i=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

template <typename ElemT, typename ZpT>
void RunZeroScaleAndTransitionCase(uint64_t tilingKey, bool isIntZp)
{
    // 260 elems with tileLength=128 exercises 3 tiles/channel (slot reuse + 4-elem partial tail) across
    // ch0 (+0.0), ch1 (-0.0), and ch2 (2.0) on a single core.
    const uint32_t headNum = 3;
    const uint32_t calcLen = 260;
    const uint32_t totalLen = headNum * calcLen;
    const uint32_t guardBytes = 64;
    const bool isFp16 = (sizeof(ElemT) == sizeof(half));
    const uint32_t alignElem = isFp16 ? 16U : 8U;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(ElemT));
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(ElemT));
    uint8_t* zero_point = (uint8_t*)AscendC::GmAlloc(headNum * sizeof(ZpT));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(ElemT) + guardBytes);
    uint8_t* mask = (uint8_t*)AscendC::GmAlloc(totalLen * sizeof(uint8_t) + guardBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FakeQuantAffineCachemaskTilingData));

    auto* xPtr = reinterpret_cast<ElemT*>(x);
    auto* sPtr = reinterpret_cast<ElemT*>(scale);
    auto* zPtr = reinterpret_cast<ZpT*>(zero_point);
    SetSpecialBits(sPtr, 0, 0); // ch0: +0.0
    SetSpecialBits(sPtr, 1, 1); // ch1: -0.0
    sPtr[2] = static_cast<ElemT>(2.0f);
    for (uint32_t h = 0; h < headNum; ++h) {
        zPtr[h] = static_cast<ZpT>(1.0f);
        const uint32_t base = h * calcLen;
        for (uint32_t c = 0; c < calcLen; ++c) {
            xPtr[base + c] = static_cast<ElemT>(4.0f);
        }
        xPtr[base + 0] = static_cast<ElemT>(0.0f);
        xPtr[base + 1] = static_cast<ElemT>(5.0f);
        xPtr[base + 2] = static_cast<ElemT>(-5.0f);
        SetSpecialBits(xPtr, base + 3, 2); // NaN
        SetSpecialBits(xPtr, base + 4, 3); // +Inf
        SetSpecialBits(xPtr, base + 5, 4); // -Inf
        // Partial tail tile [256..259]:
        xPtr[base + 256] = static_cast<ElemT>(5.0f);
        xPtr[base + 257] = static_cast<ElemT>(-5.0f);
        SetSpecialBits(xPtr, base + 258, 2); // NaN
        SetSpecialBits(xPtr, base + 259, 3); // +Inf
    }
    std::memset(y, 0xA5, totalLen * sizeof(ElemT) + guardBytes);
    std::memset(mask, 0xA5, totalLen + guardBytes);

    auto* td = reinterpret_cast<FakeQuantAffineCachemaskTilingData*>(tiling);
    td->quantMin = -128;
    td->quantMax = 127;
    td->loopNum = headNum;
    td->remainNum = 0;
    td->calcLength = calcLen;
    td->headNum = headNum;
    td->dataPerRepeat = isFp16 ? 128U : 64U;
    td->totalLengthAligned = ((calcLen + alignElem - 1U) / alignElem) * alignElem;
    td->tileLength = 128U;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(fake_quant_affine_cachemask_zp_matrix_ut, 1, x, scale, zero_point, y, mask, workspace, (uint8_t*)td);

    const float tol = isFp16 ? 1e-2f : 1e-5f;
    auto* yPtr = reinterpret_cast<ElemT*>(y);
    // Channels 0 (+0.0) and 1 (-0.0): y == 0, mask == 0 for all elements including 0, +/-5, NaN, +/-Inf.
    for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t c = 0; c < calcLen; ++c) {
            const uint32_t idx = h * calcLen + c;
            EXPECT_FLOAT_EQ(static_cast<float>(yPtr[idx]), 0.0f)
                << "zeroScale key=" << tilingKey << " h=" << h << " c=" << c;
            EXPECT_EQ(mask[idx], 0) << "zeroScale key=" << tilingKey << " h=" << h << " c=" << c;
        }
    }
    // Channel 2 (scale=2.0, zp=1): confirms scaleTensor broadcast works cleanly after zero-scale channels.
    const uint32_t ch2 = 2U * calcLen;
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 0]), 0.0f, tol);
    EXPECT_EQ(mask[ch2 + 0], 1);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 1]), isIntZp ? 4.0f : 6.0f, tol);
    EXPECT_EQ(mask[ch2 + 1], 1);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 2]), isIntZp ? -4.0f : -6.0f, tol);
    EXPECT_EQ(mask[ch2 + 2], 1);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 3]), -258.0f, tol);
    EXPECT_EQ(mask[ch2 + 3], 0);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 4]), 252.0f, tol);
    EXPECT_EQ(mask[ch2 + 4], 0);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 5]), -258.0f, tol);
    EXPECT_EQ(mask[ch2 + 5], 0);
    for (uint32_t c = 6; c < 256; ++c) {
        EXPECT_NEAR(static_cast<float>(yPtr[ch2 + c]), 4.0f, tol) << "ch2 key=" << tilingKey << " c=" << c;
        EXPECT_EQ(mask[ch2 + c], 1) << "ch2 key=" << tilingKey << " c=" << c;
    }
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 256]), isIntZp ? 4.0f : 6.0f, tol);
    EXPECT_EQ(mask[ch2 + 256], 1);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 257]), isIntZp ? -4.0f : -6.0f, tol);
    EXPECT_EQ(mask[ch2 + 257], 1);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 258]), -258.0f, tol);
    EXPECT_EQ(mask[ch2 + 258], 0);
    EXPECT_NEAR(static_cast<float>(yPtr[ch2 + 259]), 252.0f, tol);
    EXPECT_EQ(mask[ch2 + 259], 0);
    for (uint32_t g = 0; g < guardBytes; ++g) {
        EXPECT_EQ(y[totalLen * sizeof(ElemT) + g], 0xA5U) << "zeroScale key=" << tilingKey << " y guard=" << g;
        EXPECT_EQ(mask[totalLen + g], 0xA5U) << "zeroScale key=" << tilingKey << " mask guard=" << g;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(zero_point);
    AscendC::GmFree(y);
    AscendC::GmFree(mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

TEST_F(fake_quant_affine_achemask_test, test_case_zp_dtype_matrix_and_zero_scale)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // All 4 production (x, zp) combinations on odd-zp tie (87.5 / 7.0 = 12.5, zp = 1) + NaN/Inf/bounds.
    RunOddZpTieAndSpecialCase<float, int32_t>(1, true);
    RunOddZpTieAndSpecialCase<float, float>(2, false);
    RunOddZpTieAndSpecialCase<half, int32_t>(3, true);
    RunOddZpTieAndSpecialCase<half, half>(4, false);

    // Fractional floating zero-point (zp = 0.5) for (float, float) and (half, half).
    RunFractionalZpCase<float, float>(2);
    RunFractionalZpCase<half, half>(4);

    // Zero scale (+0.0 and -0.0) followed by a nonzero channel across all 4 (x, zp) combinations.
    RunZeroScaleAndTransitionCase<float, int32_t>(1, true);
    RunZeroScaleAndTransitionCase<float, float>(2, false);
    RunZeroScaleAndTransitionCase<half, int32_t>(3, true);
    RunZeroScaleAndTransitionCase<half, half>(4, false);
}
