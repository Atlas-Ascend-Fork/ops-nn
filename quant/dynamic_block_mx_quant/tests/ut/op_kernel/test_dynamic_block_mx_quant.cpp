/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dynamic_block_mx_quant.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/dynamic_block_mx_quant.cpp"
#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void dynamic_block_mx_quant(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2,
                                                             GM_ADDR workspace, GM_ADDR tiling);

class dynamic_block_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "dynamic_block_mx_quant_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "dynamic_block_mx_quant_test TearDown\n" << endl; }
};

TEST_F(dynamic_block_mx_quant_test, test_case_100)
{
    size_t inputXSize = 256 * 256 * sizeof(half);
    size_t outputYSize = 256 * 256 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 256 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);

    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 4;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->rowScaleNum = 8;
    tilingData->colScaleNum = 8;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 1;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 1;
    tilingData->rowUbFactor = 64;
    tilingData->colUbFactor = 256;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 1;
    tilingData->normalCoreColTileNum = 1;
    tilingData->tailCoreRowTileNum = 1;
    tilingData->tailCoreColTileNum = 1;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    ICPU_SET_TILING_KEY(0);

    auto dynamic_block_mx_quant_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace,
                                            GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4, 0>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(dynamic_block_mx_quant_kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax0)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 4;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->rowScaleNum = 8;
    tilingData->colScaleNum = 8;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 1;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 1;
    tilingData->rowUbFactor = 64;
    tilingData->colUbFactor = 256;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 1;
    tilingData->normalCoreColTileNum = 1;
    tilingData->tailCoreRowTileNum = 1;
    tilingData->tailCoreColTileNum = 1;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    tilingData->dstTypeMax = 0.0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4, 2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax6)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 4;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->rowScaleNum = 8;
    tilingData->colScaleNum = 8;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 1;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 1;
    tilingData->rowUbFactor = 64;
    tilingData->colUbFactor = 256;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 1;
    tilingData->normalCoreColTileNum = 1;
    tilingData->tailCoreRowTileNum = 1;
    tilingData->tailCoreColTileNum = 1;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    tilingData->dstTypeMax = 6.0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4, 2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(dynamic_block_mx_quant_test, test_scaleAlg2_fp4_e2m1_dstMax7)
{
    size_t inputXSize = 256 * 512 * sizeof(half);
    size_t outputYSize = 256 * 512 * sizeof(int8_t);
    size_t mxScale1Size = 256 * 8 * sizeof(int8_t);
    size_t mxScale2Size = 8 * 512 * sizeof(int8_t);
    size_t tiling_data_size = sizeof(DynamicBlockMxQuantTilingData);
    uint32_t blockDim = 2;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputXSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputYSize);
    uint8_t* mxScale1 = (uint8_t*)AscendC::GmAlloc(mxScale1Size);
    uint8_t* mxScale2 = (uint8_t*)AscendC::GmAlloc(mxScale2Size);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    DynamicBlockMxQuantTilingData* tilingData = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);

    tilingData->tilingKey = 4;
    tilingData->totalCoreNum = 64;
    tilingData->usedCoreNum = 4;
    tilingData->ubSize = 0;
    tilingData->roundMode = 4;
    tilingData->dstType = 0;
    tilingData->blockSizeRow = 32;
    tilingData->blockSizeCol = 32;
    tilingData->batchNum = 1;
    tilingData->rowNum = 256;
    tilingData->colNum = 256;
    tilingData->rowScaleNum = 8;
    tilingData->colScaleNum = 8;
    tilingData->singleBatchRowBlockLoopNum = 4;
    tilingData->rowBlockLoopNum = 4;
    tilingData->colBlockLoopNum = 1;
    tilingData->rowUbBlockLoopNum = 1;
    tilingData->colUbBlockLoopNum = 1;
    tilingData->rowUbFactor = 64;
    tilingData->colUbFactor = 256;
    tilingData->rowTileNum = 4;
    tilingData->colTileNum = 1;
    tilingData->normalCoreRowTileNum = 1;
    tilingData->normalCoreColTileNum = 1;
    tilingData->tailCoreRowTileNum = 1;
    tilingData->tailCoreColTileNum = 1;
    tilingData->rowNormalCoreNum = 4;
    tilingData->colNormalCoreNum = 1;
    tilingData->rowTailCoreNum = 0;
    tilingData->colTailCoreNum = 0;
    tilingData->dstTypeMax = 7.0;
    ICPU_SET_TILING_KEY(0);

    auto kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2, GM_ADDR workSpace, GM_ADDR tiling) {
        ::dynamic_block_mx_quant<4, 2>(x, y, mxScale1, mxScale2, workSpace, tiling);
    };
    ICPU_RUN_KF(kernel, blockDim, x, y, mxScale1, mxScale2, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(mxScale1);
    AscendC::GmFree(mxScale2);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

// ======================= 数值校验用例（CPU Debug 仿真） =======================
// 直接实例化 DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>，覆盖 fp32 输入、
// scale_alg=1 以及 alg=2 时 fp16/fp32 的 fp32 精度路径（不依赖 DTYPE_X/DTYPE_Y 宏）。
namespace numeric_check {

constexpr int64_t M = 64;
constexpr int64_t N = 64;
constexpr int64_t X_SZ = M * N;
constexpr int64_t Y_SZ = M * N;
constexpr int64_t S1_SZ = M * (N / 64) * 2; // [M, ceil(N/64), 2]
constexpr int64_t S2_SZ = (M / 64) * N * 2; // [ceil(M/64), N, 2]

template <typename TX, typename TY, AscendC::RoundMode rm, uint64_t alg>
static void DirectKernel(GM_ADDR x, GM_ADDR y, GM_ADDR s1, GM_ADDR s2, GM_ADDR ws, GM_ADDR tiling)
{
    auto* td = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);
    TPipe pipe;
    DynamicBlockMxQuant::DynamicBlockMxQuantBase<TX, TY, rm, alg> op(td, &pipe);
    op.Init(x, y, s1, s2);
    op.Process();
}

static inline void FillTiling(uint8_t* tiling, int64_t dstType, int64_t alg, float dstTypeMax)
{
    auto* td = reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling);
    std::memset(td, 0, sizeof(DynamicBlockMxQuantTilingData));
    td->totalCoreNum = 1;
    td->usedCoreNum = 1;
    td->ubSize = 262144;
    td->roundMode = 4;
    td->dstType = dstType;
    td->scaleAlg = alg;
    td->blockSizeRow = 32;
    td->blockSizeCol = 32;
    td->batchNum = 1;
    td->rowNum = M;
    td->colNum = N;
    td->singleBatchRowBlockLoopNum = 1;
    td->rowBlockLoopNum = 1;
    td->colBlockLoopNum = 1;
    td->rowUbBlockLoopNum = 1;
    td->colUbBlockLoopNum = 1;
    td->rowUbFactor = 64;
    td->colUbFactor = 256;
    td->rowTileNum = 1;
    td->colTileNum = 1;
    td->normalCoreRowTileNum = 1;
    td->normalCoreColTileNum = 1;
    td->tailCoreRowTileNum = 1;
    td->tailCoreColTileNum = 1;
    td->rowNormalCoreNum = 1;
    td->colNormalCoreNum = 1;
    td->rowTailCoreNum = 0;
    td->colTailCoreNum = 0;
    td->blockH = 64;
    td->blockW = 256;
    td->rowScaleNum = 2;
    td->colScaleNum = 2;
    td->dstTypeMax = dstTypeMax;
}

// 与 kernel 一致的 32x32 block scale 语义（host 参考）
static inline uint8_t ExpectScaleByte(float amax, int alg, float dtypeMax, int emax)
{
    if (amax == 0.0f) {
        return 0;
    }
    if (alg == 0) {
        int e = static_cast<int>(std::floor(std::log2(amax)));
        int d = e - emax + 127;
        return static_cast<uint8_t>(d < 0 ? 0 : d);
    }
    float s = amax * (1.0f / dtypeMax);
    uint32_t bits = 0;
    std::memcpy(&bits, &s, sizeof(bits));
    int exp = static_cast<int>(bits >> 23);
    uint32_t man = bits & 0x007fffffu;
    int cond = ((exp > 0 && exp < 254 && man > 0) || (exp == 0 && man > 0x00400000u)) ? 1 : 0;
    return static_cast<uint8_t>(exp + cond);
}

// 运行一个用例，blockAmax 给出 4 个块（2x2）的 amax；返回三段输出（调用者负责 GmFree）
struct Out {
    uint8_t y[Y_SZ];
    uint8_t s1[S1_SZ];
    uint8_t s2[S2_SZ];
};

template <typename TX, typename TY, AscendC::RoundMode rm, uint64_t alg>
static void RunCase(const float (&blockAmax)[2][2], int64_t dstType, float dstTypeMax, Out& out,
                    float maxLowBound = 0.0f)
{
    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(X_SZ * sizeof(TX)));
    uint8_t* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(Y_SZ));
    uint8_t* s1 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(S1_SZ));
    uint8_t* s2 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(S2_SZ));
    uint8_t* ws = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024 * 1024));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(DynamicBlockMxQuantTilingData)));
    FillTiling(tiling, dstType, static_cast<int64_t>(alg), dstTypeMax);
    reinterpret_cast<DynamicBlockMxQuantTilingData*>(tiling)->maxLowBound = maxLowBound;

    for (int64_t r = 0; r < M; r++) {
        for (int64_t c = 0; c < N; c++) {
            TX v = static_cast<TX>(blockAmax[r / 32][c / 32]);
            std::memcpy(x + (r * N + c) * sizeof(TX), &v, sizeof(TX));
        }
    }
    std::memset(s1, 0xEE, S1_SZ);
    std::memset(s2, 0xEE, S2_SZ);
    std::memset(y, 0xA5, Y_SZ);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    auto kernel = [](GM_ADDR xa, GM_ADDR ya, GM_ADDR s1a, GM_ADDR s2a, GM_ADDR wsa, GM_ADDR ta) {
        DirectKernel<TX, TY, rm, alg>(xa, ya, s1a, s2a, wsa, ta);
    };
    ICPU_RUN_KF(kernel, 1, x, y, s1, s2, ws, tiling);

    std::memcpy(out.y, y, Y_SZ);
    std::memcpy(out.s1, s1, S1_SZ);
    std::memcpy(out.s2, s2, S2_SZ);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(s1);
    AscendC::GmFree(s2);
    AscendC::GmFree(ws);
    AscendC::GmFree(tiling);
}

} // namespace numeric_check

TEST_F(dynamic_block_mx_quant_test, numeric_alg0_fp32_e5m2)
{
    using namespace numeric_check;
    const float amax[2][2] = {{1.0f, 2.0f}, {4.0f, 0.5f}};
    Out out;
    RunCase<float, fp8_e5m2_t, AscendC::RoundMode::CAST_RINT, 0>(amax, 35, 0.0f, out);
    // alg0 + e5m2: byte = floor(log2(amax)) - 15 + 127
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < 2; k++) {
            uint8_t e = ExpectScaleByte(amax[m / 32][k], 0, 0.0f, 15);
            EXPECT_EQ(static_cast<int>(out.s1[m * 2 + k]), static_cast<int>(e)) << "s1 m=" << m << " k=" << k;
        }
    }
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < 2; k++) {
            uint8_t e = ExpectScaleByte(amax[k][n / 32], 0, 0.0f, 15);
            EXPECT_EQ(static_cast<int>(out.s2[n * 2 + k]), static_cast<int>(e)) << "s2 n=" << n << " k=" << k;
        }
    }
    // 说明：ComputeY1ToFP8 在 ASCENDC_CPU_DEBUG 下不执行（见 kernel 宏保护），
    // 因此 fp8 输出只能在真机 ST 校验；此处只校验 scale。
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg1_fp32_e5m2)
{
    using namespace numeric_check;
    const float amax[2][2] = {{1.0f, 2.0f}, {4.0f, 0.5f}};
    Out out;
    RunCase<float, fp8_e5m2_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 35, 0.0f, out);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < 2; k++) {
            uint8_t e = ExpectScaleByte(amax[m / 32][k], 1, 57344.0f, 15);
            EXPECT_EQ(static_cast<int>(out.s1[m * 2 + k]), static_cast<int>(e)) << "s1 m=" << m << " k=" << k;
        }
    }
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < 2; k++) {
            uint8_t e = ExpectScaleByte(amax[k][n / 32], 1, 57344.0f, 15);
            EXPECT_EQ(static_cast<int>(out.s2[n * 2 + k]), static_cast<int>(e)) << "s2 n=" << n << " k=" << k;
        }
    }
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg1_half_and_bf16_e4m3)
{
    using namespace numeric_check;
    const float amax[2][2] = {{1.0f, 2.0f}, {4.0f, 0.5f}};
    {
        Out out;
        RunCase<half, fp8_e4m3fn_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 36, 0.0f, out);
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < 2; k++) {
                uint8_t e = ExpectScaleByte(amax[m / 32][k], 1, 448.0f, 8);
                EXPECT_EQ(static_cast<int>(out.s1[m * 2 + k]), static_cast<int>(e)) << "half s1 m=" << m;
            }
        }
    }
    {
        Out out;
        RunCase<bfloat16_t, fp8_e4m3fn_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 36, 0.0f, out);
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < 2; k++) {
                uint8_t e = ExpectScaleByte(amax[m / 32][k], 1, 448.0f, 8);
                EXPECT_EQ(static_cast<int>(out.s1[m * 2 + k]), static_cast<int>(e)) << "bf16 s1 m=" << m;
            }
        }
    }
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg2_precision_fp32_half_bf16)
{
    using namespace numeric_check;
    // fp32: amax=1.0 -> S=1/6 -> byte 125, y=4.0 -> code 6
    {
        const float amax[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
        Out out;
        RunCase<float, fp4x2_e2m1_t, AscendC::RoundMode::CAST_RINT, 2>(amax, 40, 0.0f, out);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), 125) << "fp32 s1 " << i;
            EXPECT_EQ(static_cast<int>(out.s2[i]), 125) << "fp32 s2 " << i;
        }
        for (int i = 0; i < Y_SZ / 2; i++) {
            EXPECT_EQ(static_cast<int>(out.y[i]), 0x66) << "fp32 y byte " << i;
        }
    }
    // fp16 amax=1.502 -> S=0.25033 -> 尾数非 0 进位 -> byte 126, scale=0.5, y=3.004 -> code 5
    {
        const float amax[2][2] = {{1.502f, 1.502f}, {1.502f, 1.502f}};
        Out out;
        RunCase<half, fp4x2_e2m1_t, AscendC::RoundMode::CAST_RINT, 2>(amax, 40, 0.0f, out);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), 126) << "fp16 s1 " << i;
            EXPECT_EQ(static_cast<int>(out.s2[i]), 126) << "fp16 s2 " << i;
        }
        for (int i = 0; i < Y_SZ / 2; i++) {
            EXPECT_EQ(static_cast<int>(out.y[i]), 0x55) << "fp16 y byte " << i;
        }
    }
    // bf16 amax=1.5（尾数=0x40 不进位）-> byte 125, scale=0.25, y=6.0 -> code 7（保持 bf16 语义）
    {
        const float amax[2][2] = {{1.5f, 1.5f}, {1.5f, 1.5f}};
        Out out;
        RunCase<bfloat16_t, fp4x2_e2m1_t, AscendC::RoundMode::CAST_RINT, 2>(amax, 40, 0.0f, out);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), 125) << "bf16 s1 " << i;
            EXPECT_EQ(static_cast<int>(out.s2[i]), 125) << "bf16 s2 " << i;
        }
        for (int i = 0; i < Y_SZ / 2; i++) {
            EXPECT_EQ(static_cast<int>(out.y[i]), 0x77) << "bf16 y byte " << i;
        }
    }
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg2_dstTypeMax7_fp32)
{
    using namespace numeric_check;
    // dstTypeMax=7：amax=1.0 -> S=1/7 -> E=-2（1/7=0.1428 -> ceil 0.25）-> byte 125
    const float amax[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
    Out out;
    RunCase<float, fp4x2_e2m1_t, AscendC::RoundMode::CAST_RINT, 2>(amax, 40, 7.0f, out);
    for (int i = 0; i < S1_SZ; i++) {
        EXPECT_EQ(static_cast<int>(out.s1[i]), 125) << "s1 " << i;
    }
    // y = 1/0.25 = 4 -> code 6
    for (int i = 0; i < Y_SZ / 2; i++) {
        EXPECT_EQ(static_cast<int>(out.y[i]), 0x66) << "y byte " << i;
    }
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg1_bf16_e4m3_extreme_small)
{
    using namespace numeric_check;
    // 极小 amax（fp32 正规但远低于 E8M0 下界）：scale 钳到 2^-127 (d=0)，
    // 倒数必须是 2^127（y = x*2^127），不能当成零块处理
    const float v = 7.052966104933725e-38f;
    const float amax[2][2] = {{v, v}, {v, v}};
    Out out;
    RunCase<bfloat16_t, fp8_e4m3fn_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 36, 0.0f, out);
    for (int i = 0; i < S1_SZ; i++) {
        EXPECT_EQ(static_cast<int>(out.s1[i]), 0) << "s1 " << i;
        EXPECT_EQ(static_cast<int>(out.s2[i]), 0) << "s2 " << i;
    }
    // d==0（amax 低于 E8M0 下限）时按既有语义 y 输出 0，与 alg=0 的 16bit 路径
    // 及 DynamicMxQuant 的 ComputeScaleCeilAlg 一致；y 的校验在真机 ST
    // （ttk 用例 dynamic_block_mx_quant_bf16_e4m3_alg1）。
}

TEST_F(dynamic_block_mx_quant_test, numeric_alg1_maxLowBound)
{
    using namespace numeric_check;
    // max_low_bound 把 amax 抬到 0.5：S = 0.5/57344 -> d=101 -> scale=2^-26
    // y = 1e-8 * 2^26 = 0.671 -> e5m2 0.625(0x70)? 这里只校验 scale 与单调性
    {
        const float tiny = 1.0e-8f;
        const float amax[2][2] = {{tiny, tiny}, {tiny, tiny}};
        Out out;
        RunCase<float, fp8_e5m2_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 35, 0.0f, out, 0.5f);
        // S = 0.5 * (1/57344) = 8.72e-6，exp(S)=113, man>0 -> 进位 -> d=114
        const uint8_t expect = ExpectScaleByte(0.5f, 1, 57344.0f, 15);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), static_cast<int>(expect)) << "s1 " << i;
            EXPECT_EQ(static_cast<int>(out.s2[i]), static_cast<int>(expect)) << "s2 " << i;
        }
    }
    // 全零块不受 max_low_bound 影响：scale 仍为 0
    {
        const float amax[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        Out out;
        RunCase<float, fp8_e5m2_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 35, 0.0f, out, 0.5f);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), 0) << "zero-block s1 " << i;
            EXPECT_EQ(static_cast<int>(out.s2[i]), 0) << "zero-block s2 " << i;
        }
    }
    // amax 已大于 max_low_bound 时不受影响
    {
        const float amax[2][2] = {{2.0f, 2.0f}, {2.0f, 2.0f}};
        Out out;
        RunCase<float, fp8_e5m2_t, AscendC::RoundMode::CAST_RINT, 1>(amax, 35, 0.0f, out, 0.5f);
        const uint8_t expect = ExpectScaleByte(2.0f, 1, 57344.0f, 15);
        for (int i = 0; i < S1_SZ; i++) {
            EXPECT_EQ(static_cast<int>(out.s1[i]), static_cast<int>(expect)) << "big-amax s1 " << i;
        }
    }
}
