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
 * \file test_batch_norm_v3.cpp
 * \brief BatchNormV3 arch35（RegBase）kernel UT —— ICPU 孪生仿真
 *
 * 覆盖 issue #14：block_split_r 模板（tiling key 600000）统计元素数 R ∈ (2^31, 2^32) 的
 * FindCofFactor uint32 回绕缺陷。kernel 只按 tiling 字段执行，与真实 tensor 大小无关：
 * 伪造 patternR = 2^31+1 触发窄化回绕，同时保持实际处理量极小（4 核 × 1 块 × 8 元素），
 * ICPU 仿真秒级完成。
 * 修复前（uint32 版 FindCofFactor）：rPowOfTow 回绕 0 → lastNFactor = 1/0 = inf →
 *   batch_mean/batch_rstd/y 全 NaN（本用例在该版本下 FAIL）；
 * 修复后（uint64 版）：输出全部有限值（本用例 PASS）。
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"

// UT（CPU debug）头里 Reg API 只在 AscendC::Reg 子空间；真机编译器另有 AscendC 直接层名字转发，
// kernel 源头内裸用 LoadAlign/Cast 等。UT 下先引入 kernel_operator.h 再把整个 Reg 子空间
// using 进 BatchNormV3Ops（与 kernel 头内 using namespace AscendC 的既定写法保持一致）。
#include "kernel_operator.h"
namespace BatchNormV3Ops {
using namespace AscendC::Reg;
}

#define DTYPE_X float
#define DTYPE_WEIGHT float
#define DTYPE_RUNNING_MEAN float
#include "../../../../op_kernel/batch_norm_v3_apt.cpp"
#undef DTYPE_X
#undef DTYPE_WEIGHT
#undef DTYPE_RUNNING_MEAN

using namespace std;

class batch_norm_v3_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "batch_norm_v3_arch35_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "batch_norm_v3_arch35_test TearDown\n" << endl; }
};

// issue #14 场景（kernel 级因果链）：patternR = 2^31+1 ∈ (2^31, 2^32)。
TEST_F(batch_norm_v3_arch35_test, block_split_r_large_r_between_2p31_and_2p32)
{
    constexpr int64_t largeR = 2147483649LL; // 2^31 + 1
    constexpr uint32_t blockDim = 4;
    constexpr int64_t rUbFactor = 64; // 每核每块实际处理 64 元素；A=8（32B 对齐，host tiling 的隐含约束，
                                      // ICPU DataCopyPad 按 block 32B 最小粒度复核）
    constexpr int64_t patternA = 8;
    // 实际处理量：4 核 × formerCoreBlockFactor(1) × rUbFactor(64) × patternA(8) = 2048 元素
    constexpr int64_t totalElems = blockDim * 1 * rUbFactor * patternA;

    size_t xByteSize = totalElems * sizeof(float);
    size_t yByteSize = totalElems * sizeof(float);
    size_t aByteSize = patternA * sizeof(float);
    size_t tilingDataSize = sizeof(BatchNormV3BlockSplitRTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* variance = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* meanOut = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* varianceOut = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* batchMean = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* batchRstd = (uint8_t*)AscendC::GmAlloc(aByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    for (int64_t i = 0; i < totalElems; i++) {
        reinterpret_cast<float*>(x)[i] = 1.0f;
    }
    for (int64_t i = 0; i < patternA; i++) {
        reinterpret_cast<float*>(gamma)[i] = 1.0f;
        reinterpret_cast<float*>(beta)[i] = 0.0f;
        reinterpret_cast<float*>(mean)[i] = 0.0f;
        reinterpret_cast<float*>(variance)[i] = 1.0f;
    }

    auto* td = reinterpret_cast<BatchNormV3BlockSplitRTilingData*>(tiling);
    td->patternR = largeR; // 唯一的 bug 触发输入：R ∈ (2^31, 2^32)
    td->patternA = patternA;
    td->patternAAlign = patternA;
    td->rUbFactor = rUbFactor;
    td->tBufUbFactor = rUbFactor; // max(rUbFactor, usedCoreNum) // max(rUbFactor, usedCoreNum)
    td->aUbFactor = patternA;
    td->aUbLoop = 1;
    td->aUbTail = patternA;
    td->formerCoreBlockFactor = 1; // 每核 1 块（伪造：与 patternR 声明值无关）
    td->tailCoreBlockFactor = 0;
    td->formerCoreNums = blockDim;
    td->tailCoreNums = 0;
    td->tailR = 0;
    // 按 host tiling 公式：binaryAddQuotient = FindBinaryQuotient(rUbFactor=64) = 64 → num=64/4=16 → K=2,Last=0
    td->binaryAddQuotient = rUbFactor; // FindBinaryQuotient(rUbFactor)
    td->binaryAddK = 2;
    td->binaryAddLast = 0;
    // lastBinaryAddQuotient = FindBinaryQuotient(usedCoreNum=4) = 4 → num=4/4=1 → K=0,Last=0
    td->lastBinaryAddQuotient = blockDim; // FindBinaryQuotient(usedCoreNum)
    td->lastBinaryAddK = 0;
    td->lastBinaryAddLast = 0;
    td->epsilon = 0.00001f;
    td->momentum = 0.1f;
    td->momentumReverse = 0.9f;

    ICPU_SET_TILING_KEY(600000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_v3, blockDim, x, gamma, beta, mean, variance, y, meanOut, varianceOut, batchMean, batchRstd,
                workspace, tiling);

    float batchMeanVal = reinterpret_cast<float*>(batchMean)[0];
    float batchRstdVal = reinterpret_cast<float*>(batchRstd)[0];
    std::cout << "block_split_r largeR: batch_mean=" << batchMeanVal << " batch_rstd=" << batchRstdVal
              << " y[0]=" << reinterpret_cast<float*>(y)[0] << std::endl;
    // 修复后：全链路有限值（bug 版为 NaN，本用例即 FAIL，形成回归防护）
    for (int64_t i = 0; i < patternA; i++) {
        EXPECT_TRUE(std::isfinite(reinterpret_cast<float*>(batchMean)[i])) << "batch_mean[" << i << "] not finite";
        EXPECT_TRUE(std::isfinite(reinterpret_cast<float*>(batchRstd)[i])) << "batch_rstd[" << i << "] not finite";
    }
    for (int64_t i = 0; i < totalElems; i++) {
        EXPECT_TRUE(std::isfinite(reinterpret_cast<float*>(y)[i])) << "y[" << i << "] not finite";
    }

    AscendC::GmFree(x);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(meanOut);
    AscendC::GmFree(varianceOut);
    AscendC::GmFree(batchMean);
    AscendC::GmFree(batchRstd);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
