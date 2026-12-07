/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

extern "C" __global__ __aicore__ void sync_bn_training_update(GM_ADDR mean, GM_ADDR running_mean,
                                                              GM_ADDR running_mean_update, GM_ADDR workspace,
                                                              GM_ADDR tiling);

// 与 op_kernel/arch35/sync_bn_training_update_tilingdata.h 的布局保持一致
struct EleBaseTilingData {
    int64_t dim0;
    int32_t coreNum;
    int32_t ubFormer;
    int64_t blockFormer;
    int64_t blockNum;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t elemNum;
    uint64_t scheMode;
};

struct SyncBNTrainingUpdateTilingData {
    EleBaseTilingData baseTiling;
    float momentum;
};

class sync_bn_training_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "sync_bn_training_update_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "sync_bn_training_update_test TearDown\n" << endl; }
};

namespace {
constexpr int64_t kElemNum = 256;
constexpr uint32_t kBlockDim = 1;
constexpr size_t kWorkspaceSize = 16U * 1024U * 1024U;

// CPU 仿真执行一次 kernel，返回 running_mean_update 的全部元素。
vector<float> RunSyncBnTrainingUpdate(float momentum, float meanValue, float runningMeanValue)
{
    const size_t tensorByteSize = static_cast<size_t>(kElemNum) * sizeof(float);
    uint8_t* mean = static_cast<uint8_t*>(AscendC::GmAlloc(tensorByteSize));
    uint8_t* runningMean = static_cast<uint8_t*>(AscendC::GmAlloc(tensorByteSize));
    uint8_t* runningMeanUpdate = static_cast<uint8_t*>(AscendC::GmAlloc(tensorByteSize));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(kWorkspaceSize));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SyncBNTrainingUpdateTilingData)));

    if (mean == nullptr || runningMean == nullptr || runningMeanUpdate == nullptr || workspace == nullptr ||
        tiling == nullptr) {
        ADD_FAILURE() << "GmAlloc failed";
        return {};
    }

    auto* meanPtr = reinterpret_cast<float*>(mean);
    auto* runningMeanPtr = reinterpret_cast<float*>(runningMean);
    auto* outPtr = reinterpret_cast<float*>(runningMeanUpdate);
    for (int64_t i = 0; i < kElemNum; ++i) {
        meanPtr[i] = meanValue;
        runningMeanPtr[i] = runningMeanValue;
        outPtr[i] = -12345.0f; // 便于发现"根本没有写输出"的假绿
    }
    std::memset(workspace, 0, kWorkspaceSize);

    auto* tilingData = reinterpret_cast<SyncBNTrainingUpdateTilingData*>(tiling);
    std::memset(tilingData, 0, sizeof(SyncBNTrainingUpdateTilingData));
    tilingData->baseTiling.dim0 = kElemNum;
    tilingData->baseTiling.coreNum = static_cast<int32_t>(kBlockDim);
    tilingData->baseTiling.ubFormer = 1024;
    tilingData->baseTiling.blockFormer = kElemNum;
    tilingData->baseTiling.blockNum = kBlockDim;
    tilingData->baseTiling.ubLoopOfFormerBlock = 1;
    tilingData->baseTiling.ubLoopOfTailBlock = 1;
    tilingData->baseTiling.ubTailOfFormerBlock = kElemNum;
    tilingData->baseTiling.ubTailOfTailBlock = kElemNum;
    tilingData->baseTiling.elemNum = kElemNum;
    tilingData->baseTiling.scheMode = 1;
    tilingData->momentum = momentum;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_bn_training_update, kBlockDim, mean, runningMean, runningMeanUpdate, workspace,
                reinterpret_cast<uint8_t*>(tilingData));

    vector<float> result(outPtr, outPtr + kElemNum);

    AscendC::GmFree(mean);
    AscendC::GmFree(runningMean);
    AscendC::GmFree(runningMeanUpdate);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    return result;
}

void ExpectAllClose(const vector<float>& actual, float expected, float absTol)
{
    ASSERT_EQ(actual.size(), static_cast<size_t>(kElemNum));
    for (int64_t i = 0; i < kElemNum; ++i) {
        EXPECT_NEAR(actual[static_cast<size_t>(i)], expected, absTol) << "index=" << i;
    }
}
} // namespace

// 账本 2884 的判别用例：m→1 时 rn - rn*m 发生大数相消（旧实现 0.0009994507，误差 1.9e-3）；
// 稳定形式 (1-m)*rn 的结果为 0.0010013580。
TEST_F(sync_bn_training_update_test, momentum_near_one_no_cancellation)
{
    // momentum 以 fp32 存储为 0.9999899864196777，1-m = 1.0013580322265625e-05
    vector<float> out = RunSyncBnTrainingUpdate(0.99999f, 0.0f, 100.0f);
    ExpectAllClose(out, 0.0010013580322265625f, 1e-7f);
}

// 常规动量回归：3.5*0.1 + 2*(1-0.1) = 2.15
TEST_F(sync_bn_training_update_test, momentum_typical_value)
{
    vector<float> out = RunSyncBnTrainingUpdate(0.1f, 3.5f, 2.0f);
    ExpectAllClose(out, 2.15f, 1e-6f);
}

// 边界 m=1：结果等于 mean
TEST_F(sync_bn_training_update_test, momentum_one_boundary)
{
    vector<float> out = RunSyncBnTrainingUpdate(1.0f, 3.5f, 2.0f);
    ExpectAllClose(out, 3.5f, 1e-6f);
}

// 边界 m=0：结果等于 running_mean
TEST_F(sync_bn_training_update_test, momentum_zero_boundary)
{
    vector<float> out = RunSyncBnTrainingUpdate(0.0f, 3.5f, 2.0f);
    ExpectAllClose(out, 2.0f, 1e-6f);
}
