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
 * \file test_aclnn_softmax_cross_entropy_loss.cpp
 * \brief SoftmaxCrossEntropyLoss算子aclnn两段式调用示例
 *
 * 调用方式：./test_sce_aclnn [none|sum|mean]（默认mean）
 * 覆盖场景：FP32 scores [4,5] + INT64 labels + 指定归约 + ignore_index=-100 + 无weights。
 * 示例内置float双精度golden对拍（loss与log_prop），全部通过时输出 RESULT: PASS。
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_softmax_cross_entropy_loss.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// 本算子仅在 Ascend 950 上注册内核；其余芯片上示例随算子包一起交付，但运行时跳过
bool CheckHardwareSupport()
{
    const char* socName = aclrtGetSocName();
    if (socName == nullptr) {
        LOG_PRINT("Warning: Cannot get SOC name, skip hardware check\n");
        return true;
    }
    LOG_PRINT("Current SOC: %s\n", socName);
    if (strstr(socName, "Ascend950") != nullptr || strstr(socName, "ascend950") != nullptr) {
        return true;
    }
    LOG_PRINT(
        "Warning: SoftmaxCrossEntropyLoss only supports Ascend 950, current SOC '%s' is not supported. Skip test.\n",
        socName);
    return false;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main(int argc, char* argv[])
{
    const char* reductionArg = (argc > 1) ? argv[1] : "mean";
    char* reduction = const_cast<char*>(reductionArg);

    // 1. acl初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    if (!CheckHardwareSupport()) {
        LOG_PRINT("\n=== Test SKIPPED (hardware not supported) ===\n");
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 0;
    }

    // 2. 构造输入与输出：scores [4,5] FP32，labels [4] INT64，ignore_index=-100，无weights
    const int64_t n = 4;
    const int64_t c = 5;
    std::vector<int64_t> scoresShape = {n, c};
    std::vector<float> scoresHost = {2.0F,  -5.0F, 0.5F, -0.1F, 1.0F,  0.0F, 0.0F, 1.9F, 1.4F, -3.0F,
                                     -1.0F, 2.0F,  0.5F, 3.0F,  -2.0F, 0.1F, 0.2F, 0.3F, 0.4F, 0.5F};
    std::vector<int64_t> labelsShape = {n};
    std::vector<int64_t> labelsHost = {1, 3, 0, 2};
    int64_t ignoreIndex = -100;

    aclTensor* scores = nullptr;
    void* scoresDeviceAddr = nullptr;
    ret = CreateAclTensor(scoresHost, scoresShape, &scoresDeviceAddr, aclDataType::ACL_FLOAT, &scores);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    aclTensor* labels = nullptr;
    void* labelsDeviceAddr = nullptr;
    ret = CreateAclTensor(labelsHost, labelsShape, &labelsDeviceAddr, aclDataType::ACL_INT64, &labels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 输出：reduction="none"时loss为labels形状[n]，否则为1元素标量；log_prop与scores同形
    const bool isNone = (strcmp(reduction, "none") == 0);
    aclTensor* loss = nullptr;
    void* lossDeviceAddr = nullptr;
    std::vector<int64_t> lossShape = isNone ? std::vector<int64_t>{n} : std::vector<int64_t>{1};
    std::vector<float> lossHost(lossShape[0], 0.0F);
    ret = CreateAclTensor(lossHost, lossShape, &lossDeviceAddr, aclDataType::ACL_FLOAT, &loss);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    aclTensor* logProb = nullptr;
    void* logProbDeviceAddr = nullptr;
    std::vector<float> logProbHost(n * c, 0.0F);
    ret = CreateAclTensor(logProbHost, scoresShape, &logProbDeviceAddr, aclDataType::ACL_FLOAT, &logProb);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用第一段接口：可选输入weights不存在时传nullptr
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnSoftmaxCrossEntropyLossGetWorkspaceSize(scores, labels, nullptr, ignoreIndex, reduction, loss, logProb,
                                                       &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSoftmaxCrossEntropyLossGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    LOG_PRINT("reduction=%s, workspaceSize=%lu\n", reduction, workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 4. 调用第二段接口
    ret = aclnnSoftmaxCrossEntropyLoss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSoftmaxCrossEntropyLoss failed. ERROR: %d\n", ret); return ret);

    // 5. 同步并取回输出
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    std::vector<float> lossResult(lossShape[0], 0.0F);
    ret = aclrtMemcpy(lossResult.data(), lossResult.size() * sizeof(float), lossDeviceAddr,
                      lossResult.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy loss failed. ERROR: %d\n", ret); return ret);
    std::vector<float> logProbResult(n * c, 0.0F);
    ret = aclrtMemcpy(logProbResult.data(), logProbResult.size() * sizeof(float), logProbDeviceAddr,
                      n * c * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy log_prop failed. ERROR: %d\n", ret); return ret);

    // 6. float双精度golden对拍
    std::vector<double> goldenLogProb(n * c, 0.0);
    std::vector<double> goldenLossPerRow(n, 0.0);
    for (int64_t i = 0; i < n; i++) {
        double maxVal = scoresHost[i * c];
        for (int64_t j = 1; j < c; j++) {
            if (scoresHost[i * c + j] > maxVal) {
                maxVal = scoresHost[i * c + j];
            }
        }
        double sumExp = 0.0;
        for (int64_t j = 0; j < c; j++) {
            sumExp += std::exp(scoresHost[i * c + j] - maxVal);
        }
        const double lse = maxVal + std::log(sumExp);
        for (int64_t j = 0; j < c; j++) {
            goldenLogProb[i * c + j] = scoresHost[i * c + j] - lse;
        }
        goldenLossPerRow[i] = lse - scoresHost[i * c + labelsHost[i]];
    }

    double maxLossDiff = 0.0;
    if (isNone) {
        for (int64_t i = 0; i < n; i++) {
            LOG_PRINT("loss[%ld] = %.6f (golden %.6f)\n", i, lossResult[i], goldenLossPerRow[i]);
            maxLossDiff = std::max(maxLossDiff, std::fabs(lossResult[i] - goldenLossPerRow[i]));
        }
    } else {
        double goldenLoss = 0.0;
        for (int64_t i = 0; i < n; i++) {
            goldenLoss += goldenLossPerRow[i];
        }
        if (strcmp(reduction, "mean") == 0) {
            goldenLoss /= static_cast<double>(n);
        }
        LOG_PRINT("loss[0] = %.6f (golden %.6f)\n", lossResult[0], goldenLoss);
        maxLossDiff = std::fabs(lossResult[0] - goldenLoss);
    }

    double maxLpDiff = 0.0;
    for (int64_t i = 0; i < n * c; i++) {
        maxLpDiff = std::max(maxLpDiff, std::fabs(logProbResult[i] - goldenLogProb[i]));
    }
    LOG_PRINT("max |loss - golden| = %.6e, max |log_prop - golden| = %.6e\n", maxLossDiff, maxLpDiff);
    const bool lossOk = maxLossDiff < 1e-4;
    const bool lpOk = maxLpDiff < 1e-5;
    LOG_PRINT("%s\n", (lossOk && lpOk) ? "RESULT: PASS" : "RESULT: FAIL");

    // 7. 释放资源
    aclDestroyTensor(scores);
    aclDestroyTensor(labels);
    aclDestroyTensor(loss);
    aclDestroyTensor(logProb);
    aclrtFree(scoresDeviceAddr);
    aclrtFree(labelsDeviceAddr);
    aclrtFree(lossDeviceAddr);
    aclrtFree(logProbDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (lossOk && lpOk) ? 0 : 1;
}
