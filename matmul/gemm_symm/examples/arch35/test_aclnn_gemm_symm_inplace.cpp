/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * \file test_aclnn_gemm_symm_inplace.cpp
 * \brief aclnnGemmSymm inplace-mode example (C_out = alpha * (A_sym @ B) + beta * C).
 *
 * isInplace = true writes the result back into c in place: the aclnn output y MUST be
 * nullptr, and c is the in/out buffer (input addend beta*C + output C_out). No separate output
 * tensor is built.
 *
 * The kernel-mode ST (ttk kernel) already covers inplace numerics for fp16/bf16/fp32(HF32);
 * this example is the aclnn-level check for the y == nullptr / write-back-into-c contract.
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gemm_symm.h"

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

static std::vector<int64_t> MakeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d.\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d.\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d.\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

float Bf16ToFloat(uint16_t h)
{
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Allocate a device buffer of `bytes`, upload hostData, and return it; nullptr on failure.
template <typename T>
int UploadDevice(const std::vector<T>& hostData, size_t bytes, void** deviceAddr)
{
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d.\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d.\n", ret); return ret);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d.\n", ret); return ret);

    // inplace: a is (m, m) symmetric (only the fillMode="up" triangle is valid),
    // b/c are dense (m, n); the result is written back into c (y is nullptr).
    // Here bf16, m=4, n=3, alpha=beta=1 => C_out = sym(A) @ B + C.
    std::vector<int64_t> aShape = {4, 4};
    std::vector<int64_t> bShape = {4, 3};
    std::vector<int64_t> cnShape = {4, 3};
    aclDataType dtype = aclDataType::ACL_BF16;
    const size_t elem = sizeof(uint16_t);

    void* aDeviceAddr = nullptr;
    void* bDeviceAddr = nullptr;
    void* cDeviceAddr = nullptr; // c is the in/out buffer (result written back here)

    std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0x3f80);  // bf16 1.0
    std::vector<uint16_t> bHostData(GetShapeSize(bShape), 0x3f80);  // bf16 1.0
    std::vector<uint16_t> cHostData(GetShapeSize(cnShape), 0x3f80); // bf16 1.0
    CHECK_RET(UploadDevice(aHostData, aHostData.size() * elem, &aDeviceAddr) == 0, return -1);
    CHECK_RET(UploadDevice(bHostData, bHostData.size() * elem, &bDeviceAddr) == 0, return -1);
    CHECK_RET(UploadDevice(cHostData, cHostData.size() * elem, &cDeviceAddr) == 0, return -1);

    auto aStrides = MakeStrides(aShape);
    auto bStrides = MakeStrides(bShape);
    auto cnStrides = MakeStrides(cnShape);
    aclTensor* a = aclCreateTensor(aShape.data(), aShape.size(), dtype, aStrides.data(), 0, ACL_FORMAT_ND,
                                   aShape.data(), aShape.size(), aDeviceAddr);
    aclTensor* b = aclCreateTensor(bShape.data(), bShape.size(), dtype, bStrides.data(), 0, ACL_FORMAT_ND,
                                   bShape.data(), bShape.size(), bDeviceAddr);
    // c is the in/out buffer (input addend + output); inplace passes y = nullptr (no y tensor).
    aclTensor* c = aclCreateTensor(cnShape.data(), cnShape.size(), dtype, cnStrides.data(), 0, ACL_FORMAT_ND,
                                   cnShape.data(), cnShape.size(), cDeviceAddr);

    float alphaValue = 1.0f;
    float betaValue = 1.0f;
    aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
    aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
    CHECK_RET(alpha != nullptr && beta != nullptr, LOG_PRINT("aclCreateScalar failed.\n"); return -1);

    // 16-bit keeps cubeMathType 0 (keep dtype). For FLOAT32 inputs, cubeMathType MUST be 1 or 3 (HF32).
    int8_t cubeMathType = 0;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnGemmSymmGetWorkspaceSize(a, b, c, nullptr, alpha, beta, /*transposeA=*/false, /*transposeB=*/false,
                                        /*isInplace=*/true, /*fillMode=*/"up", /*side=*/"left", cubeMathType,
                                        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymmGetWorkspaceSize failed. ERROR: %d.\n", ret);
              Finalize(deviceId, stream); return -1);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return -1);
    }
    ret = aclnnGemmSymm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymm failed. ERROR: %d.\n", ret); Finalize(deviceId, stream);
              return -1);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return -1);

    // Read back from c's buffer: the result was written in place.
    auto size = GetShapeSize(cnShape);
    std::vector<uint16_t> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * elem, cDeviceAddr, size * elem, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return -1);
    // A is all-ones symmetric, B all-ones: (A @ B)[i,j] = m = 4; + C (=1) => 5.
    for (int64_t i = 0; i < size; i++) {
        float got = Bf16ToFloat(resultData[i]);
        float diff = std::fabs(got - 5.0f);
        CHECK_RET(diff < 1e-2f, LOG_PRINT("result[%ld] is: %f, expected 5.0.\n", i, got); Finalize(deviceId, stream);
                  return -1);
    }
    LOG_PRINT("aclnnGemmSymm inplace (y == nullptr, write back into c) result check: PASS.\n");

    aclDestroyTensor(a);
    aclDestroyTensor(b);
    aclDestroyTensor(c);
    aclDestroyScalar(alpha);
    aclDestroyScalar(beta);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtFree(aDeviceAddr);
    aclrtFree(bDeviceAddr);
    aclrtFree(cDeviceAddr);
    Finalize(deviceId, stream);
    return 0;
}
