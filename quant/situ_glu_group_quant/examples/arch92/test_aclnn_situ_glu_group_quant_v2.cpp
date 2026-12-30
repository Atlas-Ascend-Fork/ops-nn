/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_situ_glu_group_quant_v2.cpp
 * \brief aclnn example of aclnnSituGluGroupQuantV2: the hifloat4 quantization path of
 *        SituGluGroupQuant (quant_mode = 1, ascend960dt / ascend960pr). HIFLOAT4 quantization is served by
 *        this interface only; y is HIFLOAT4, two elements per byte, and y_scale is HIFLOAT4_SCALE (4 bytes
 *        per 64 elements). scaleAlg is a reserved parameter passed as 0. On other SoCs the call is
 *        rejected by the tiling with "only supported on ascend960dt and ascend960pr".
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_situ_glu_group_quant_v2.h"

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

namespace {
// aclDataType enum values (same as the target CANN version's GE types.h): 42 = ACL_HIFLOAT4,
// 43 = ACL_HIFLOAT4_SCALE. Written as numeric constants so the example also compiles with
// CANN versions whose acl headers do not define the enums yet.
constexpr aclDataType kAclHiFloat4 = static_cast<aclDataType>(42);
constexpr aclDataType kAclHiFloat4Scale = static_cast<aclDataType>(43);

// HIFLOAT4 stores two elements per byte; one scale group covers 64 elements (4 bytes)
constexpr int64_t kHiF4PerByte = 2;
constexpr int64_t kHiF4GroupElems = 64;
constexpr int64_t kSplitFactor = 2;

// quant_mode = 1 (hifloat4 quantization) with its matching dst_type = 42 (HIFLOAT4)
constexpr int64_t kQuantModeHiF4 = 1;
constexpr int64_t kDstTypeHiF4 = 42;
// scaleAlg is a reserved parameter of aclnnSituGluGroupQuantV2: it takes no effect yet, pass 0
constexpr int64_t kScaleAlgReserved = 0;
} // namespace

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

// `bytes` is the storage size behind the tensor: it differs from elementCount * sizeof(T) for
// the packed 4-bit type.
template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, size_t bytes, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. device / stream
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. input and outputs: x [8, 1024] bf16 -> y [8, 512] HIFLOAT4, y_scale [8, 8, 1] HIFLOAT4_SCALE
    //    (EPR = 512, ceil(512 / 64) = 8 scale groups per row)
    std::vector<int64_t> xShape = {8, 1024};
    int64_t epr = xShape.back() / kSplitFactor; // gate/up halves: EPR = 512 activated elements per row
    std::vector<int64_t> yShape = {8, epr};
    std::vector<int64_t> yScaleShape = {8, (epr + kHiF4GroupElems - 1) / kHiF4GroupElems, 1};
    size_t yBytes = static_cast<size_t>(GetShapeSize(yShape) / kHiF4PerByte);
    size_t yScaleBytes = static_cast<size_t>(GetShapeSize(yScaleShape) * sizeof(float));

    // simple increasing bf16 bit patterns (exponent bits of values around 1.0)
    std::vector<uint16_t> xHost(static_cast<size_t>(GetShapeSize(xShape)), 0);
    for (size_t i = 0; i < xHost.size(); i++) {
        xHost[i] = static_cast<uint16_t>(0x3f00 + i % 16);
    }
    std::vector<uint8_t> yHost(yBytes, 0);
    std::vector<float> yScaleHost(yScaleBytes / sizeof(float), 0.0f);

    void* xDevice = nullptr;
    void* yDevice = nullptr;
    void* yScaleDevice = nullptr;
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    aclTensor* yScale = nullptr;
    ret = CreateAclTensor(xHost, xShape, xHost.size() * sizeof(uint16_t), &xDevice, ACL_BF16, &x);
    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensor(yHost, yShape, yBytes, &yDevice, kAclHiFloat4, &y);
    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensor(yScaleHost, yScaleShape, yScaleBytes, &yScaleDevice, kAclHiFloat4Scale, &yScale);
    CHECK_RET(ret == 0, return ret);

    // 3. call the operator: no weight / group_index (whole-tensor mode), activate_left = false
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // dst_type_max and round_mode have no effect on the hifloat4 path; scaleAlg is reserved and passed as 0
    ret = aclnnSituGluGroupQuantV2GetWorkspaceSize(x, nullptr, nullptr, 1.0, 0.0, false, -1, kQuantModeHiF4,
                                                   kScaleAlgReserved, kDstTypeHiF4, 0.0, "rint", 1, y, yScale,
                                                   &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluGroupQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return 1);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return 1);
    }

    ret = aclnnSituGluGroupQuantV2(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluGroupQuantV2 failed. ERROR: %d\n", ret); return 1);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return 1);

    // 4. read the outputs back
    ret = aclrtMemcpy(yHost.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("memcpy y failed. ERROR: %d\n", ret); return 1);
    ret = aclrtMemcpy(yScaleHost.data(), yScaleBytes, yScaleDevice, yScaleBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("memcpy y_scale failed. ERROR: %d\n", ret); return 1);

    // 5. print the first results (one byte of y holds two fp4 values)
    for (size_t i = 0; i < std::min<size_t>(yBytes, 16); i++) {
        LOG_PRINT("y[%zu] is: 0x%02x (two fp4 values)\n", i, yHost[i]);
    }
    for (size_t i = 0; i < std::min<size_t>(yScaleHost.size(), 8); i++) {
        LOG_PRINT("y_scale[%zu] is: 0x%08x\n", i, *reinterpret_cast<const uint32_t*>(&yScaleHost[i]));
    }

    // 6. release
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(xDevice);
    aclrtFree(yDevice);
    aclrtFree(yScaleDevice);
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(yScale);
    Finalize(deviceId, stream);
    return 0;
}
