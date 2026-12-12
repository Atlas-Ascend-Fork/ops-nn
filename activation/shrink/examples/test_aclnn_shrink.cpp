/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <exception>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_shrink.h"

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

class AclResources {
public:
    explicit AclResources(int32_t deviceId) : deviceId_(deviceId) {}
    AclResources(const AclResources&) = delete;
    AclResources& operator=(const AclResources&) = delete;

    ~AclResources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        if (self != nullptr) {
            aclDestroyTensor(self);
        }
        if (lambd != nullptr) {
            aclDestroyScalar(lambd);
        }
        if (bias != nullptr) {
            aclDestroyScalar(bias);
        }
        if (out != nullptr) {
            aclDestroyTensor(out);
        }
        if (selfDeviceAddr != nullptr) {
            aclrtFree(selfDeviceAddr);
        }
        if (outDeviceAddr != nullptr) {
            aclrtFree(outDeviceAddr);
        }
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSelected_) {
            aclrtResetDevice(deviceId_);
        }
        if (initialized_) {
            aclFinalize();
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        initialized_ = true;
        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSelected_ = true;
        ret = aclrtCreateStream(&stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream stream = nullptr;
    aclTensor* self = nullptr;
    aclScalar* lambd = nullptr;
    aclScalar* bias = nullptr;
    aclTensor* out = nullptr;
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;

private:
    int32_t deviceId_;
    bool initialized_ = false;
    bool deviceSelected_ = false;
};

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return 1);
    return 0;
}

int main(int argc, char** argv)
try {
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // deviceId 可由命令行参数指定（如 ./test_aclnn_shrink 6），缺省为 0；
    // 亦可用环境变量 ASCEND_RT_VISIBLE_DEVICES 把逻辑设备映射到物理设备
    int32_t deviceId = (argc > 1) ? static_cast<int32_t>(strtol(argv[1], nullptr, 10)) : 0;
    AclResources resources(deviceId);
    auto& stream = resources.stream;
    auto ret = resources.Init();
    // check根据自己的需要处理
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> selfShape = {4, 2};
    std::vector<int64_t> outShape = {4, 2};
    auto& selfDeviceAddr = resources.selfDeviceAddr;
    auto& outDeviceAddr = resources.outDeviceAddr;
    auto& self = resources.self;
    auto& lambd = resources.lambd;
    auto& bias = resources.bias;
    auto& out = resources.out;
    auto& workspaceAddr = resources.workspaceAddr;
    uint64_t workspaceSize = 0;
    std::vector<float> selfHostData = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    float lambdValue = 0.5f;
    float biasValue = 0.0;
    // 创建self aclTensor，已创建资源由 resources 自动释放
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建lambd aclScalar
    lambd = aclCreateScalar(&lambdValue, aclDataType::ACL_FLOAT);
    CHECK_RET(lambd != nullptr, LOG_PRINT("aclCreateScalar(lambd) failed.\n"); return 1);
    // 创建bias aclScalar
    bias = aclCreateScalar(&biasValue, aclDataType::ACL_FLOAT);
    CHECK_RET(bias != nullptr, LOG_PRINT("aclCreateScalar(bias) failed.\n"); return 1);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    aclOpExecutor* executor = nullptr;
    // 调用aclnnShrink第一段接口
    ret = aclnnShrinkGetWorkspaceSize(self, lambd, bias, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnShrinkGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnShrink第二段接口
    ret = aclnnShrink(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnShrink failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. resources 在正常返回、提前返回或异常退出时自动释放资源
    return 0;
} catch (const std::exception& error) {
    LOG_PRINT("Shrink sample failed: %s\n", error.what());
    return 1;
}
