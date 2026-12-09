/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_addcmul_list.h"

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
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据复制到device侧内存上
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
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 示例中的x1_0/x1_1、x2_0/x2_1、x3_0/x3_1系列变量分别对应接口参数x1、x2、x3。
    std::vector<int64_t> x1_0Shape = {2, 3};
    std::vector<int64_t> x1_1Shape = {1, 3};
    std::vector<int64_t> scalarShape = {1, 2};
    std::vector<int64_t> x2_0Shape = {2, 3};
    std::vector<int64_t> x2_1Shape = {1, 3};
    std::vector<int64_t> x3_0Shape = {2, 3};
    std::vector<int64_t> x3_1Shape = {1, 3};
    std::vector<int64_t> outShape1 = {2, 3};
    std::vector<int64_t> outShape2 = {1, 3};
    void* x1_0DeviceAddr = nullptr;
    void* x1_1DeviceAddr = nullptr;
    void* x2_0DeviceAddr = nullptr;
    void* x2_1DeviceAddr = nullptr;
    void* x3_0DeviceAddr = nullptr;
    void* x3_1DeviceAddr = nullptr;
    void* scalarDeviceAddr = nullptr;
    void* out1DeviceAddr = nullptr;
    void* out2DeviceAddr = nullptr;
    aclTensor* x1_0 = nullptr;
    aclTensor* x1_1 = nullptr;
    aclTensor* x2_0 = nullptr;
    aclTensor* x2_1 = nullptr;
    aclTensor* x3_0 = nullptr;
    aclTensor* x3_1 = nullptr;
    aclTensor* scalar = nullptr;
    aclTensor* out1 = nullptr;
    aclTensor* out2 = nullptr;
    std::vector<float> x1_0HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> x1_1HostData = {7, 8, 9};
    std::vector<float> x2_0HostData = {4, 3, 8, 9, 3, 5};
    std::vector<float> x2_1HostData = {5, 6, 7};
    std::vector<float> x3_0HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> x3_1HostData = {7, 8, 9};
    std::vector<float> scalarHostData = {1, 2};
    std::vector<float> out1HostData(6, 0);
    std::vector<float> out2HostData(3, 0);
    // 创建x1_0 aclTensor
    ret = CreateAclTensor(x1_0HostData, x1_0Shape, &x1_0DeviceAddr, aclDataType::ACL_FLOAT, &x1_0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x1_1 aclTensor
    ret = CreateAclTensor(x1_1HostData, x1_1Shape, &x1_1DeviceAddr, aclDataType::ACL_FLOAT, &x1_1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建scalar aclTensor
    ret = CreateAclTensor(scalarHostData, scalarShape, &scalarDeviceAddr, aclDataType::ACL_FLOAT, &scalar);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x2_0 aclTensor
    ret = CreateAclTensor(x2_0HostData, x2_0Shape, &x2_0DeviceAddr, aclDataType::ACL_FLOAT, &x2_0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x2_1 aclTensor
    ret = CreateAclTensor(x2_1HostData, x2_1Shape, &x2_1DeviceAddr, aclDataType::ACL_FLOAT, &x2_1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x3_0 aclTensor
    ret = CreateAclTensor(x3_0HostData, x3_0Shape, &x3_0DeviceAddr, aclDataType::ACL_FLOAT, &x3_0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x3_1 aclTensor
    ret = CreateAclTensor(x3_1HostData, x3_1Shape, &x3_1DeviceAddr, aclDataType::ACL_FLOAT, &x3_1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out1 aclTensor
    ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out2 aclTensor
    ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<aclTensor*> tempX1{x1_0, x1_1};
    aclTensorList* tensorListX1 = aclCreateTensorList(tempX1.data(), tempX1.size());
    std::vector<aclTensor*> tempX2{x2_0, x2_1};
    aclTensorList* tensorListX2 = aclCreateTensorList(tempX2.data(), tempX2.size());
    std::vector<aclTensor*> tempX3{x3_0, x3_1};
    aclTensorList* tensorListX3 = aclCreateTensorList(tempX3.data(), tempX3.size());
    std::vector<aclTensor*> tempOutput{out1, out2};
    aclTensorList* tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnForeachAddcmulList第一段接口
    ret = aclnnForeachAddcmulListGetWorkspaceSize(tensorListX1, tensorListX2, tensorListX3, scalar, tensorListOutput,
                                                  &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcmulListGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnForeachAddcmulList第二段接口
    ret = aclnnForeachAddcmulList(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcmulList failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(outShape1);
    std::vector<float> out1Data(size, 0);
    ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                      size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
    }

    size = GetShapeSize(outShape2);
    std::vector<float> out2Data(size, 0);
    ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                      size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensorList(tensorListX1);
    aclDestroyTensorList(tensorListX2);
    aclDestroyTensorList(tensorListX3);
    aclDestroyTensor(scalar);
    aclDestroyTensorList(tensorListOutput);

    // 7.释放device资源，需要根据具体API的接口定义修改
    aclrtFree(x1_0DeviceAddr);
    aclrtFree(x1_1DeviceAddr);
    aclrtFree(x2_0DeviceAddr);
    aclrtFree(x2_1DeviceAddr);
    aclrtFree(x3_0DeviceAddr);
    aclrtFree(x3_1DeviceAddr);
    aclrtFree(scalarDeviceAddr);
    aclrtFree(out1DeviceAddr);
    aclrtFree(out2DeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
