/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_swiglu_group_quant_v4.h"

namespace SwigluExample {
inline int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        if (dim <= 0 || size > std::numeric_limits<int64_t>::max() / dim) {
            throw std::invalid_argument("tensor shape must be positive and fit int64");
        }
        size *= dim;
    }
    return size;
}

// Keep the example buildable with SDK headers predating the HiFloat4 enum names.
constexpr aclDataType HIF4 = static_cast<aclDataType>(42);
constexpr aclDataType HIF4_SCALE = static_cast<aclDataType>(43);

class Session {
public:
    explicit Session(int& status) : status_(status) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session()
    {
        if (pending_) {
            Record(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        }
        if (executor_ != nullptr) {
            Record(aclDestroyAclOpExecutor(executor_), "aclDestroyAclOpExecutor");
        }
        if (workspace_ != nullptr) {
            Record(aclrtFree(workspace_), "aclrtFree(workspace)");
        }
        for (auto& tensor : tensors_) {
            if (tensor->descriptor != nullptr) {
                Record(aclDestroyTensor(tensor->descriptor), "aclDestroyTensor");
            }
            if (tensor->device != nullptr) {
                Record(aclrtFree(tensor->device), "aclrtFree(tensor)");
            }
        }
        if (stream_ != nullptr) {
            Record(aclrtDestroyStream(stream_), "aclrtDestroyStream");
        }
        if (deviceSet_) {
            Record(aclrtResetDevice(deviceId_), "aclrtResetDevice");
        }
        if (initialized_) {
            Record(aclFinalize(), "aclFinalize");
        }
    }

    void Check(int result, const char* operation)
    {
        if (result != ACL_SUCCESS) {
            Record(result, operation);
            throw std::runtime_error(operation);
        }
    }

    void Init(int32_t deviceId)
    {
        deviceId_ = deviceId;
        Check(aclInit(nullptr), "aclInit");
        initialized_ = true;
        Check(aclrtSetDevice(deviceId_), "aclrtSetDevice");
        deviceSet_ = true;
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
    }

    template <typename T>
    aclTensor* CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype,
                            void** storage = nullptr)
    {
        const int64_t elements = Numel(shape);
        const bool packed = dtype == HIF4;
        const size_t elemBytes = packed ? 1 : (dtype == HIF4_SCALE ? sizeof(uint32_t) : aclDataTypeSize(dtype));
        const uint64_t storageSize = packed ? (static_cast<uint64_t>(elements) + 1) / 2 : elements;
        if (storageSize != host.size() || sizeof(T) != elemBytes ||
            host.size() > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("tensor shape, storage or dtype size mismatch");
        }
        const size_t bytes = host.size() * sizeof(T);
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        tensors_.push_back(std::make_unique<TensorResource>());
        auto& tensor = *tensors_.back();
        Check(aclrtMalloc(&tensor.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(tensor)");
        Check(aclrtMemcpy(tensor.device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
        tensor.descriptor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                            shape.data(), shape.size(), tensor.device);
        Check(tensor.descriptor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS, "aclCreateTensor");
        if (storage != nullptr) {
            *storage = tensor.device;
        }
        return tensor.descriptor;
    }

    aclOpExecutor** ExecutorAddress() { return &executor_; }

    aclOpExecutor* PrepareExecutor()
    {
        Check(aclSetAclOpExecutorRepeatable(executor_), "aclSetAclOpExecutorRepeatable");
        return executor_;
    }

    void* AllocateWorkspace(uint64_t bytes)
    {
        if (bytes > 0) {
            Check(aclrtMalloc(&workspace_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(workspace)");
        }
        return workspace_;
    }

    aclrtStream StreamForLaunch()
    {
        pending_ = true;
        return stream_;
    }

    void Synchronize()
    {
        Check(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        pending_ = false;
    }

private:
    struct TensorResource {
        void* device = nullptr;
        aclTensor* descriptor = nullptr;
    };
    void Record(int result, const char* operation)
    {
        if (result != ACL_SUCCESS) {
            std::cerr << operation << " failed: " << result << std::endl;
            if (status_ == ACL_SUCCESS) {
                status_ = result;
            }
        }
    }
    int& status_;
    int32_t deviceId_ = 0;
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool pending_ = false;
    aclrtStream stream_ = nullptr;
    aclOpExecutor* executor_ = nullptr;
    void* workspace_ = nullptr;
    std::vector<std::unique_ptr<TensorResource>> tensors_;
};
} // namespace SwigluExample

using SwigluExample::Numel;

int main(int argc, char* argv[])
{
    int status = ACL_SUCCESS;
    {
        SwigluExample::Session session(status);
        try {
            session.Init(argc > 1 ? std::stoi(argv[1]) : 0);
            const char* soc = aclrtGetSocName();
            if (soc == nullptr) {
                throw std::runtime_error("Cannot get SOC name");
            }
            std::cout << "Current SOC: " << soc << std::endl;
            const bool hif4 = strstr(soc, "Ascend960DT") != nullptr || strstr(soc, "ascend960dt") != nullptr;
            if (!hif4 && strstr(soc, "Ascend950") == nullptr && strstr(soc, "ascend950") == nullptr) {
                std::cout << "Test skipped on unsupported hardware" << std::endl;
                return ACL_SUCCESS;
            }
            const int64_t quantMode = hif4 ? 4 : 0;
            const int64_t scaleAlg = hif4 ? 1 : 0;
            const int64_t hidden = hif4 ? 16384 : 128;
            const std::vector<int64_t> xShape{64, 2 * hidden};
            const std::vector<int64_t> yShape{64, hidden};
            const std::vector<int64_t> scaleShape = hif4 ? std::vector<int64_t>{64, hidden / 64, 1} :
                                                           std::vector<int64_t>{64, 1};
            std::vector<uint16_t> xHost(Numel(xShape), 0x3C00); // FP16 1.0
            if (hif4) {
                // Gate = 32. Set the first group to [7, 3.75, 1.875, 4, 2] at stride 8 after SwiGLU.
                std::fill_n(xHost.begin(), 64, 0x5000);
                std::fill_n(xHost.begin() + hidden, 64, 0);
                const std::vector<uint16_t> values{0x3300, 0x2F80, 0x2B80, 0x3000, 0x2C00};
                for (size_t i = 0; i < values.size(); ++i) {
                    xHost[hidden + 8 * i] = values[i];
                }
            }
            std::vector<uint8_t> yHost(Numel(yShape) / (hif4 ? 2 : 1), 0);
            std::vector<uint32_t> scaleHost(Numel(scaleShape), 0);
            const std::vector<int64_t> groupHost{7, 20, 1, 12};
            std::vector<uint16_t> originHost(Numel(yShape), 0);

            aclTensor* x = session.CreateTensor(xHost, xShape, ACL_FLOAT16);
            aclTensor* y = session.CreateTensor(yHost, yShape, hif4 ? SwigluExample::HIF4 : ACL_FLOAT8_E4M3FN);
            void* scaleStorage = nullptr;
            aclTensor* scale = session.CreateTensor(scaleHost, scaleShape, hif4 ? SwigluExample::HIF4_SCALE : ACL_FLOAT,
                                                    &scaleStorage);
            aclTensor* origin = session.CreateTensor(originHost, yShape, ACL_FLOAT16);

            aclTensor* group = session.CreateTensor(groupHost, {2, 2}, ACL_INT64);

            uint64_t workspaceSize = 0;
            auto ret = aclnnSwigluGroupQuantV4GetWorkspaceSize(
                x, nullptr, group, nullptr, ACL_FLOAT8_E4M3FN, quantMode, 0, false, -1.0, 15.0, true, 1.0, 0.0, 2,
                scaleAlg, y, scale, origin, &workspaceSize, session.ExecutorAddress());
            session.Check(ret, "aclnnSwigluGroupQuantV4");
            aclOpExecutor* executor = session.PrepareExecutor();
            void* workspace = session.AllocateWorkspace(workspaceSize);
            ret = aclnnSwigluGroupQuantV4(workspace, workspaceSize, executor, session.StreamForLaunch());
            session.Check(ret, "aclnnSwigluGroupQuantV4");
            session.Synchronize();
            if (hif4) {
                uint8_t firstScale[4] = {};
                session.Check(aclrtMemcpy(firstScale, sizeof(firstScale), scaleStorage, sizeof(firstScale),
                                          ACL_MEMCPY_DEVICE_TO_HOST),
                              "copy first scale");
                const uint8_t expected[4] = {0xC0, 0x0B, 0x55, 0x01};
                if (std::memcmp(firstScale, expected, sizeof(expected)) != 0) {
                    throw std::runtime_error("Unexpected HiFloat4 unbiased scale");
                }
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            if (status == ACL_SUCCESS) {
                status = ACL_ERROR_INVALID_PARAM;
            }
        }
    }
    if (status != ACL_SUCCESS) {
        return 1;
    }
    std::cout << "aclnnSwigluGroupQuantV4 example succeeded" << std::endl;
    return 0;
}
