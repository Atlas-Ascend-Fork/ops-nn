/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Copyright (c) 2026 dhltat.
 */

#ifndef EXPERIMENTAL_COMMON_EXAMPLE_ACL_OP_RUNNER_H
#define EXPERIMENTAL_COMMON_EXAMPLE_ACL_OP_RUNNER_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "acl/acl_op_compiler.h"

// Install/source this contribution's custom OPP package before running the example.
namespace example {
inline void Check(aclError status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

class Runtime {
public:
    void Init(int32_t device)
    {
        Check(aclInit(nullptr), "aclInit");
        initialized_ = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        device_ = device;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
    }

    ~Runtime()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
            aclrtDestroyStream(stream);
        }
        if (device_ >= 0) {
            aclrtResetDevice(device_);
        }
        if (initialized_) {
            aclFinalize();
        }
    }

    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    aclrtStream stream = nullptr;

private:
    bool initialized_ = false;
    int32_t device_ = -1;
};

class Tensor {
public:
    void Init(aclDataType type, const std::vector<int64_t>& shape, size_t bytes, const void* input = nullptr)
    {
        desc = aclCreateTensorDesc(type, static_cast<int>(shape.size()), shape.data(), ACL_FORMAT_ND);
        if (desc == nullptr) {
            throw std::runtime_error("aclCreateTensorDesc failed");
        }
        bytes_ = bytes;
        Check(aclrtMalloc(&memory_, bytes_, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        buffer = aclCreateDataBuffer(memory_, bytes_);
        if (buffer == nullptr) {
            throw std::runtime_error("aclCreateDataBuffer failed");
        }
        if (input != nullptr) {
            Check(aclrtMemcpy(memory_, bytes_, input, bytes_, ACL_MEMCPY_HOST_TO_DEVICE), "copy input");
        }
    }

    void Read(void* output, size_t bytes) const
    {
        if (bytes != bytes_) {
            throw std::runtime_error("Output buffer size mismatch");
        }
        Check(aclrtMemcpy(output, bytes, memory_, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy output");
    }

    ~Tensor()
    {
        if (buffer != nullptr) {
            aclDestroyDataBuffer(buffer);
        }
        if (memory_ != nullptr) {
            aclrtFree(memory_);
        }
        if (desc != nullptr) {
            aclDestroyTensorDesc(desc);
        }
    }

    Tensor() = default;
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    aclTensorDesc* desc = nullptr;
    aclDataBuffer* buffer = nullptr;

private:
    void* memory_ = nullptr;
    size_t bytes_ = 0;
};

class Attributes {
public:
    Attributes() : value(aclopCreateAttr())
    {
        if (value == nullptr) {
            throw std::runtime_error("aclopCreateAttr failed");
        }
    }
    ~Attributes() { aclopDestroyAttr(value); }
    Attributes(const Attributes&) = delete;
    Attributes& operator=(const Attributes&) = delete;
    aclopAttr* value;
};
} // namespace example
#endif
