/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ascend 950: g++ -std=c++17 test_index_strided.cpp -I$ASCEND_HOME_PATH/include -L$ASCEND_HOME_PATH/lib64
// Link with -lopapi -lascendcl -lnnopbase and run with the device ID as the sole argument.
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>
#include <stdexcept>
#include "acl/acl.h"
#include "aclnnop/aclnn_index.h"
#include "aclnnop/aclnn_index_put_impl.h"

namespace {
using Shape = std::vector<int64_t>;

void Check(int rc)
{
    if (rc != 0) {
        throw std::runtime_error("ACL error " + std::to_string(rc));
    }
}

struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(size_t bytes)
    {
        if (bytes != 0) {
            Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer()
    {
        if (ptr) {
            aclrtFree(ptr);
        }
    }
};

template <typename T>
struct Tensor {
    Buffer storage;
    aclTensor* desc;
    Tensor(const std::vector<T>& data, aclDataType type, Shape shape, Shape strides, int64_t offset = 0)
        : storage(data.size() * sizeof(T))
    {
        int64_t size = data.size();
        Check(aclrtMemcpy(storage.ptr, size * sizeof(T), data.data(), size * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
        desc = aclCreateTensor(shape.data(), shape.size(), type, strides.data(), offset, ACL_FORMAT_ND, &size, 1,
                               storage.ptr);
        if (!desc) {
            throw std::runtime_error("aclCreateTensor failed");
        }
    }
    ~Tensor()
    {
        if (desc) {
            aclDestroyTensor(desc);
        }
    }
};

enum class Mode { READ, BROADCAST, ASSIGN, ADD };

void Run(aclrtStream stream, Mode mode, int64_t width, int64_t step)
{
    const bool broadcast = mode == Mode::BROADCAST;
    const bool put = mode == Mode::ASSIGN || mode == Mode::ADD;
    const int64_t pitch = 2 * width + 3;
    const int64_t start = step < 0 ? width - 1 : 0;
    std::vector<float> x(6 * pitch);
    std::iota(x.begin(), x.end(), 1.0F);
    std::vector<float> values(4 * width);
    std::iota(values.begin(), values.end(), -50000.0F);
    // Select (0,2), (0,0), (1,2), (1,0). Odd slots are padding in the index views.
    const Shape rows = broadcast ? Shape{0, 0, -1, 0} : Shape{0, 0, 0, 0, -1, 0, -1, 0};
    const Shape cols = broadcast ? Shape{-1, 0, 0, 0} : Shape{-1, 0, 0, 0, -1, 0, 0, 0};
    Tensor<int64_t> a(rows, ACL_INT64, {2, broadcast ? 1 : 2}, {broadcast ? 2 : 4, 2});
    Tensor<int64_t> b(cols, ACL_INT64, {broadcast ? 1 : 2, 2}, {4, 2});
    Tensor<float> self(x, ACL_FLOAT, {2, 3, width}, {3 * pitch, pitch, step}, start);
    Tensor<float> out(values, ACL_FLOAT, {2, 2, width}, {2 * width, width, 1});
    aclTensor* indices[] = {a.desc, b.desc};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> list(aclCreateTensorList(indices, 2),
                                                                         aclDestroyTensorList);
    if (!list) {
        throw std::runtime_error("aclCreateTensorList failed");
    }
    // The list owns both descriptors, but their device buffers still belong to a and b.
    a.desc = nullptr;
    b.desc = nullptr;
    uint64_t bytes = 0;
    aclOpExecutor* exec = nullptr;
    if (put) {
        Check(aclnnIndexPutImplGetWorkspaceSize(self.desc, list.get(), out.desc, mode == Mode::ADD, false, &bytes,
                                                &exec));
    } else {
        Check(aclnnIndexGetWorkspaceSize(self.desc, list.get(), out.desc, &bytes, &exec));
    }
    Buffer work(bytes);
    Check(put ? aclnnIndexPutImpl(work.ptr, bytes, exec, stream) : aclnnIndex(work.ptr, bytes, exec, stream));
    Check(aclrtSynchronizeStream(stream));
    // Compare the entire backing storage for writes, including untouched rows and padding.
    auto expected = put ? x : values;
    for (int64_t i = 0; i < 4 * width; ++i) {
        const int64_t row = (i / (2 * width)) * 3 + (i / width % 2 == 0 ? 2 : 0);
        const int64_t pos = row * pitch + start + i % width * step;
        if (put) {
            expected[pos] = values[i] + (mode == Mode::ADD ? x[pos] : 0.0F);
        } else {
            expected[i] = x[pos];
        }
    }
    std::vector<float> actual(expected.size());
    const size_t size = actual.size() * sizeof(float);
    Check(aclrtMemcpy(actual.data(), size, put ? self.storage.ptr : out.storage.ptr, size, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            throw std::runtime_error("Mismatch at " + std::to_string(i) + ": expected " + std::to_string(expected[i]) +
                                     ", got " + std::to_string(actual[i]));
        }
    }
}
} // namespace

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    Check(aclInit(nullptr));
    Check(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream));
    int result = 0;
    try {
        for (auto mode : {Mode::READ, Mode::BROADCAST, Mode::ASSIGN, Mode::ADD}) {
            const char* names[] = {"Index", "Index broadcast", "IndexPutV2 assign", "IndexPutV2 add"};
            // Four rows: exactly 8192 elements, a partial last chunk, then full strided chunks.
            for (int width : {2048, 2049, 2056}) {
                std::cout << names[static_cast<int>(mode)] << " width=" << width << std::endl;
                Run(stream, mode, width, width == 2056 ? 2 : 1);
            }
            if (mode == Mode::READ || mode == Mode::BROADCAST) {
                std::cout << names[static_cast<int>(mode)] << " negative stride" << std::endl;
                Run(stream, mode, 2049, -1);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        result = 1;
    }
    Check(aclrtDestroyStream(stream));
    Check(aclrtResetDevice(device));
    Check(aclFinalize());
    std::cout << (result == 0 ? "PASS" : "FAIL") << std::endl;
    return result;
}
