/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <string>
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#endif
#include "../../../op_kernel/relu_grad_v3.cpp"
#include "../../../op_kernel/relu_grad_v3_tiling_data.h"

using namespace std;

class ReluGradV3Test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        kernel_ut::SetupTestEnvironment("experimental/activation/relu_grad_v3/tests/ut/op_kernel/relu_grad_v3_data",
                                        "relu_grad_v3_data");
    }
    static void TearDownTestCase() {}
};

static void FillSameShapeTiling(ReluGradV3TilingData* tilingData, uint64_t totalNum)
{
    tilingData->totalLength = totalNum;
    tilingData->smallCoreDataNum = totalNum;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 2048;
    tilingData->smallCoreTailDataNum = 2048;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = totalNum / 2048;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;
    tilingData->broadcastMode = 0;
    tilingData->dimNum = 2;
    tilingData->xElementNum = totalNum;
    tilingData->yElementNum = totalNum;
    tilingData->outShape[0] = 256;
    tilingData->outShape[1] = 32;
    tilingData->xStrides[0] = 32;
    tilingData->xStrides[1] = 1;
    tilingData->yStrides[0] = 32;
    tilingData->yStrides[1] = 1;
}

static void FillScalarBroadcastTiling(ReluGradV3TilingData* tilingData)
{
    FillSameShapeTiling(tilingData, 8192);
    tilingData->broadcastMode = 1;
    tilingData->yElementNum = 1;
    tilingData->yStrides[0] = 0;
    tilingData->yStrides[1] = 0;
}

static void Fill4DBroadcastTiling(ReluGradV3TilingData* tilingData)
{
    tilingData->totalLength = 120;
    tilingData->smallCoreDataNum = 120;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 128;
    tilingData->smallCoreTailDataNum = 120;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = 1;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;
    tilingData->broadcastMode = 1;
    tilingData->dimNum = 4;
    tilingData->xElementNum = 24;
    tilingData->yElementNum = 60;
    tilingData->outShape[0] = 2;
    tilingData->outShape[1] = 3;
    tilingData->outShape[2] = 5;
    tilingData->outShape[3] = 4;
    tilingData->xStrides[0] = 12;
    tilingData->xStrides[1] = 4;
    tilingData->xStrides[2] = 0;
    tilingData->xStrides[3] = 1;
    tilingData->yStrides[0] = 0;
    tilingData->yStrides[1] = 20;
    tilingData->yStrides[2] = 4;
    tilingData->yStrides[3] = 1;
}

// ============================================================================
// float32 test cases
// ============================================================================

TEST_F(ReluGradV3Test, test_case_float32_1)
{
    // 1. Generate test data
    kernel_ut::RunGenData("./relu_grad_v3_data", {"'(256, 32)'", "float32"});

    // 2. Allocate GM buffers and load inputs
    uint32_t totalNum = 256 * 32; // 8192
    size_t inputByteSize = totalNum * sizeof(float);

    std::string xFile = "./relu_grad_v3_data/float32_x_t_relu_grad_v3.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(xFile, inputByteSize, x, inputByteSize);

    std::string yFile = "./relu_grad_v3_data/float32_y_t_relu_grad_v3.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    ReadFile(yFile, inputByteSize, y, inputByteSize);

    size_t outputByteSize = totalNum * sizeof(float);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReluGradV3TilingData));

    // 3. Construct TilingData manually (blockDim=1, single core processes all elements)
    ReluGradV3TilingData* tilingData = reinterpret_cast<ReluGradV3TilingData*>(tl);
    tilingData->totalLength = 8192;
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 0;
    tilingData->ubPartDataNum = 2048;
    tilingData->smallCoreTailDataNum = 2048;
    tilingData->bigCoreTailDataNum = 0;
    tilingData->smallCoreLoopNum = 4;
    tilingData->bigCoreLoopNum = 0;
    tilingData->tailBlockNum = 0;

    // 4. Execute kernel
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) { ::relu_grad_v3<0>(x, y, z, w, tl); };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    // 5. Write output and compare against reference
    std::string outFile = "./relu_grad_v3_data/float32_output_z_t_relu_grad_v3.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    ASSERT_TRUE(kernel_ut::RunCompareData("./relu_grad_v3_data", {"float32"}));
}

TEST_F(ReluGradV3Test, test_case_float32_y_scalar_broadcast)
{
    kernel_ut::RunGenData("./relu_grad_v3_data", {"'(256, 32)'", "float32", "'(1)'"});

    uint32_t totalNum = 256 * 32;
    size_t xByteSize = totalNum * sizeof(float);
    size_t yByteSize = sizeof(float);

    std::string xFile = "./relu_grad_v3_data/float32_x_t_relu_grad_v3.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(xFile, xByteSize, x, xByteSize);

    std::string yFile = "./relu_grad_v3_data/float32_y_t_relu_grad_v3.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    ReadFile(yFile, yByteSize, y, yByteSize);

    size_t outputByteSize = totalNum * sizeof(float);
    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReluGradV3TilingData));

    ReluGradV3TilingData* tilingData = reinterpret_cast<ReluGradV3TilingData*>(tl);
    FillScalarBroadcastTiling(tilingData);

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) { ::relu_grad_v3<1>(x, y, z, w, tl); };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    std::string outFile = "./relu_grad_v3_data/float32_output_z_t_relu_grad_v3.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    ASSERT_TRUE(kernel_ut::RunCompareData("./relu_grad_v3_data", {"float32"}));
}

TEST_F(ReluGradV3Test, test_case_float32_4d_broadcast)
{
    kernel_ut::RunGenData("./relu_grad_v3_data", {"'(2, 3, 1, 4)'", "float32", "'(1, 3, 5, 4)'"});

    size_t xByteSize = 24 * sizeof(float);
    size_t yByteSize = 60 * sizeof(float);
    size_t outputByteSize = 120 * sizeof(float);

    std::string xFile = "./relu_grad_v3_data/float32_x_t_relu_grad_v3.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(xFile, xByteSize, x, xByteSize);

    std::string yFile = "./relu_grad_v3_data/float32_y_t_relu_grad_v3.bin";
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    ReadFile(yFile, yByteSize, y, yByteSize);

    uint8_t* z = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tl = (uint8_t*)AscendC::GmAlloc(sizeof(ReluGradV3TilingData));

    ReluGradV3TilingData* tilingData = reinterpret_cast<ReluGradV3TilingData*>(tl);
    Fill4DBroadcastTiling(tilingData);

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) { ::relu_grad_v3<1>(x, y, z, w, tl); };
    ICPU_RUN_KF(kf, 1, x, y, z, ws, tl);

    std::string outFile = "./relu_grad_v3_data/float32_output_z_t_relu_grad_v3.bin";
    WriteFile(outFile, z, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)z);
    AscendC::GmFree((void*)ws);
    AscendC::GmFree((void*)tl);

    ASSERT_TRUE(kernel_ut::RunCompareData("./relu_grad_v3_data", {"float32"}));
}

namespace {

constexpr size_t TEST_GUARD_ELEMS = 32U;
constexpr size_t TEST_WS_BYTES = 32U;
constexpr uint32_t TEST_FP32_SIGN_SHIFT = 16U;
constexpr uint32_t TEST_FP32_EXP_SHIFT = 23U;
constexpr uint32_t TEST_FP32_EXP_MASK = 0xFFU;
constexpr uint32_t TEST_FP32_MANT_MASK = 0x7FFFFFU;
constexpr uint32_t TEST_FP32_IMPLICIT_BIT = 1U << TEST_FP32_EXP_SHIFT;
constexpr int32_t TEST_FP32_EXP_BIAS = 127;
constexpr int32_t TEST_FP16_EXP_BIAS = 15;
constexpr int32_t TEST_FP16_MIN_SUBNORMAL_EXP = -10;
constexpr int32_t TEST_FP16_SUBNORMAL_BASE_SHIFT = 14;
constexpr uint32_t TEST_FP16_SIGN_MASK = 0x8000U;
constexpr uint32_t TEST_FP16_EXP_MASK = 0x1FU;
constexpr uint32_t TEST_FP16_EXP_SHIFT = 10U;
constexpr uint32_t TEST_FP16_MANT_MASK = 0x3FFU;
constexpr uint32_t TEST_FP16_MANT_DIFF_SHIFT = 13U;
constexpr uint32_t TEST_FP16_INF_BITS = 0x7C00U;
constexpr uint32_t TEST_FP16_QNAN_BITS = 0x7E00U;
constexpr uint32_t TEST_FP16_ROUND_BIAS = 0x0FFFU;
constexpr uint32_t TEST_BF16_ROUND_BIAS = 0x7FFFU;
constexpr uint32_t TEST_BF16_QNAN_MANT_BIT = 0x0040U;
constexpr uint32_t TEST_BF16_SHIFT = 16U;
constexpr uint16_t TEST_FP16_POS_INF_U16 = 0x7C00U;
constexpr uint16_t TEST_BF16_POS_INF_U16 = 0x7F80U;
constexpr uint16_t TEST_SENTINEL_U16 = 0x5A5AU;
constexpr uint32_t TEST_SENTINEL_U32 = 0x5A5A5A5AU;
constexpr uint8_t TEST_SENTINEL_U8 = 0x5AU;

class ScopedGmBuffer {
public:
    explicit ScopedGmBuffer(size_t bytes) : ptr_(static_cast<uint8_t*>(AscendC::GmAlloc(bytes))) {}
    ~ScopedGmBuffer()
    {
        if (ptr_ != nullptr) {
            AscendC::GmFree(ptr_);
        }
    }
    ScopedGmBuffer(const ScopedGmBuffer&) = delete;
    ScopedGmBuffer& operator=(const ScopedGmBuffer&) = delete;
    uint8_t* Data() const { return ptr_; }

private:
    uint8_t* ptr_ = nullptr;
};

uint16_t FloatToHalfBits(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> TEST_FP32_SIGN_SHIFT) & TEST_FP16_SIGN_MASK;
    const uint32_t rawExp = (bits >> TEST_FP32_EXP_SHIFT) & TEST_FP32_EXP_MASK;
    const uint32_t mant = bits & TEST_FP32_MANT_MASK;
    if (rawExp == TEST_FP32_EXP_MASK) {
        if (mant != 0U) {
            return static_cast<uint16_t>(sign | TEST_FP16_QNAN_BITS |
                                         ((mant >> TEST_FP16_MANT_DIFF_SHIFT) & TEST_FP16_MANT_MASK));
        }
        return static_cast<uint16_t>(sign | TEST_FP16_INF_BITS);
    }

    const int32_t exp = static_cast<int32_t>(rawExp) - TEST_FP32_EXP_BIAS + TEST_FP16_EXP_BIAS;
    if (exp <= 0) {
        if (exp < TEST_FP16_MIN_SUBNORMAL_EXP) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t fullMant = TEST_FP32_IMPLICIT_BIT | mant;
        const uint32_t shift = static_cast<uint32_t>(TEST_FP16_SUBNORMAL_BASE_SHIFT - exp);
        uint32_t halfMant = fullMant >> shift;
        const uint32_t rem = fullMant & ((1U << shift) - 1U);
        const uint32_t halfBit = 1U << (shift - 1U);
        if (rem > halfBit || (rem == halfBit && ((halfMant & 1U) != 0U))) {
            halfMant++;
        }
        return static_cast<uint16_t>(sign | halfMant);
    }
    if (exp >= static_cast<int32_t>(TEST_FP16_EXP_MASK)) {
        return static_cast<uint16_t>(sign | TEST_FP16_INF_BITS);
    }
    const uint32_t lsb = (mant >> TEST_FP16_MANT_DIFF_SHIFT) & 1U;
    const uint32_t roundedMant = mant + TEST_FP16_ROUND_BIAS + lsb;
    if (roundedMant > TEST_FP32_MANT_MASK) {
        const int32_t nextExp = exp + 1;
        if (nextExp >= static_cast<int32_t>(TEST_FP16_EXP_MASK)) {
            return static_cast<uint16_t>(sign | TEST_FP16_INF_BITS);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(nextExp) << TEST_FP16_EXP_SHIFT));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << TEST_FP16_EXP_SHIFT) |
                                 (roundedMant >> TEST_FP16_MANT_DIFF_SHIFT));
}

uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rawExp = (bits >> TEST_FP32_EXP_SHIFT) & TEST_FP32_EXP_MASK;
    const uint32_t mant = bits & TEST_FP32_MANT_MASK;
    if (rawExp == TEST_FP32_EXP_MASK && mant != 0U) {
        return static_cast<uint16_t>((bits >> TEST_BF16_SHIFT) | TEST_BF16_QNAN_MANT_BIT);
    }
    const uint32_t lsb = (bits >> TEST_BF16_SHIFT) & 1U;
    bits += TEST_BF16_ROUND_BIAS + lsb;
    return static_cast<uint16_t>(bits >> TEST_BF16_SHIFT);
}

template <typename T>
T MakeFromBits(uint32_t rawBits)
{
    T out{};
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        uint8_t v = static_cast<uint8_t>(rawBits);
        std::memcpy(static_cast<void*>(&out), &v, sizeof(v));
    } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
        uint16_t v = static_cast<uint16_t>(rawBits);
        std::memcpy(static_cast<void*>(&out), &v, sizeof(v));
    } else {
        std::memcpy(static_cast<void*>(&out), &rawBits, sizeof(rawBits));
    }
    return out;
}

template <typename T>
uint32_t ToRawBits(T val)
{
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        uint8_t v = 0U;
        std::memcpy(&v, static_cast<const void*>(&val), sizeof(v));
        return static_cast<uint32_t>(v);
    } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
        uint16_t v = 0U;
        std::memcpy(&v, static_cast<const void*>(&val), sizeof(v));
        return static_cast<uint32_t>(v);
    } else {
        uint32_t v = 0U;
        std::memcpy(&v, static_cast<const void*>(&val), sizeof(v));
        return v;
    }
}

template <typename T>
T EncodeFromFloat(float value)
{
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, half>) {
        return MakeFromBits<T>(FloatToHalfBits(value));
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return MakeFromBits<T>(FloatToBf16Bits(value));
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
T GetSentinel()
{
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        return MakeFromBits<T>(TEST_SENTINEL_U8);
    } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
        return MakeFromBits<T>(TEST_SENTINEL_U16);
    } else {
        return MakeFromBits<T>(TEST_SENTINEL_U32);
    }
}

template <typename T>
bool IsPositiveRef(T val)
{
    if constexpr (std::is_same_v<T, float>) {
        return val > 0.0f;
    } else if constexpr (std::is_same_v<T, half>) {
        const uint16_t bits = static_cast<uint16_t>(ToRawBits(val));
        return (bits > 0U) && (bits <= TEST_FP16_POS_INF_U16);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        const uint16_t bits = static_cast<uint16_t>(ToRawBits(val));
        return (bits > 0U) && (bits <= TEST_BF16_POS_INF_U16);
    } else {
        return val > static_cast<T>(0);
    }
}

template <typename T>
bool IsNanValue(T val)
{
    if constexpr (std::is_same_v<T, float>) {
        return std::isnan(val);
    } else if constexpr (std::is_same_v<T, half>) {
        const uint16_t bits = static_cast<uint16_t>(ToRawBits(val));
        return ((bits & 0x7C00U) == 0x7C00U) && ((bits & 0x03FFU) != 0U);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        const uint16_t bits = static_cast<uint16_t>(ToRawBits(val));
        return ((bits & 0x7F80U) == 0x7F80U) && ((bits & 0x007FU) != 0U);
    } else {
        return false;
    }
}

bool SafeMulU64Test(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0U && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

bool SafeAddU64Test(uint64_t a, uint64_t b, uint64_t& out)
{
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

bool ProdShapeChecked(const std::vector<uint64_t>& shape, uint64_t& totalOut)
{
    uint64_t total = 1U;
    for (uint64_t dim : shape) {
        if (dim == 0U || !SafeMulU64Test(total, dim, total)) {
            return false;
        }
    }
    totalOut = total;
    return true;
}

bool ComputeBroadcastIdxChecked(uint64_t outIdx, const ReluGradV3TilingData& tl, const uint64_t* strides,
                                uint64_t& inIdxOut)
{
    if (tl.dimNum == 0U || tl.dimNum > 8U) {
        return false;
    }
    uint64_t inIdx = 0U;
    for (int32_t d = static_cast<int32_t>(tl.dimNum) - 1; d >= 0; --d) {
        if (tl.outShape[d] == 0U) {
            return false;
        }
        uint64_t coord = outIdx % tl.outShape[d];
        outIdx /= tl.outShape[d];
        uint64_t term = 0U;
        if (!SafeMulU64Test(coord, strides[d], term) || !SafeAddU64Test(inIdx, term, inIdx)) {
            return false;
        }
    }
    inIdxOut = inIdx;
    return true;
}

template <typename T>
bool BuildBroadcastTiling(const std::vector<uint64_t>& xShape, const std::vector<uint64_t>& yShape,
                          uint64_t ubPartDataNum, uint32_t requestedCores, ReluGradV3TilingData& tl,
                          uint32_t& usedCoresOut)
{
    tl = ReluGradV3TilingData{};
    const size_t xDim = xShape.size();
    const size_t yDim = yShape.size();
    const size_t outDim = std::max(xDim, yDim);
    if (xDim == 0U || yDim == 0U || outDim == 0U || outDim > 8U) {
        return false;
    }

    std::array<uint64_t, 8> xAligned = {1, 1, 1, 1, 1, 1, 1, 1};
    std::array<uint64_t, 8> yAligned = {1, 1, 1, 1, 1, 1, 1, 1};
    for (size_t i = 0U; i < outDim; ++i) {
        const uint64_t xd = (i >= outDim - xDim) ? xShape[i - (outDim - xDim)] : 1U;
        const uint64_t yd = (i >= outDim - yDim) ? yShape[i - (outDim - yDim)] : 1U;
        if (xd == 0U || yd == 0U || (xd != yd && xd != 1U && yd != 1U)) {
            return false;
        }
        xAligned[i] = xd;
        yAligned[i] = yd;
        tl.outShape[i] = std::max(xd, yd);
    }

    uint64_t xStride = 1U;
    uint64_t yStride = 1U;
    for (int64_t i = static_cast<int64_t>(outDim) - 1; i >= 0; --i) {
        tl.xStrides[i] = (xAligned[i] == 1U && tl.outShape[i] != 1U) ? 0U : xStride;
        tl.yStrides[i] = (yAligned[i] == 1U && tl.outShape[i] != 1U) ? 0U : yStride;
        if (!SafeMulU64Test(xStride, xAligned[i], xStride) || !SafeMulU64Test(yStride, yAligned[i], yStride)) {
            return false;
        }
    }

    uint64_t totalLength = 1U;
    for (size_t i = 0U; i < outDim; ++i) {
        if (!SafeMulU64Test(totalLength, tl.outShape[i], totalLength)) {
            return false;
        }
    }
    uint64_t xElemNum = 0U;
    uint64_t yElemNum = 0U;
    if (!ProdShapeChecked(xShape, xElemNum) || !ProdShapeChecked(yShape, yElemNum)) {
        return false;
    }
    tl.totalLength = totalLength;
    tl.ubPartDataNum = ubPartDataNum;
    tl.broadcastMode = 1U;
    tl.dimNum = outDim;
    tl.xElementNum = xElemNum;
    tl.yElementNum = yElemNum;

    const uint64_t coreAlignElems = 256U / sizeof(T);
    uint64_t usedCores = std::max<uint64_t>(1U, requestedCores);
    uint64_t avgCore = ((totalLength - 1U) / usedCores) + 1U;
    uint64_t alignedCoreBlocks = ((avgCore - 1U) / coreAlignElems) + 1U;
    uint64_t alignedCore = 0U;
    if (!SafeMulU64Test(alignedCoreBlocks, coreAlignElems, alignedCore)) {
        return false;
    }
    usedCores = ((totalLength - 1U) / alignedCore) + 1U;
    uint64_t bigCore = alignedCore;
    uint64_t smallCore = totalLength - (usedCores - 1U) * alignedCore;
    uint64_t tailBlock = usedCores - 1U;
    if (smallCore == bigCore) {
        tailBlock = 0U;
    }
    if (usedCores == 1U) {
        bigCore = 0U;
        tailBlock = 0U;
    }

    tl.bigCoreDataNum = bigCore;
    tl.smallCoreDataNum = smallCore;
    tl.tailBlockNum = tailBlock;
    if (ubPartDataNum > 0U) {
        tl.bigCoreLoopNum = (bigCore > 0U) ? (((bigCore - 1U) / ubPartDataNum) + 1U) : 0U;
        tl.bigCoreTailDataNum = (bigCore > 0U) ? (bigCore - (tl.bigCoreLoopNum - 1U) * ubPartDataNum) : 0U;
        tl.smallCoreLoopNum = ((smallCore - 1U) / ubPartDataNum) + 1U;
        tl.smallCoreTailDataNum = smallCore - (tl.smallCoreLoopNum - 1U) * ubPartDataNum;
    }
    usedCoresOut = static_cast<uint32_t>(usedCores);
    return true;
}

template <typename T>
__global__ __aicore__ void LaunchBroadcastTyped(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    ReluGradV3TilingData tilingData{};
    std::memcpy(&tilingData, tiling, sizeof(ReluGradV3TilingData));
    (void)workspace;
    AscendC::TPipe pipe;
    NsReluGradV3::ReluGradV3Broadcast<T> op;
    op.Init(x, y, z, &tilingData, pipe);
    op.Process();
}

template <typename T>
void RunBroadcastAndVerify(const std::vector<uint64_t>& xShape, const std::vector<uint64_t>& yShape,
                           const std::vector<T>& xVals, const std::vector<T>& yVals, uint64_t ubPartDataNum,
                           uint32_t requestedCores = 1U, uint32_t launchBlockDimOverride = 0U)
{
    uint32_t usedCores = 1U;
    ReluGradV3TilingData tlData{};
    ASSERT_TRUE(BuildBroadcastTiling<T>(xShape, yShape, ubPartDataNum, requestedCores, tlData, usedCores));
    const uint32_t blockDim = (launchBlockDimOverride > 0U) ? launchBlockDimOverride : usedCores;
    ASSERT_EQ(xVals.size(), tlData.xElementNum);
    ASSERT_EQ(yVals.size(), tlData.yElementNum);

    const size_t xBytes = std::max<size_t>(1U, xVals.size()) * sizeof(T);
    const size_t yBytes = std::max<size_t>(1U, yVals.size()) * sizeof(T);
    const size_t zElems = static_cast<size_t>(tlData.totalLength) + TEST_GUARD_ELEMS;

    ScopedGmBuffer xBuf(xBytes);
    ScopedGmBuffer yBuf(yBytes);
    ScopedGmBuffer zBuf(zElems * sizeof(T));
    ScopedGmBuffer wsBuf(TEST_WS_BYTES);
    ScopedGmBuffer tlBuf(sizeof(ReluGradV3TilingData));

    std::memcpy(xBuf.Data(), xVals.data(), xVals.size() * sizeof(T));
    std::memcpy(yBuf.Data(), yVals.data(), yVals.size() * sizeof(T));
    const T sentinel = GetSentinel<T>();
    T* zPtr = reinterpret_cast<T*>(zBuf.Data());
    for (size_t i = 0U; i < zElems; ++i) {
        zPtr[i] = sentinel;
    }
    std::memcpy(tlBuf.Data(), &tlData, sizeof(ReluGradV3TilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) {
        if constexpr (std::is_same_v<T, float>) {
            ::relu_grad_v3<1>(x, y, z, w, tl);
        } else {
            LaunchBroadcastTyped<T>(x, y, z, w, tl);
        }
    };
    ICPU_RUN_KF(kf, blockDim, xBuf.Data(), yBuf.Data(), zBuf.Data(), wsBuf.Data(), tlBuf.Data());

    for (uint64_t i = 0U; i < tlData.totalLength; ++i) {
        uint64_t xIdx = 0U;
        uint64_t yIdx = 0U;
        ASSERT_TRUE(ComputeBroadcastIdxChecked(i, tlData, tlData.xStrides, xIdx));
        ASSERT_TRUE(ComputeBroadcastIdxChecked(i, tlData, tlData.yStrides, yIdx));
        ASSERT_LT(xIdx, xVals.size());
        ASSERT_LT(yIdx, yVals.size());
        const bool pos = IsPositiveRef(xVals[xIdx]);
        const T expected = pos ? yVals[yIdx] : MakeFromBits<T>(0U);
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            // BF16 bitwise And path preserves exact raw 16-bit payloads even for NaNs.
            ASSERT_EQ(ToRawBits(zPtr[i]), ToRawBits(expected))
                << "bf16 raw bit mismatch at idx=" << i << " xBits=0x" << std::hex << ToRawBits(xVals[xIdx])
                << " yBits=0x" << ToRawBits(yVals[yIdx]) << " actual=0x" << ToRawBits(zPtr[i]) << " expected=0x"
                << ToRawBits(expected) << std::dec;
        } else if (pos && IsNanValue(expected)) {
            ASSERT_TRUE(IsNanValue(zPtr[i])) << "expected NaN at idx=" << i;
        } else {
            ASSERT_EQ(ToRawBits(zPtr[i]), ToRawBits(expected))
                << "mismatch at idx=" << i << " xBits=0x" << std::hex << ToRawBits(xVals[xIdx]) << " yBits=0x"
                << ToRawBits(yVals[yIdx]) << " actual=0x" << ToRawBits(zPtr[i]) << " expected=0x" << ToRawBits(expected)
                << std::dec;
        }
    }
    for (size_t g = 0U; g < TEST_GUARD_ELEMS; ++g) {
        ASSERT_EQ(ToRawBits(zPtr[tlData.totalLength + g]), ToRawBits(sentinel))
            << "guard-band overwrite at offset=" << g;
    }
}

template <typename T>
std::vector<T> MakePatternVector(size_t count, int32_t seedOffset)
{
    std::vector<T> out(count);
    for (size_t i = 0U; i < count; ++i) {
        const int32_t v = static_cast<int32_t>((i * 7U + static_cast<size_t>(seedOffset)) % 17U) - 8;
        if constexpr (std::is_same_v<T, uint8_t>) {
            out[i] = static_cast<uint8_t>((i * 13U + static_cast<size_t>(seedOffset)) % 256U);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            const int32_t sv = static_cast<int32_t>((i * 19U + static_cast<size_t>(seedOffset)) % 256U) - 128;
            out[i] = static_cast<int8_t>(sv);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            if (i % 19U == 0U) {
                out[i] = std::numeric_limits<int32_t>::min();
            } else if (i % 19U == 1U) {
                out[i] = std::numeric_limits<int32_t>::max();
            } else {
                out[i] = v * 1024;
            }
        } else {
            out[i] = EncodeFromFloat<T>(static_cast<float>(v) * 0.5f);
        }
    }
    return out;
}

template <typename T>
void RunAllPatternSuiteForDtype(uint64_t ubPartDataNum)
{
    // 1. [1, D] -> [B, D] aligned outer broadcast (multi-tile + multi-core).
    RunBroadcastAndVerify<T>({1, 64}, {12, 64}, MakePatternVector<T>(64, 1), MakePatternVector<T>(12 * 64, 5),
                             ubPartDataNum, 2U);
    // 2. [B, D] x [1, D] outer broadcast on y.
    RunBroadcastAndVerify<T>({9, 64}, {1, 64}, MakePatternVector<T>(9 * 64, 2), MakePatternVector<T>(64, 7),
                             ubPartDataNum, 2U);
    // 3. [B, 1] -> [B, D] aligned inner-dim broadcast on x and on y.
    RunBroadcastAndVerify<T>({11, 1}, {11, 64}, MakePatternVector<T>(11, 3), MakePatternVector<T>(11 * 64, 9),
                             ubPartDataNum, 2U);
    RunBroadcastAndVerify<T>({11, 64}, {11, 1}, MakePatternVector<T>(11 * 64, 4), MakePatternVector<T>(11, 11),
                             ubPartDataNum, 2U);
    // 4. [1] / [1, 1] -> [B, D] scalar x (positive & non-positive) and scalar y.
    RunBroadcastAndVerify<T>({1}, {7, 37}, {EncodeFromFloat<T>(2.0f)}, MakePatternVector<T>(7 * 37, 13), ubPartDataNum,
                             1U);
    RunBroadcastAndVerify<T>({1, 1}, {7, 37}, {EncodeFromFloat<T>(0.0f)}, MakePatternVector<T>(7 * 37, 17),
                             ubPartDataNum, 1U);
    if constexpr (!std::is_same_v<T, uint8_t>) {
        RunBroadcastAndVerify<T>({1}, {7, 37}, {EncodeFromFloat<T>(-2.0f)}, MakePatternVector<T>(7 * 37, 18),
                                 ubPartDataNum, 1U);
    }
    RunBroadcastAndVerify<T>({7, 37}, {1}, MakePatternVector<T>(7 * 37, 19), {EncodeFromFloat<T>(3.0f)}, ubPartDataNum,
                             1U);
    // 5. Unaligned D = 37 with tail tile and guard-band check.
    RunBroadcastAndVerify<T>({1, 37}, {9, 37}, MakePatternVector<T>(37, 23), MakePatternVector<T>(9 * 37, 29),
                             ubPartDataNum, 1U);
    RunBroadcastAndVerify<T>({9, 1}, {9, 37}, MakePatternVector<T>(9, 31), MakePatternVector<T>(9 * 37, 37),
                             ubPartDataNum, 1U);
    // 6. Multi-dim 4D mixed broadcast (aligned & unaligned) and size-1 squeezed dim.
    RunBroadcastAndVerify<T>({2, 3, 1, 32}, {1, 3, 5, 32}, MakePatternVector<T>(2 * 3 * 32, 41),
                             MakePatternVector<T>(3 * 5 * 32, 43), ubPartDataNum, 2U);
    RunBroadcastAndVerify<T>({2, 3, 1, 19}, {1, 3, 4, 19}, MakePatternVector<T>(2 * 3 * 19, 45),
                             MakePatternVector<T>(3 * 4 * 19, 46), ubPartDataNum, 1U);
    RunBroadcastAndVerify<T>({4, 1, 32, 1}, {1, 3, 32, 1}, MakePatternVector<T>(4 * 32, 47),
                             MakePatternVector<T>(3 * 32, 53), ubPartDataNum, 1U);
    // 7. Arbitrary 3D tiny unaligned fallback (D = 3) and 4D D = 4 fallback.
    RunBroadcastAndVerify<T>({2, 1, 3}, {1, 4, 3}, MakePatternVector<T>(6, 59), MakePatternVector<T>(12, 61),
                             ubPartDataNum, 1U);
    RunBroadcastAndVerify<T>({2, 3, 1, 4}, {1, 3, 5, 4}, MakePatternVector<T>(24, 63), MakePatternVector<T>(60, 65),
                             ubPartDataNum, 1U);
    // 8. Additional unaligned D = 100 and large unaligned D = 4097 + 8D + extra blockDim.
    RunBroadcastAndVerify<T>({1, 100}, {7, 100}, MakePatternVector<T>(100, 67), MakePatternVector<T>(700, 71),
                             ubPartDataNum, 2U);
    RunBroadcastAndVerify<T>({1, 4097}, {2, 4097}, MakePatternVector<T>(4097, 73), MakePatternVector<T>(2 * 4097, 79),
                             ubPartDataNum, 2U);
    RunBroadcastAndVerify<T>({2, 1, 2, 1, 2, 1, 2, 32}, {1, 2, 1, 2, 1, 2, 1, 32}, MakePatternVector<T>(16 * 32, 83),
                             MakePatternVector<T>(8 * 32, 89), ubPartDataNum, 2U, 4U);
}

void RunCorruptTilingGuardCase(const ReluGradV3TilingData& corruptTl, uint32_t blockDim = 1U)
{
    ScopedGmBuffer xBuf(16U * sizeof(float));
    ScopedGmBuffer yBuf(16U * sizeof(float));
    ScopedGmBuffer zBuf(TEST_GUARD_ELEMS * sizeof(float));
    ScopedGmBuffer wsBuf(TEST_WS_BYTES);
    ScopedGmBuffer tlBuf(sizeof(ReluGradV3TilingData));

    const float sentinel = GetSentinel<float>();
    float* zPtr = reinterpret_cast<float*>(zBuf.Data());
    for (size_t i = 0U; i < TEST_GUARD_ELEMS; ++i) {
        zPtr[i] = sentinel;
    }
    std::memcpy(tlBuf.Data(), &corruptTl, sizeof(ReluGradV3TilingData));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR w, GM_ADDR tl) { ::relu_grad_v3<1>(x, y, z, w, tl); };
    ICPU_RUN_KF(kf, blockDim, xBuf.Data(), yBuf.Data(), zBuf.Data(), wsBuf.Data(), tlBuf.Data());

    for (size_t i = 0U; i < TEST_GUARD_ELEMS; ++i) {
        ASSERT_EQ(ToRawBits(zPtr[i]), ToRawBits(sentinel)) << "corrupt tiling wrote z[" << i << "]";
    }
}

} // namespace

TEST_F(ReluGradV3Test, test_broadcast_patterns_all_dtypes)
{
    RunAllPatternSuiteForDtype<float>(256U);
    RunAllPatternSuiteForDtype<half>(256U);
    RunAllPatternSuiteForDtype<bfloat16_t>(256U);
    RunAllPatternSuiteForDtype<int32_t>(256U);
    RunAllPatternSuiteForDtype<uint8_t>(256U);
    RunAllPatternSuiteForDtype<int8_t>(256U);
}

TEST_F(ReluGradV3Test, test_broadcast_special_float_semantics)
{
    // Float32 special values: NaN, -NaN, +0.0, -0.0, +Inf, -Inf, subnormals, normals.
    {
        const uint32_t specialXBits[] = {
            0x7FC00000U, // +qNaN -> 0
            0xFFC00000U, // -qNaN -> 0
            0x00000000U, // +0.0  -> 0
            0x80000000U, // -0.0  -> 0
            0x7F800000U, // +Inf  -> y
            0xFF800000U, // -Inf  -> 0
            0x00000001U, // min +subnormal -> y
            0x80000001U, // min -subnormal -> 0
            0x3F800000U, // +1.0  -> y
            0xBF800000U, // -1.0  -> 0
            0x00800000U, // min +normal -> y
            0x80800000U, // min -normal -> 0
            0x7F7FFFFFU, // max +normal -> y
            0xFF7FFFFFU, // max -normal -> 0
        };
        std::vector<float> xRow(32U);
        for (size_t i = 0U; i < xRow.size(); ++i) {
            xRow[i] = MakeFromBits<float>(specialXBits[i % (sizeof(specialXBits) / sizeof(specialXBits[0]))]);
        }
        std::vector<float> yMat(5U * 32U);
        for (size_t i = 0U; i < yMat.size(); ++i) {
            yMat[i] = (i % 7U == 0U) ? MakeFromBits<float>(0x80000000U) :
                                       ((i % 11U == 0U) ? MakeFromBits<float>(0x7FC00000U) :
                                                          static_cast<float>(static_cast<int32_t>(i % 13U) - 6));
        }
        RunBroadcastAndVerify<float>({1, 32}, {5, 32}, xRow, yMat, 128U, 1U);
        RunBroadcastAndVerify<float>({1}, {5, 32}, {MakeFromBits<float>(0x7FC00000U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<float>({1}, {5, 32}, {MakeFromBits<float>(0x80000000U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<float>({1}, {5, 32}, {MakeFromBits<float>(0x7F800000U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<float>({1}, {5, 32}, {MakeFromBits<float>(0x00000001U)}, yMat, 128U, 1U);
    }

    // Float16 special values: NaN, -NaN, +0.0, -0.0, +Inf, -Inf, +subnormal, -subnormal.
    {
        const uint16_t specialHalfBits[] = {
            0x7E00U, // +qNaN -> 0
            0xFE00U, // -qNaN -> 0
            0x0000U, // +0.0  -> 0
            0x8000U, // -0.0  -> 0
            0x7C00U, // +Inf  -> y
            0xFC00U, // -Inf  -> 0
            0x0001U, // min +subnormal -> y
            0x8001U, // min -subnormal -> 0
            0x3C00U, // +1.0  -> y
            0xBC00U, // -1.0  -> 0
            0x7BFFU, // max +normal -> y
            0xFBFFU, // max -normal -> 0
        };
        std::vector<half> xRow(32U);
        for (size_t i = 0U; i < xRow.size(); ++i) {
            xRow[i] = MakeFromBits<half>(specialHalfBits[i % (sizeof(specialHalfBits) / sizeof(specialHalfBits[0]))]);
        }
        std::vector<half> yMat(5U * 32U);
        for (size_t i = 0U; i < yMat.size(); ++i) {
            yMat[i] = EncodeFromFloat<half>(static_cast<float>(static_cast<int32_t>(i % 13U) - 6) * 0.5f);
        }
        RunBroadcastAndVerify<half>({1, 32}, {5, 32}, xRow, yMat, 128U, 1U);
        RunBroadcastAndVerify<half>({1}, {5, 32}, {MakeFromBits<half>(0x7E00U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<half>({1}, {5, 32}, {MakeFromBits<half>(0x8000U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<half>({1}, {5, 32}, {MakeFromBits<half>(0x0001U)}, yMat, 128U, 1U);
    }

    // BFloat16 special values: subnormals, NaNs, and raw 16-bit NaN payload preservation in y.
    {
        const uint16_t specialBf16XBits[] = {
            0x7FC0U, // +qNaN -> 0
            0xFFC0U, // -qNaN -> 0
            0x0000U, // +0.0  -> 0
            0x8000U, // -0.0  -> 0
            0x7F80U, // +Inf  -> y
            0xFF80U, // -Inf  -> 0
            0x0001U, // min +subnormal -> y
            0x8001U, // min -subnormal -> 0
            0x3F80U, // +1.0  -> y
            0xBF80U, // -1.0  -> 0
            0x0080U, // min +normal -> y
            0x8080U, // min -normal -> 0
            0x7F7FU, // max +normal -> y
            0xFF7FU, // max -normal -> 0
        };
        const uint16_t rawBf16YPayloads[] = {
            0x7F81U, // +sNaN payload 1
            0x7FC1U, // +qNaN payload 1
            0x7FFFU, // +qNaN max payload
            0xFF81U, // -sNaN payload 1
            0xFFC5U, // -qNaN payload 5
            0xFFFFU, // -qNaN max payload
            0x8000U, // -0.0
            0x0001U, // +subnormal
            0x3F80U, // +1.0
            0xBF80U, // -1.0
        };
        std::vector<bfloat16_t> xRow(32U);
        for (size_t i = 0U; i < xRow.size(); ++i) {
            xRow[i] = MakeFromBits<bfloat16_t>(
                specialBf16XBits[i % (sizeof(specialBf16XBits) / sizeof(specialBf16XBits[0]))]);
        }
        std::vector<bfloat16_t> yMat(5U * 32U);
        for (size_t i = 0U; i < yMat.size(); ++i) {
            yMat[i] = MakeFromBits<bfloat16_t>(
                rawBf16YPayloads[i % (sizeof(rawBf16YPayloads) / sizeof(rawBf16YPayloads[0]))]);
        }
        RunBroadcastAndVerify<bfloat16_t>({1, 32}, {5, 32}, xRow, yMat, 128U, 1U);
        RunBroadcastAndVerify<bfloat16_t>({1}, {5, 32}, {MakeFromBits<bfloat16_t>(0x7FC0U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<bfloat16_t>({1}, {5, 32}, {MakeFromBits<bfloat16_t>(0x8000U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<bfloat16_t>({1}, {5, 32}, {MakeFromBits<bfloat16_t>(0x7F80U)}, yMat, 128U, 1U);
        RunBroadcastAndVerify<bfloat16_t>({1}, {5, 32}, {MakeFromBits<bfloat16_t>(0x0001U)}, yMat, 128U, 1U);
        // Scalar fallback with raw BF16 NaN payloads (unaligned ubPartDataNum = 32).
        RunBroadcastAndVerify<bfloat16_t>({1, 32}, {5, 32}, xRow, yMat, 32U, 1U);
    }
}

TEST_F(ReluGradV3Test, test_broadcast_fallback_and_corrupt_tiling_guards)
{
    // Unaligned/zero ubPartDataNum forces exact scalar fallback cleanly.
    RunBroadcastAndVerify<float>({1, 32}, {4, 32}, MakePatternVector<float>(32, 3), MakePatternVector<float>(128, 7),
                                 0U, 1U);
    RunBroadcastAndVerify<bfloat16_t>({1, 32}, {4, 32}, MakePatternVector<bfloat16_t>(32, 5),
                                      MakePatternVector<bfloat16_t>(128, 11), 32U, 1U);

    // 1. Empty tiling.
    ReluGradV3TilingData emptyTl{};
    emptyTl.broadcastMode = 1U;
    RunCorruptTilingGuardCase(emptyTl, 1U);

    // 2. Shape mismatch with OOB stride (must be rejected before fallback!).
    ReluGradV3TilingData mismatchTl{};
    mismatchTl.broadcastMode = 1U;
    mismatchTl.totalLength = 2U;
    mismatchTl.smallCoreDataNum = 2U;
    mismatchTl.dimNum = 1U;
    mismatchTl.xElementNum = 1U;
    mismatchTl.yElementNum = 1U;
    mismatchTl.outShape[0] = 3U;
    mismatchTl.xStrides[0] = 1U;
    mismatchTl.yStrides[0] = 1U;
    RunCorruptTilingGuardCase(mismatchTl, 1U);

    // 3. Stride / maxIdx overflow (xStrides[0] = UINT64_MAX).
    ReluGradV3TilingData maxIdxOverflowTl{};
    maxIdxOverflowTl.broadcastMode = 1U;
    maxIdxOverflowTl.totalLength = 4U;
    maxIdxOverflowTl.smallCoreDataNum = 4U;
    maxIdxOverflowTl.dimNum = 1U;
    maxIdxOverflowTl.xElementNum = 4U;
    maxIdxOverflowTl.yElementNum = 4U;
    maxIdxOverflowTl.outShape[0] = 4U;
    maxIdxOverflowTl.xStrides[0] = std::numeric_limits<uint64_t>::max();
    maxIdxOverflowTl.yStrides[0] = 1U;
    RunCorruptTilingGuardCase(maxIdxOverflowTl, 1U);

    // 4. Malformed tailBlockNum > blockDim, zero bigCoreDataNum, and tailBase overflow.
    ReluGradV3TilingData badTail1{};
    badTail1.broadcastMode = 1U;
    badTail1.totalLength = 4U;
    badTail1.bigCoreDataNum = 2U;
    badTail1.smallCoreDataNum = 2U;
    badTail1.tailBlockNum = 5U;
    badTail1.dimNum = 1U;
    badTail1.xElementNum = 4U;
    badTail1.yElementNum = 4U;
    badTail1.outShape[0] = 4U;
    badTail1.xStrides[0] = 1U;
    badTail1.yStrides[0] = 1U;
    RunCorruptTilingGuardCase(badTail1, 2U);

    ReluGradV3TilingData badTail2 = badTail1;
    badTail2.tailBlockNum = 1U;
    badTail2.bigCoreDataNum = 0U;
    RunCorruptTilingGuardCase(badTail2, 2U);

    ReluGradV3TilingData badTailOverflow = badTail1;
    badTailOverflow.tailBlockNum = 2U;
    badTailOverflow.bigCoreDataNum = std::numeric_limits<uint64_t>::max();
    RunCorruptTilingGuardCase(badTailOverflow, 3U);

    // 5. Overshooting smallCoreDataNum > totalLength and invalid dimNum = 9 / outShape[0] = 0.
    ReluGradV3TilingData overshootTl = badTail1;
    overshootTl.tailBlockNum = 0U;
    overshootTl.bigCoreDataNum = 0U;
    overshootTl.smallCoreDataNum = 8U;
    RunCorruptTilingGuardCase(overshootTl, 1U);

    ReluGradV3TilingData badDimTl = badTail1;
    badDimTl.tailBlockNum = 0U;
    badDimTl.dimNum = 9U;
    RunCorruptTilingGuardCase(badDimTl, 1U);

    ReluGradV3TilingData zeroShapeTl = badTail1;
    zeroShapeTl.tailBlockNum = 0U;
    zeroShapeTl.outShape[0] = 0U;
    RunCorruptTilingGuardCase(zeroShapeTl, 1U);
}
