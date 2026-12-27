/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "trans_quant_param_v2_tiling_def.h"

using namespace std;
// using namespace AscendC;

extern "C" __global__ __aicore__ void trans_quant_param_v2(GM_ADDR scale, GM_ADDR offset, GM_ADDR y, GM_ADDR workspace,
                                                           GM_ADDR tiling);

class trans_quant_param_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "trans_quant_param_v2_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "trans_quant_param_v2_test TearDown\n" << endl; }
};

TEST_F(trans_quant_param_v2_test, test_case_2_1)
{
    size_t shape_scale = 2 * sizeof(float);
    size_t shape_offset = 2 * sizeof(float);
    size_t shape_y = 2 * sizeof(uint64_t);
    size_t tiling_data_size = 3 * sizeof(uint32_t);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(shape_scale);
    uint8_t* offset = (uint8_t*)AscendC::GmAlloc(shape_offset);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(shape_y);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    system("cp -r ../../../../quant/trans_quant_param_v2/tests/ut/op_kernel/trans_quant_param_data "
           "./");
    system("chmod -R 755 ./trans_quant_param_data/");
    system("cd ./trans_quant_param_data/ && rm -rf ./*bin");
    system("cd ./trans_quant_param_data/ && python3 gen_data.py 2 1");

    char* path_ = get_current_dir_name();
    string path(path_);
    TransQuantParamV2TilingData* tilingDatafromBin = reinterpret_cast<TransQuantParamV2TilingData*>(tiling);
    tilingDatafromBin->scaleLength = 2;
    tilingDatafromBin->offsetLength = 2;
    tilingDatafromBin->roundMode = 0;
    ReadFile(path + "/trans_quant_param_data/scale.bin", shape_scale, scale, shape_scale);
    ReadFile(path + "/trans_quant_param_data/offset.bin", shape_offset, offset, shape_offset);

    ICPU_RUN_KF(trans_quant_param_v2, 1, scale, offset, y, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

static uint64_t RefTransQuantParamV2(float scaleVal, bool hasOffset, float offsetVal, uint32_t roundMode)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &scaleVal, sizeof(uint32_t));
    uint32_t roundedBits = 0;
    if (roundMode == 0U) {
        roundedBits = bits & 0xFFFFE000U;
    } else {
        const uint32_t signBit = bits & 0x80000000U;
        const uint32_t mag = bits & 0x7FFFFFFFU;
        const uint32_t expField = mag >> 23;
        if (expField == 0U) {
            roundedBits = signBit;
        } else if (expField == 0xFFU) {
            roundedBits = bits & 0xFFFFE000U;
        } else {
            const uint32_t roundedMag = (mag + 0xFFFU + ((mag >> 13) & 1U)) & 0x7FFFE000U;
            roundedBits = signBit | roundedMag;
        }
    }
    const uint64_t quantPre = static_cast<uint64_t>(roundedBits) | (0x1ULL << 46);
    if (!hasOffset) {
        return quantPre;
    }
    const int prevRound = std::fegetround();
    std::fesetround(FE_TONEAREST);
    const double roundedOff = std::nearbyint(static_cast<double>(offsetVal));
    std::fesetround(prevRound);
    const double clampedDouble = std::clamp(roundedOff, -256.0, 255.0);
    const int32_t clamped = static_cast<int32_t>(clampedDouble);
    return quantPre | ((static_cast<uint64_t>(clamped) & 0x1FFULL) << 37);
}

TEST_F(trans_quant_param_v2_test, test_multicore_and_broadcast_accuracy)
{
    constexpr uint32_t kLen = 1031;
    constexpr uint32_t kCanaryElems = 16U;
    constexpr uint64_t kCanaryVal = 0xDEADBEEFCAFEBABEULL;
    struct CaseCfg {
        uint32_t scaleLen;
        uint32_t offsetLen;
        uint32_t roundMode;
        uint32_t blockDim;
    };
    const CaseCfg cases[] = {
        // Sub-block, block-aligned, and short unaligned lengths (310P scalar/rollback & guard coverage).
        {1U, 1U, 0U, 1U},
        {1U, 1U, 1U, 1U},
        {1U, 0U, 0U, 1U},
        {1U, 0U, 1U, 1U},
        {2U, 2U, 0U, 1U},
        {3U, 3U, 1U, 1U},
        {4U, 4U, 0U, 1U},
        {5U, 5U, 1U, 1U},
        {7U, 7U, 0U, 4U},
        {8U, 8U, 1U, 1U},
        // All remaining broadcast x roundMode combinations on multicore.
        {kLen, kLen, 0U, 4U},
        {kLen, kLen, 1U, 4U},
        {kLen, 1U, 0U, 4U},
        {kLen, 1U, 1U, 4U},
        {1U, kLen, 0U, 4U},
        {1U, kLen, 1U, 4U},
        {kLen, 0U, 0U, 4U},
        {kLen, 0U, 1U, 4U},
        // Penultimate chunk shrink & rollback on both ping-pong slot parities (odd/even chunk counts).
        {4097U, 4097U, 0U, 1U},
        {4098U, 4098U, 1U, 1U},
        {4099U, 4099U, 0U, 1U},
        {8193U, 8193U, 1U, 1U},
        {8194U, 8194U, 0U, 1U},
        {8195U, 8195U, 1U, 1U},
        {10001U, 10001U, 0U, 1U},
        {10003U, 10003U, 1U, 2U},
        // Multicore with >=3 chunks per core.
        {25003U, 25003U, 1U, 2U},
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TransQuantParamV2TilingData));
    for (const auto& c : cases) {
        uint32_t outLen = std::max(c.scaleLen, c.offsetLen);
        uint8_t* scale = (uint8_t*)AscendC::GmAlloc(std::max(1U, c.scaleLen) * sizeof(float));
        uint8_t* offset = (c.offsetLen > 0U) ? (uint8_t*)AscendC::GmAlloc(c.offsetLen * sizeof(float)) : nullptr;
        uint8_t* y = (uint8_t*)AscendC::GmAlloc((outLen + kCanaryElems) * sizeof(uint64_t));
        float* sPtr = reinterpret_cast<float*>(scale);
        float* oPtr = reinterpret_cast<float*>(offset);
        uint64_t* yInit = reinterpret_cast<uint64_t*>(y);
        for (uint32_t i = 0; i < outLen + kCanaryElems; ++i) {
            yInit[i] = kCanaryVal;
        }
        for (uint32_t i = 0; i < c.scaleLen; ++i) {
            float sign = ((i & 1U) != 0U) ? -1.0f : 1.0f;
            sPtr[i] = sign * 0.001234567f * static_cast<float>(i + 1U);
        }
        for (uint32_t i = 0; i < c.offsetLen; ++i) {
            oPtr[i] = static_cast<float>(static_cast<int32_t>(i % 600U) - 300) + 0.5f;
        }
        auto* td = reinterpret_cast<TransQuantParamV2TilingData*>(tiling);
        td->scaleLength = c.scaleLen;
        td->offsetLength = c.offsetLen;
        td->roundMode = c.roundMode;

        ICPU_RUN_KF(trans_quant_param_v2, c.blockDim, scale, offset, y, workspace, tiling);

        const uint64_t* yPtr = reinterpret_cast<const uint64_t*>(y);
        for (uint32_t i = 0; i < outLen; ++i) {
            float sv = sPtr[c.scaleLen == 1U ? 0U : i];
            float ov = (c.offsetLen > 0U) ? oPtr[c.offsetLen == 1U ? 0U : i] : 0.0f;
            EXPECT_EQ(yPtr[i], RefTransQuantParamV2(sv, c.offsetLen > 0U, ov, c.roundMode))
                << "sLen=" << c.scaleLen << " oLen=" << c.offsetLen << " mode=" << c.roundMode << " idx=" << i;
        }
        for (uint32_t i = 0; i < kCanaryElems; ++i) {
            EXPECT_EQ(yPtr[outLen + i], kCanaryVal)
                << "canary overwrite sLen=" << c.scaleLen << " oLen=" << c.offsetLen << " guard=" << i;
        }
        AscendC::GmFree(scale);
        if (offset != nullptr) {
            AscendC::GmFree(offset);
        }
        AscendC::GmFree(y);
    }

    // Raw-bit FP19 edge fixtures (signed zero, subnormals, ties-to-even, mantissa carry, exp overflow, Inf/NaN)
    // verified on both vector-scale and scalar-scale paths.
    const uint32_t rawScaleBits[] = {
        0x00000000U, 0x80000000U, 0x00000001U, 0x807FFFFFU, // +0, -0, +subnormal, -subnormal
        0x3F801000U, 0x3F803000U, 0x3F801001U, 0xBF803000U, // exact tie-even, tie-odd, >tie, neg tie-odd
        0x3FFFF000U, 0x7F7FF000U, 0xFF7FF000U,              // mantissa carry, +exp overflow->Inf, -exp overflow->-Inf
        0x7F800000U, 0xFF800000U, 0x7FC01234U,              // +Inf, -Inf, qNaN
    };
    constexpr uint32_t kRawCount = static_cast<uint32_t>(sizeof(rawScaleBits) / sizeof(rawScaleBits[0]));
    uint8_t* rawScale = (uint8_t*)AscendC::GmAlloc(kRawCount * sizeof(float));
    uint8_t* rawY = (uint8_t*)AscendC::GmAlloc((kRawCount + kCanaryElems) * sizeof(uint64_t));
    std::memcpy(rawScale, rawScaleBits, sizeof(rawScaleBits));
    for (uint32_t mode : {0U, 1U}) {
        uint64_t* yInit = reinterpret_cast<uint64_t*>(rawY);
        for (uint32_t i = 0; i < kRawCount + kCanaryElems; ++i) {
            yInit[i] = kCanaryVal;
        }
        auto* td = reinterpret_cast<TransQuantParamV2TilingData*>(tiling);
        td->scaleLength = kRawCount;
        td->offsetLength = 0U;
        td->roundMode = mode;
        ICPU_RUN_KF(trans_quant_param_v2, 1, rawScale, nullptr, rawY, workspace, tiling);
        const uint64_t* yPtr = reinterpret_cast<const uint64_t*>(rawY);
        for (uint32_t i = 0; i < kRawCount; ++i) {
            float sv = 0.0f;
            std::memcpy(&sv, &rawScaleBits[i], sizeof(float));
            EXPECT_EQ(yPtr[i], RefTransQuantParamV2(sv, false, 0.0f, mode)) << "vec raw idx=" << i << " mode=" << mode;
        }
        for (uint32_t i = 0; i < kCanaryElems; ++i) {
            EXPECT_EQ(yPtr[kRawCount + i], kCanaryVal);
        }
        // Scalar-scale equivalence for every raw bit pattern.
        for (uint32_t i = 0; i < kRawCount; ++i) {
            uint8_t* s1 = (uint8_t*)AscendC::GmAlloc(sizeof(float));
            std::memcpy(s1, &rawScaleBits[i], sizeof(uint32_t));
            yInit[0] = kCanaryVal;
            yInit[1] = kCanaryVal;
            td->scaleLength = 1U;
            td->offsetLength = 0U;
            td->roundMode = mode;
            ICPU_RUN_KF(trans_quant_param_v2, 1, s1, nullptr, rawY, workspace, tiling);
            float sv = 0.0f;
            std::memcpy(&sv, &rawScaleBits[i], sizeof(float));
            EXPECT_EQ(yPtr[0], RefTransQuantParamV2(sv, false, 0.0f, mode)) << "scalar raw idx=" << i;
            EXPECT_EQ(yPtr[1], kCanaryVal);
            AscendC::GmFree(s1);
        }
    }

    // Scalar-offset rounding and clamping fixtures (non-saturated ties-to-even + clamp bounds) on
    // both scalar-scale and multicore vector-scale paths.
    const float scalarOffsets[] = {
        -300.0f, -255.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 2.75f, 254.5f, 255.5f, 300.0f,
    };
    const uint32_t scalarOffLens[] = {1U, kLen};
    uint8_t* offOne = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    uint8_t* sVec = (uint8_t*)AscendC::GmAlloc(kLen * sizeof(float));
    uint8_t* yOff = (uint8_t*)AscendC::GmAlloc((kLen + kCanaryElems) * sizeof(uint64_t));
    float* sVecPtr = reinterpret_cast<float*>(sVec);
    for (uint32_t i = 0; i < kLen; ++i) {
        sVecPtr[i] = (((i & 1U) != 0U) ? -1.0f : 1.0f) * 0.0023456f * static_cast<float>(i + 1U);
    }
    for (uint32_t sLen : scalarOffLens) {
        uint32_t blk = (sLen == 1U) ? 1U : 4U;
        for (float ov : scalarOffsets) {
            *reinterpret_cast<float*>(offOne) = ov;
            uint64_t* yInit = reinterpret_cast<uint64_t*>(yOff);
            for (uint32_t i = 0; i < sLen + kCanaryElems; ++i) {
                yInit[i] = kCanaryVal;
            }
            auto* td = reinterpret_cast<TransQuantParamV2TilingData*>(tiling);
            td->scaleLength = sLen;
            td->offsetLength = 1U;
            td->roundMode = 0U;
            ICPU_RUN_KF(trans_quant_param_v2, blk, sVec, offOne, yOff, workspace, tiling);
            const uint64_t* yPtr = reinterpret_cast<const uint64_t*>(yOff);
            for (uint32_t i = 0; i < sLen; ++i) {
                EXPECT_EQ(yPtr[i], RefTransQuantParamV2(sVecPtr[i], true, ov, 0U))
                    << "scalarOff sLen=" << sLen << " ov=" << ov << " idx=" << i;
            }
            for (uint32_t i = 0; i < kCanaryElems; ++i) {
                EXPECT_EQ(yPtr[sLen + i], kCanaryVal);
            }
        }
    }
    AscendC::GmFree(offOne);
    AscendC::GmFree(sVec);
    AscendC::GmFree(yOff);
    AscendC::GmFree(rawScale);
    AscendC::GmFree(rawY);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
