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

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "base/err_mgr.h"
#include "tiling_case_executor.h"

#include "../../../op_kernel/relu_grad_v3_tiling_data.h"

using namespace std;
using namespace ge;

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(error.values.size(), 4U);
}
} // namespace

class ReluGradV3Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReluGradV3Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReluGradV3Tiling TearDown" << std::endl; }
};

static gert::TilingContextPara MakeTilingParaWithPlatform(ge::DataType dtype, const gert::StorageShape& xShape,
                                                          const gert::StorageShape& yShape,
                                                          const gert::StorageShape& zShape, uint64_t ubSize,
                                                          uint32_t coreNum = 40U)
{
    static struct ReluGradV3CompileInfo {
    } compileInfo;
    return gert::TilingContextPara("ReluGradV3",
                                   {
                                       {xShape, dtype, ge::FORMAT_ND},
                                       {yShape, dtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {zShape, dtype, ge::FORMAT_ND},
                                   },
                                   {}, &compileInfo, coreNum, ubSize, 4096);
}

static gert::TilingContextPara MakeTilingPara(ge::DataType dtype, const gert::StorageShape& xShape,
                                              const gert::StorageShape& yShape, const gert::StorageShape& zShape)
{
    return MakeTilingParaWithPlatform(dtype, xShape, yShape, zShape, 262144U, 64U);
}

static const ReluGradV3TilingData* GetTilingData(const TilingInfo& tilingInfo)
{
    EXPECT_EQ(tilingInfo.tilingDataSize, sizeof(ReluGradV3TilingData));
    return reinterpret_cast<const ReluGradV3TilingData*>(tilingInfo.tilingData.get());
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_float32_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_FLOAT, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
    EXPECT_EQ(tiling->dimNum, 2);
    EXPECT_EQ(tiling->xElementNum, 8192);
    EXPECT_EQ(tiling->yElementNum, 8192);
    EXPECT_EQ(tiling->outShape[0], 256);
    EXPECT_EQ(tiling->outShape[1], 32);
    EXPECT_EQ(tiling->xStrides[0], 32);
    EXPECT_EQ(tiling->xStrides[1], 1);
    EXPECT_EQ(tiling->yStrides[0], 32);
    EXPECT_EQ(tiling->yStrides[1], 1);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_float16_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_FLOAT16, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
    EXPECT_EQ(tiling->dimNum, 2);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_bfloat16_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_BF16, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
    EXPECT_EQ(tiling->dimNum, 2);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_int32_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_INT32, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_uint8_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_UINT8, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_int8_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_INT8, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 0);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_float32_y_scalar_broadcast_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_FLOAT, {{256, 32}, {256, 32}}, {{1}, {1}}, {{256, 32}, {256, 32}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 8192);
    EXPECT_EQ(tiling->broadcastMode, 1);
    EXPECT_EQ(tiling->dimNum, 2);
    EXPECT_EQ(tiling->xElementNum, 8192);
    EXPECT_EQ(tiling->yElementNum, 1);
    EXPECT_EQ(tiling->outShape[0], 256);
    EXPECT_EQ(tiling->outShape[1], 32);
    EXPECT_EQ(tiling->xStrides[0], 32);
    EXPECT_EQ(tiling->xStrides[1], 1);
    EXPECT_EQ(tiling->yStrides[0], 0);
    EXPECT_EQ(tiling->yStrides[1], 0);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_float32_4d_broadcast_success)
{
    TilingInfo tilingInfo;
    auto para = MakeTilingPara(ge::DT_FLOAT, {{8, 32, 1, 64}, {8, 32, 1, 64}}, {{1, 32, 128, 64}, {1, 32, 128, 64}},
                               {{8, 32, 128, 64}, {8, 32, 128, 64}});
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    auto tiling = GetTilingData(tilingInfo);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->totalLength, 2097152);
    EXPECT_EQ(tiling->broadcastMode, 1);
    EXPECT_EQ(tiling->dimNum, 4);
    EXPECT_EQ(tiling->xElementNum, 16384);
    EXPECT_EQ(tiling->yElementNum, 262144);
    EXPECT_EQ(tiling->outShape[0], 8);
    EXPECT_EQ(tiling->outShape[1], 32);
    EXPECT_EQ(tiling->outShape[2], 128);
    EXPECT_EQ(tiling->outShape[3], 64);
    EXPECT_EQ(tiling->xStrides[0], 2048);
    EXPECT_EQ(tiling->xStrides[1], 64);
    EXPECT_EQ(tiling->xStrides[2], 0);
    EXPECT_EQ(tiling->xStrides[3], 1);
    EXPECT_EQ(tiling->yStrides[0], 0);
    EXPECT_EQ(tiling->yStrides[1], 8192);
    EXPECT_EQ(tiling->yStrides[2], 64);
    EXPECT_EQ(tiling->yStrides[3], 1);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_broadcast_192k_ub_budget_all_dtypes)
{
    constexpr uint64_t ARCH22_UB_BYTES = 196608U;
    constexpr uint64_t RESERVED_UB_BYTES = 8192U;
    constexpr uint64_t AVAILABLE_UB_BYTES = ARCH22_UB_BYTES - RESERVED_UB_BYTES;

    struct DtypeCase {
        ge::DataType dtype;
        uint64_t bytesPerElem;
        uint64_t expectedUbPart;
    };
    const DtypeCase cases[] = {
        {ge::DT_FLOAT, 25U, 7488U}, {ge::DT_FLOAT16, 13U, 14464U}, {ge::DT_BF16, 17U, 11008U},
        {ge::DT_INT32, 24U, 7808U}, {ge::DT_INT8, 9U, 20736U},     {ge::DT_UINT8, 9U, 20736U},
    };

    for (const auto& tc : cases) {
        TilingInfo tilingInfo;
        auto para = MakeTilingParaWithPlatform(tc.dtype, {{1, 4096}, {1, 4096}}, {{32768, 4096}, {32768, 4096}},
                                               {{32768, 4096}, {32768, 4096}}, ARCH22_UB_BYTES, 40U);
        ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tilingInfo.tilingKey, 1U);
        EXPECT_EQ(tiling->broadcastMode, 1U);
        EXPECT_EQ(tiling->ubPartDataNum, tc.expectedUbPart);
        EXPECT_LE(tiling->ubPartDataNum * tc.bytesPerElem, AVAILABLE_UB_BYTES);
        EXPECT_LE(tiling->ubPartDataNum * tc.bytesPerElem + RESERVED_UB_BYTES, ARCH22_UB_BYTES);
    }
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_normal_192k_ub_budget_preserved)
{
    constexpr uint64_t ARCH22_UB_BYTES = 196608U;
    // PlatformAscendC::GetCoreMemSize(CoreMemType::UB, ...) returns 256 B less than the configured UB_SIZE.
    constexpr uint64_t PLATFORM_UB_RESERVE_BYTES = 256U;
    constexpr uint64_t AVAILABLE_UB_BYTES = ARCH22_UB_BYTES - PLATFORM_UB_RESERVE_BYTES - 8192U;

    struct DtypeCase {
        ge::DataType dtype;
        uint64_t bytesPerElem;
        uint64_t expectedUbPart;
    };
    const DtypeCase cases[] = {
        {ge::DT_FLOAT, 17U, 11008U}, {ge::DT_FLOAT16, 13U, 14464U}, {ge::DT_BF16, 21U, 8960U},
        {ge::DT_INT32, 24U, 7808U},  {ge::DT_INT8, 8U, 23296U},     {ge::DT_UINT8, 8U, 23296U},
    };

    for (const auto& tc : cases) {
        TilingInfo tilingInfo;
        auto para = MakeTilingParaWithPlatform(tc.dtype, {{256, 4096}, {256, 4096}}, {{256, 4096}, {256, 4096}},
                                               {{256, 4096}, {256, 4096}}, ARCH22_UB_BYTES, 40U);
        ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tilingInfo.tilingKey, 0U);
        EXPECT_EQ(tiling->broadcastMode, 0U);
        EXPECT_EQ(tiling->ubPartDataNum, tc.expectedUbPart);
        EXPECT_LE(tiling->ubPartDataNum * tc.bytesPerElem, AVAILABLE_UB_BYTES);
    }
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_broadcast_inner_dim_and_tiny_ub_guards)
{
    // PlatformAscendC::GetCoreMemSize(CoreMemType::UB, ...) subtracts a 256 B platform reserve.
    constexpr uint64_t PLATFORM_UB_RESERVE_BYTES = 256U;

    // Inner-dim broadcast [32768, 1] x [32768, 4096] at 192 KiB UB.
    {
        TilingInfo tilingInfo;
        auto para = MakeTilingParaWithPlatform(ge::DT_FLOAT16, {{32768, 1}, {32768, 1}}, {{32768, 4096}, {32768, 4096}},
                                               {{32768, 4096}, {32768, 4096}}, 196608U, 40U);
        ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tilingInfo.tilingKey, 1U);
        EXPECT_EQ(tiling->broadcastMode, 1U);
        EXPECT_EQ(tiling->ubPartDataNum, 14464U);
        EXPECT_EQ(tiling->xStrides[0], 1U);
        EXPECT_EQ(tiling->xStrides[1], 0U);
        EXPECT_EQ(tiling->yStrides[0], 4096U);
        EXPECT_EQ(tiling->yStrides[1], 1U);
    }

    // UB <= 8 KiB reserved space must fail cleanly for paths using Select.
    const ge::DataType selectGuardDtypes[] = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8};
    for (ge::DataType dtype : selectGuardDtypes) {
        TilingInfo tilingInfo;
        auto paraEqual = MakeTilingParaWithPlatform(dtype, {{1, 64}, {1, 64}}, {{16, 64}, {16, 64}},
                                                    {{16, 64}, {16, 64}}, 8192U + PLATFORM_UB_RESERVE_BYTES, 1U);
        EXPECT_FALSE(ExecuteTiling(paraEqual, tilingInfo));

        auto paraTooSmall = MakeTilingParaWithPlatform(dtype, {{1, 64}, {1, 64}}, {{16, 64}, {16, 64}},
                                                       {{16, 64}, {16, 64}}, 9000U, 1U);
        EXPECT_FALSE(ExecuteTiling(paraTooSmall, tilingInfo));
    }

    // Non-Select integer paths fit cleanly in tiny UB (<= 8 KiB; 4096 B raw -> 3840 B effective UB).
    {
        TilingInfo tilingInfo;
        auto normalInt32 = MakeTilingParaWithPlatform(ge::DT_INT32, {{16, 64}, {16, 64}}, {{16, 64}, {16, 64}},
                                                      {{16, 64}, {16, 64}}, 4096U, 1U);
        ASSERT_TRUE(ExecuteTiling(normalInt32, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->broadcastMode, 0U);
        EXPECT_EQ(tiling->ubPartDataNum, 128U);
    }
    {
        TilingInfo tilingInfo;
        auto normalInt8 = MakeTilingParaWithPlatform(ge::DT_INT8, {{16, 64}, {16, 64}}, {{16, 64}, {16, 64}},
                                                     {{16, 64}, {16, 64}}, 4096U, 1U);
        ASSERT_TRUE(ExecuteTiling(normalInt8, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->broadcastMode, 0U);
        EXPECT_EQ(tiling->ubPartDataNum, 256U);
    }
    {
        TilingInfo tilingInfo;
        auto bcastInt32 = MakeTilingParaWithPlatform(ge::DT_INT32, {{1, 64}, {1, 64}}, {{16, 64}, {16, 64}},
                                                     {{16, 64}, {16, 64}}, 4096U, 1U);
        ASSERT_TRUE(ExecuteTiling(bcastInt32, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->broadcastMode, 1U);
        EXPECT_EQ(tiling->ubPartDataNum, 128U);
    }

    // Non-Select integer paths must remain monotonic for ubSize just above 8 KiB (e.g. 9000 B effective).
    const gert::StorageShape int32MidXShapes[] = {{{16, 64}, {16, 64}}, {{1, 64}, {1, 64}}};
    for (uint32_t bcast = 0U; bcast <= 1U; ++bcast) {
        TilingInfo tilingInfo;
        auto paraInt32 = MakeTilingParaWithPlatform(ge::DT_INT32, int32MidXShapes[bcast], {{16, 64}, {16, 64}},
                                                    {{16, 64}, {16, 64}}, 9000U + PLATFORM_UB_RESERVE_BYTES, 1U);
        ASSERT_TRUE(ExecuteTiling(paraInt32, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->broadcastMode, bcast);
        EXPECT_EQ(tiling->ubPartDataNum, 320U);
    }
    {
        TilingInfo tilingInfo;
        auto normalInt8Mid = MakeTilingParaWithPlatform(ge::DT_INT8, {{16, 64}, {16, 64}}, {{16, 64}, {16, 64}},
                                                        {{16, 64}, {16, 64}}, 9000U + PLATFORM_UB_RESERVE_BYTES, 1U);
        ASSERT_TRUE(ExecuteTiling(normalInt8Mid, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->broadcastMode, 0U);
        EXPECT_EQ(tiling->ubPartDataNum, 1024U);
    }

    // Minimal valid BF16 broadcast effective UB: 8192 reserve + 128 * 17 = 10368 B (+ 256 B platform reserve).
    {
        TilingInfo tilingInfo;
        auto paraBelow = MakeTilingParaWithPlatform(ge::DT_BF16, {{1, 128}, {1, 128}}, {{8, 128}, {8, 128}},
                                                    {{8, 128}, {8, 128}}, 10367U + PLATFORM_UB_RESERVE_BYTES, 1U);
        EXPECT_FALSE(ExecuteTiling(paraBelow, tilingInfo));

        auto paraExact = MakeTilingParaWithPlatform(ge::DT_BF16, {{1, 128}, {1, 128}}, {{8, 128}, {8, 128}},
                                                    {{8, 128}, {8, 128}}, 10368U + PLATFORM_UB_RESERVE_BYTES, 1U);
        ASSERT_TRUE(ExecuteTiling(paraExact, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->ubPartDataNum, 128U);
    }
}

static gert::TilingContextPara MakeTilingParaWithDtypes(ge::DataType xDtype, ge::DataType yDtype, ge::DataType zDtype,
                                                        const gert::StorageShape& xShape,
                                                        const gert::StorageShape& yShape,
                                                        const gert::StorageShape& zShape, uint64_t ubSize = 196608U,
                                                        uint32_t coreNum = 40U)
{
    static struct ReluGradV3CompileInfo {
    } compileInfo;
    return gert::TilingContextPara("ReluGradV3",
                                   {
                                       {xShape, xDtype, ge::FORMAT_ND},
                                       {yShape, yDtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {zShape, zDtype, ge::FORMAT_ND},
                                   },
                                   {}, &compileInfo, coreNum, ubSize, 4096);
}

TEST_F(ReluGradV3Tiling, relu_grad_v3_adversarial_shapes_and_output_validation)
{
    // Zero dimensions must be rejected cleanly with formal code EZ0009 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto zeroDim = MakeTilingParaWithPlatform(ge::DT_FLOAT, {{0, 64}, {0, 64}}, {{1, 64}, {1, 64}},
                                                  {{0, 64}, {0, 64}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(zeroDim, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0009");
        EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    }

    // Negative dimensions must be rejected cleanly with formal code EZ0009 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto negDim = MakeTilingParaWithPlatform(ge::DT_FLOAT, {{-2, 64}, {-2, 64}}, {{1, 64}, {1, 64}},
                                                 {{-2, 64}, {-2, 64}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(negDim, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0009");
        EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    }

    // Non-broadcastable input shapes must be rejected with formal code EZ0010 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto nonBroadcastable = MakeTilingParaWithPlatform(ge::DT_FLOAT, {{2, 64}, {2, 64}}, {{3, 64}, {3, 64}},
                                                           {{3, 64}, {3, 64}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(nonBroadcastable, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0010");
        EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    }

    // Rank > 8 must be rejected cleanly with formal code EZ0012 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto rank9 = MakeTilingParaWithPlatform(
            ge::DT_FLOAT, {{1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}}, {{1}, {1}},
            {{1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(rank9, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0012");
        EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    }

    // Input shape product overflow must be rejected cleanly with formal code EZ0015 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto overflowShape = MakeTilingParaWithPlatform(
            ge::DT_FLOAT, {{10000000000LL, 10000000000LL}, {10000000000LL, 10000000000LL}}, {{1}, {1}},
            {{10000000000LL, 10000000000LL}, {10000000000LL, 10000000000LL}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(overflowShape, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0015");
        EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    }

    // Broadcast output element count overflow must be rejected with formal code EZ0016 and single first-report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto overflowOut = MakeTilingParaWithPlatform(
            ge::DT_FLOAT, {{1, 10000000000LL}, {1, 10000000000LL}}, {{10000000000LL, 1}, {10000000000LL, 1}},
            {{10000000000LL, 10000000000LL}, {10000000000LL, 10000000000LL}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(overflowOut, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0016");
        EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    }

    // Mismatched or truncated output descriptor shape must be rejected cleanly with formal codes and single report.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto wrongOutDim = MakeTilingParaWithPlatform(ge::DT_FLOAT, {{1, 64}, {1, 64}}, {{16, 64}, {16, 64}},
                                                      {{8, 64}, {8, 64}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(wrongOutDim, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0009");
        EXPECT_EQ(ErrorValue(error, "param_name"), "z");
    }
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto wrongOutRank = MakeTilingParaWithPlatform(ge::DT_FLOAT, {{1, 64}, {1, 64}}, {{16, 64}, {16, 64}},
                                                       {{1, 16, 64}, {1, 16, 64}}, 196608U, 40U);
        EXPECT_FALSE(ExecuteTiling(wrongOutRank, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0012");
        EXPECT_EQ(ErrorValue(error, "param_name"), "z");
    }

    // Unsupported and mismatched dtypes must report EZ0020 / EZ0021 once without wrapper duplication.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto badDtype = MakeTilingParaWithDtypes(ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, {{16, 64}, {16, 64}},
                                                 {{16, 64}, {16, 64}}, {{16, 64}, {16, 64}});
        EXPECT_FALSE(ExecuteTiling(badDtype, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0020");
        EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    }
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto mismatchDtype = MakeTilingParaWithDtypes(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, {{16, 64}, {16, 64}},
                                                      {{16, 64}, {16, 64}}, {{16, 64}, {16, 64}});
        EXPECT_FALSE(ExecuteTiling(mismatchDtype, tilingInfo));
        const auto error = CaptureError();
        ExpectSingleFormalError(error, "EZ0021");
        EXPECT_EQ(ErrorValue(error, "param_names"), "x, y, z");
    }

    // Valid 8D broadcast succeeds with exact rank, element counts, and zero error records.
    {
        ScopedErrorContext errorContext;
        TilingInfo tilingInfo;
        auto rank8 = MakeTilingParaWithPlatform(ge::DT_FLOAT16, {{2, 1, 2, 1, 2, 1, 2, 64}, {2, 1, 2, 1, 2, 1, 2, 64}},
                                                {{1, 2, 1, 2, 1, 2, 1, 64}, {1, 2, 1, 2, 1, 2, 1, 64}},
                                                {{2, 2, 2, 2, 2, 2, 2, 64}, {2, 2, 2, 2, 2, 2, 2, 64}}, 196608U, 40U);
        ASSERT_TRUE(ExecuteTiling(rank8, tilingInfo));
        auto tiling = GetTilingData(tilingInfo);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->dimNum, 8U);
        EXPECT_EQ(tiling->broadcastMode, 1U);
        EXPECT_EQ(tiling->totalLength, 8192U);
        EXPECT_EQ(CaptureError().count, 0U);
    }
}
