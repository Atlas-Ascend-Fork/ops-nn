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
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

// Parse the GE enums in the CSV helpers before AscendC defines the DT_* and FORMAT_* macros.
#if __has_include("graph/error_codes.h")
#include "graph/error_codes.h"
#endif
#include "../../../../../../tests/ut/common/ut_string_utils.h"

// Compile this source for each CSV dtype/layout group. The production entry uses DTYPE
// macros, so each specialization needs its own translation unit and entry name.
#if defined(QMMAQ_UT_FP4) || defined(QMMAQ_UT_FP4_WEIGHT_NZ)
#define DTYPE_X1 fp4x2_e2m1_t
#define DTYPE_X2 fp4x2_e2m1_t
#define DTYPE_Y fp4x2_e2m1_t
#define ORIG_DTYPE_X1 DT_FLOAT4_E2M1
#define ORIG_DTYPE_X2 DT_FLOAT4_E2M1
#define ORIG_DTYPE_Y DT_FLOAT4_E2M1
#if defined(QMMAQ_UT_FP4_WEIGHT_NZ)
#define quant_matmul_activation_quant quant_matmul_activation_quant_fp4_weight_nz_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantFp4WeightNzKernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantFp4WeightNzKernelCsv
#define QMMAQ_CSV_TARGET "QMMAQ_FP4_WEIGHT_NZ"
#else
#define quant_matmul_activation_quant quant_matmul_activation_quant_fp4_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantFp4Kernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantFp4KernelCsv
#define QMMAQ_CSV_TARGET "QMMAQ_FP4"
#endif
#elif defined(QMMAQ_UT_E4M3_WEIGHT_NZ)
#define DTYPE_X1 fp8_e4m3fn_t
#define DTYPE_X2 fp8_e4m3fn_t
#define DTYPE_Y fp8_e4m3fn_t
#define ORIG_DTYPE_X1 DT_FLOAT8_E4M3FN
#define ORIG_DTYPE_X2 DT_FLOAT8_E4M3FN
#define ORIG_DTYPE_Y DT_FLOAT8_E4M3FN
#define quant_matmul_activation_quant quant_matmul_activation_quant_e4m3_weight_nz_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantE4M3WeightNzKernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantE4M3WeightNzKernelCsv
#define QMMAQ_CSV_TARGET "QMMAQ_E4M3_WEIGHT_NZ"
#elif defined(QMMAQ_UT_E5M2_GELU)
#define DTYPE_X1 fp8_e5m2_t
#define DTYPE_X2 fp8_e5m2_t
#define DTYPE_Y fp8_e5m2_t
#define ORIG_DTYPE_X1 DT_FLOAT8_E5M2
#define ORIG_DTYPE_X2 DT_FLOAT8_E5M2
#define ORIG_DTYPE_Y DT_FLOAT8_E5M2
#define quant_matmul_activation_quant quant_matmul_activation_quant_e5m2_gelu_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantE5M2GeluKernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantE5M2GeluKernelCsv
#define QMMAQ_CSV_TARGET "QMMAQ_E5M2_GELU"
#elif defined(QMMAQ_UT_E5M2)
#define DTYPE_X1 fp8_e5m2_t
#define DTYPE_X2 fp8_e4m3fn_t
#define DTYPE_Y fp8_e5m2_t
#define ORIG_DTYPE_X1 DT_FLOAT8_E5M2
#define ORIG_DTYPE_X2 DT_FLOAT8_E4M3FN
#define ORIG_DTYPE_Y DT_FLOAT8_E5M2
#define quant_matmul_activation_quant quant_matmul_activation_quant_e5m2_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantE5M2Kernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantE5M2KernelCsv
#define QMMAQ_CSV_TARGET "QMMAQ_E5M2"
#else
#define DTYPE_X1 fp8_e4m3fn_t
#define DTYPE_X2 fp8_e5m2_t
#define DTYPE_Y fp8_e4m3fn_t
#define ORIG_DTYPE_X1 DT_FLOAT8_E4M3FN
#define ORIG_DTYPE_X2 DT_FLOAT8_E5M2
#define ORIG_DTYPE_Y DT_FLOAT8_E4M3FN
#if defined(QMMAQ_UT_DAV9201)
#define quant_matmul_activation_quant quant_matmul_activation_quant_dav9201_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantDav9201Kernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantDav9201KernelCsv
#else
#define quant_matmul_activation_quant quant_matmul_activation_quant_e4m3_ut
#define QMMAQ_KERNEL_SUITE QuantMatmulActivationQuantE4M3Kernel
#define QMMAQ_CSV_SUITE QuantMatmulActivationQuantE4M3KernelCsv
#endif
#define QMMAQ_CSV_TARGET "QMMAQ_E4M3"
#endif

#if defined(QMMAQ_UT_DAV9201)
#define QMMAQ_UT_SOC Dav9201
#define QMMAQ_CSV_TEST LoadsDav9201Cases
#if !defined(__CCE_KT_TEST__)
#error "The DAV_9201 Kernel UT requires the Tikicpulib CPU runner"
#endif
#else
#define QMMAQ_UT_SOC Dav3510
#define QMMAQ_CSV_TEST LoadsDav3510Cases
#endif

#ifdef __CCE_KT_TEST__
#ifndef __CCE_AICORE__
#define __CCE_AICORE__ 310
#endif
#include "quant_matmul_activation_quant_cpu_debug_stub.h"
#if defined(QMMAQ_UT_DAV9201) && !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201)
#error "The DAV_9201 Kernel UT requires a DAV_9201 tikicpulib target"
#endif
#if defined(QMMAQ_UT_E4M3_WEIGHT_NZ) || defined(QMMAQ_UT_FP4_WEIGHT_NZ)
#if !defined(FORMAT_FRACTAL_NZ)
#define FORMAT_FRACTAL_NZ 0x7FFFFFFF
#define QMMAQ_UT_LOCAL_FORMAT_FRACTAL_NZ
#endif
#if !defined(FORMAT_ND)
#define FORMAT_ND 0
#define QMMAQ_UT_LOCAL_FORMAT_ND
#endif
#define FORMAT_X2 FORMAT_FRACTAL_NZ
#else
#define FORMAT_X2 FORMAT_ND
#endif
#include "arch35/quant_matmul_activation_quant.cpp"
#undef FORMAT_X2
#if defined(QMMAQ_UT_LOCAL_FORMAT_FRACTAL_NZ)
#undef FORMAT_FRACTAL_NZ
#undef QMMAQ_UT_LOCAL_FORMAT_FRACTAL_NZ
#endif
#if defined(QMMAQ_UT_LOCAL_FORMAT_ND)
#undef FORMAT_ND
#undef QMMAQ_UT_LOCAL_FORMAT_ND
#endif
#undef make_mem_ptr
#undef asc_get_phy_buf_addr
#endif
#include "gtest/gtest.h"
#include "../test_quant_matmul_activation_quant_utils.h"

// Expand the dtype-specific suite names before GoogleTest stringifies them.
#define QMMAQ_TEST(suite, name) TEST(suite, name)
#define QMMAQ_TEST_P(suite, name) TEST_P(suite, name)
#define QMMAQ_INSTANTIATE_TEST_SUITE_P(...) INSTANTIATE_TEST_SUITE_P(__VA_ARGS__)

namespace {
#ifdef __CCE_KT_TEST__
using Entry = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);

#if defined(QMMAQ_UT_DAV9201)
__global__ __aicore__ void RecordTaskRatios(GM_ADDR ratios)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    if ASCEND_IS_AIC {
        ratios[0] = 1;
    } else if ASCEND_IS_AIV {
        const auto lane = AscendC::GetSubBlockIdx();
        if (lane < 2) {
            ratios[1 + lane] = static_cast<uint8_t>(AscendC::GetTaskRation());
        }
    }
}

template <int BATCHMODE, int EPILOGUE>
__global__ __aicore__ void RunSingleAiv(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale,
                                        GM_ADDR x3, GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    quant_matmul_activation_quant<0, 0, BATCHMODE, TPL_NO_FULLLOAD, EPILOGUE>(x1, x2, bias, x1Scale, x2Scale, x3, y,
                                                                              yScale, workspace, tiling);
}
#endif

template <int BATCHMODE, int ATRANS, int EPILOGUE>
Entry GetEpilogueEntry(const QuantMatmulActivationQuantKernelTestParam& item)
{
#if defined(QMMAQ_UT_DAV9201)
    static_assert(ATRANS == 0);
    if (item.fullLoad || item.transA || item.transB) {
        throw std::invalid_argument("DAV_9201 kernel UT requires non-transposed inputs and no full load: " +
                                    item.caseName);
    }
    return RunSingleAiv<BATCHMODE, EPILOGUE>;
#else
    constexpr Entry entries[2][2] = {{quant_matmul_activation_quant<ATRANS, 0, BATCHMODE, TPL_NO_FULLLOAD, EPILOGUE>,
                                      quant_matmul_activation_quant<ATRANS, 0, BATCHMODE, TPL_A_FULLLOAD, EPILOGUE>},
                                     {quant_matmul_activation_quant<ATRANS, 1, BATCHMODE, TPL_NO_FULLLOAD, EPILOGUE>,
                                      quant_matmul_activation_quant<ATRANS, 1, BATCHMODE, TPL_A_FULLLOAD, EPILOGUE>}};
    return entries[item.transB][item.fullLoad];
#endif
}

template <int BATCHMODE, int ATRANS>
Entry GetActivationEntry(const QuantMatmulActivationQuantKernelTestParam& item)
{
#if !defined(QMMAQ_UT_FP4) && !defined(QMMAQ_UT_FP4_WEIGHT_NZ)
    if (item.activation == 2) {
        return GetEpilogueEntry<BATCHMODE, ATRANS, TPL_EPILOGUE_SWIGLU>(item);
    }
    if (item.activation == 3) {
        return GetEpilogueEntry<BATCHMODE, ATRANS, TPL_EPILOGUE_SILU>(item);
    }
    if (item.activation == 4) {
        return GetEpilogueEntry<BATCHMODE, ATRANS, TPL_EPILOGUE_SIGMOID_MUL>(item);
    }
#endif
    return GetEpilogueEntry<BATCHMODE, ATRANS, TPL_EPILOGUE_GELU>(item);
}

template <int BATCHMODE>
Entry GetKernelEntry(const QuantMatmulActivationQuantKernelTestParam& item)
{
#if defined(QMMAQ_UT_FP4_WEIGHT_NZ) || defined(QMMAQ_UT_DAV9201)
    return GetActivationEntry<BATCHMODE, 0>(item);
#else
    return item.transA ? GetActivationEntry<BATCHMODE, 1>(item) : GetActivationEntry<BATCHMODE, 0>(item);
#endif
}

Entry SelectKernelEntry(const QuantMatmulActivationQuantKernelTestParam& item, bool withoutBatch)
{
    return withoutBatch ? GetKernelEntry<TPL_WITHOUT_BATCH>(item) : GetKernelEntry<TPL_WITH_BATCH>(item);
}
#endif

const QuantMatmulActivationQuantKernelCsvLoadResult& GetKernelCases()
{
#if defined(QMMAQ_UT_DAV9201)
    static const auto result = [] {
        auto dav3510 = QuantMatmulActivationQuantKernelTestUtils::GetParams("Dav3510", QMMAQ_CSV_TARGET);
        QuantMatmulActivationQuantKernelCsvLoadResult selected;
        selected.errors = std::move(dav3510.errors);
        using QMMAQ::ActivationAlg;
        struct Fixture {
            const char* name;
            ActivationAlg activation;
            uint8_t windowLen = 0;
        };
        constexpr Fixture fixtures[] = {
            {"silu_e4m3_n65", ActivationAlg::SILU},
            {"silu_e4m3_batch_bias", ActivationAlg::SILU},
            {"silu_multitile_n257", ActivationAlg::SILU, 6},
            {"gelu_tanh_s0_y36", ActivationAlg::TANH},
            {"gelu_erf_multitile_ff", ActivationAlg::ERF},
            {"swiglu_s0_y36", ActivationAlg::SWIGLU},
            {"sigmoid_qmmaq_e4m3_t0", ActivationAlg::SIGMOID},
        };
        for (const auto& fixture : fixtures) {
            auto found = std::find_if(dav3510.params.begin(), dav3510.params.end(),
                                      [&fixture](const auto& param) { return param.caseName == fixture.name; });
            if (found == dav3510.params.end() || found->activation != static_cast<uint32_t>(fixture.activation) ||
                found->mTailTile != 1 || (fixture.windowLen == 0 && found->nTailTile != 1)) {
                selected.errors.emplace_back(std::string("Missing or incompatible DAV_9201 fixture: ") + fixture.name);
                continue;
            }
            if (fixture.windowLen != 0) {
                found->caseName = "silu_e4m3_window6";
                found->windowLenOverride = fixture.windowLen;
                // Keep a full window before the final window. The golden stores one row for these inputs.
                found->m = 2U * found->windowLenOverride * found->baseM + 1U;
                found->nTailTile = 1;
            }
            selected.params.push_back(std::move(*found));
        }
        return selected;
    }();
#else
    static const auto result = QuantMatmulActivationQuantKernelTestUtils::GetParams("Dav3510", QMMAQ_CSV_TARGET);
#endif
    return result;
}

class QMMAQ_KERNEL_SUITE : public testing::TestWithParam<QuantMatmulActivationQuantKernelTestParam> {
protected:
    static void SetUpTestSuite()
    {
#ifdef __CCE_KT_TEST__
#if defined(QMMAQ_UT_DAV9201)
        AscendC::SetKernelMode(KernelMode::MIX_AIC_1_1);
        // Record the AIC, the first AIV and a second AIV if the runner falls back to 1:2.
        auto* ratios = static_cast<uint8_t*>(AscendC::GmAlloc(3));
        ASSERT_NE(ratios, nullptr);
        std::fill_n(ratios, 3, 0);
        // Probe without synchronization before launching the Cube/Vector kernel.
        const bool ran = KERNEL_RUN_KF(RecordTaskRatios, 1, ratios);
        const std::array<uint8_t, 3> observed{ratios[0], ratios[1], ratios[2]};
        AscendC::GmFree(ratios);
        ASSERT_TRUE(ran);
        ASSERT_EQ(observed, (std::array<uint8_t, 3>{1, 1, 0})) << "The simulator must launch one AIC and one AIV";
#else
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
#endif
#endif
    }

#if defined(QMMAQ_UT_DAV9201)
    static void TearDownTestSuite() { AscendC::SetKernelMode(KernelMode::MIX_MODE); }
#endif
};

QMMAQ_TEST(QMMAQ_CSV_SUITE, QMMAQ_CSV_TEST)
{
    const auto& result = GetKernelCases();
    for (const auto& error : result.errors) {
        ADD_FAILURE() << error;
    }
    EXPECT_FALSE(result.params.empty());
}

QMMAQ_TEST_P(QMMAQ_KERNEL_SUITE, ComputesValuesScalesAndPreservesGuards)
{
#ifdef __CCE_KT_TEST__
    const auto& param = GetParam();
    QuantMatmulActivationQuantKernelTestUtils::TestOneParamCase(
        param, [&param](bool withoutBatch) { return SelectKernelEntry(param, withoutBatch); });
#else
    GTEST_SKIP() << "Kernel CPU simulator is unavailable";
#endif
}

QMMAQ_INSTANTIATE_TEST_SUITE_P(QMMAQ_UT_SOC, QMMAQ_KERNEL_SUITE, testing::ValuesIn(GetKernelCases().params),
                               [](const testing::TestParamInfo<QuantMatmulActivationQuantKernelTestParam>& info) {
                                   return info.param.caseName;
                               });
} // namespace

#undef QMMAQ_TEST
#undef QMMAQ_TEST_P
#undef QMMAQ_INSTANTIATE_TEST_SUITE_P
#undef QMMAQ_KERNEL_SUITE
#undef QMMAQ_CSV_SUITE
#undef QMMAQ_CSV_TARGET
#undef QMMAQ_CSV_TEST
#undef QMMAQ_UT_SOC
#undef quant_matmul_activation_quant
#undef DTYPE_X1
#undef DTYPE_X2
#undef DTYPE_Y
#undef ORIG_DTYPE_X1
#undef ORIG_DTYPE_X2
#undef ORIG_DTYPE_Y
