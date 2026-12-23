/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "situ_glu_group_quant_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

// The kernel entry is now a TPL template (optional-input presence dimensions,
// swiglu_mx_quant caliber): include the entry source under __CCE_KT_TEST__ and
// call it with explicit template arguments.
#ifdef __CCE_KT_TEST__
#include "../../../op_kernel/situ_glu_group_quant.cpp"
#endif

using namespace std;
using namespace SituGluGroupQuantOp;

class SituGluGroupQuantKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "SituGluGroupQuantKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "SituGluGroupQuantKernelTest TearDown" << endl; }
};

static void InitTilingData(SituGluGroupQuantTilingData* tilingData, int64_t totalRows, int64_t epr,
                           int64_t groupIndexCount, float beta, float linearBeta)
{
    tilingData->totalElements = totalRows * epr;
    tilingData->outputElementsPerRow = epr;
    tilingData->groupIndexCount = groupIndexCount;
    tilingData->chunkElements = epr < 3072 ? epr : 3072;
    tilingData->beta = beta;
    tilingData->linearBeta = linearBeta;
    tilingData->blockSize = 32;
    int64_t groupCount = (epr + 31) / 32;
    tilingData->scaleColNum = (groupCount + 1) / 2 * 2;
    tilingData->rowsPerBatch = 1; // UT keeps the legacy per-row cycle (K=1)
}

// Test BF16 basic: 2 experts x 4 rows each = 8 valid rows, EPR=128
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_bf16_basic)
{
    const int64_t totalRows = 8;
    const int64_t epr = 128;
    const int64_t groupIndexCount = 2;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = groupIndexCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* y_scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SituGluGroupQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(groupIndex);
    tokens[0] = 4;
    tokens[1] = 4;

    SituGluGroupQuantTilingData* tilingData = reinterpret_cast<SituGluGroupQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, groupIndexCount, 1.0f, 2.0f);

#undef DTYPE_X
#undef DTYPE_Y
#define DTYPE_X bfloat16_t
#define DTYPE_Y fp8_e4m3fn_t

    auto KernelFunc = [](GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::situ_glu_group_quant<TPL_HAS_GROUP_INDEX, TPL_NO_WEIGHT, TPL_ACTIVATE_NOT_LEFT, TPL_GROUP_LIST_COUNT,
                               TPL_LINEAR_ENABLED>(x, weight, groupIndex, y, y_scale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, nullptr, groupIndex, y, y_scale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(y_scale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test sparse semantics: group_index sums to 5 < totalRows=8 (padding skipped),
// zero-token expert included, high_precision on
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_padding_rows)
{
    const int64_t totalRows = 8;
    const int64_t epr = 128;
    const int64_t groupIndexCount = 3;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = groupIndexCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* y_scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SituGluGroupQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(groupIndex);
    tokens[0] = 2;
    tokens[1] = 0; // zero-token expert contributes no rows
    tokens[2] = 3;

    SituGluGroupQuantTilingData* tilingData = reinterpret_cast<SituGluGroupQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, groupIndexCount, 1.0f, 2.0f);

#undef DTYPE_X
#undef DTYPE_Y
#define DTYPE_X bfloat16_t
#define DTYPE_Y fp8_e4m3fn_t

    auto KernelFunc = [](GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::situ_glu_group_quant<TPL_HAS_GROUP_INDEX, TPL_NO_WEIGHT, TPL_ACTIVATE_NOT_LEFT, TPL_GROUP_LIST_COUNT,
                               TPL_LINEAR_ENABLED>(x, weight, groupIndex, y, y_scale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, nullptr, groupIndex, y, y_scale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(y_scale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test the recipes chunk boundary EPR=3072 (linked kernel copy is bf16-flavored:
// the tbe source is compiled once with the injected DTYPE macros)
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_epr_3072)
{
    const int64_t totalRows = 2;
    const int64_t epr = 3072;
    const int64_t groupIndexCount = 1;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = groupIndexCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* groupIndex = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* y_scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SituGluGroupQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(groupIndex);
    tokens[0] = 2;

    SituGluGroupQuantTilingData* tilingData = reinterpret_cast<SituGluGroupQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, groupIndexCount, 1.0f, 1.0f);

    auto KernelFunc = [](GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::situ_glu_group_quant<TPL_HAS_GROUP_INDEX, TPL_NO_WEIGHT, TPL_ACTIVATE_NOT_LEFT, TPL_GROUP_LIST_COUNT,
                               TPL_LINEAR_ENABLED>(x, weight, groupIndex, y, y_scale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, nullptr, groupIndex, y, y_scale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(groupIndex);
    AscendC::GmFree(y);
    AscendC::GmFree(y_scale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ---- group_list_type: cumsum mode (group_list_type=0) ----
// cumsum mode changes one thing: which rows are valid (the last cumulative row
// offset instead of the sum of all elements). In the CPU simulator the computed
// values are not dependable (y comes back as +0 / -0 only), so these tests do
// not compare values. They check the row selection: which output rows the
// kernel writes and which it leaves at the sentinel they were prefilled with.
// The values are compared against a CPU reference on board by the aclnn / GE
// examples.
// The simulator of ascend950 must be the one in use: with the Ascend 910B1
// simulator ahead of it on LD_LIBRARY_PATH, this kernel only logs
// "exec unknown instr" and writes nothing.

// Sentinel that marks output bytes the kernel must not write.
constexpr uint8_t kSentinel = 0xA5;
// Value stored in the int64 slot right before the group_index the kernel
// receives. It is positive and larger than the row count, so a read at index
// -1 (what an empty group_index must never do) would turn rows valid and
// overwrite the sentinel.
constexpr int64_t kGuardToken = 100;

static bool AllBytesAre(const uint8_t* data, size_t size, uint8_t value)
{
    for (size_t i = 0; i < size; i++) {
        if (data[i] != value) {
            return false;
        }
    }
    return true;
}

// Buffers of one cumsum-mode launch: 8 rows, EPR=128.
struct CumsumTestBuffers {
    static constexpr int64_t kRows = 8;
    static constexpr int64_t kEpr = 128;
    // ceil(EPR / 32) groups, rounded up to even: 4 scale bytes per row
    static constexpr int64_t kScaleCols = 4;

    size_t outputSize = kRows * kEpr * sizeof(uint8_t);
    size_t scaleSize = kRows * kScaleCols * sizeof(uint8_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(kRows * kEpr * 2 * sizeof(uint16_t));
    // [guard, t0, t1, t2]: the kernel gets the address of t0.
    uint8_t* groupIndexRaw = (uint8_t*)AscendC::GmAlloc(4 * sizeof(int64_t));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SituGluGroupQuantTilingData));

    CumsumTestBuffers()
    {
        for (size_t i = 0; i < kRows * kEpr * 2 * sizeof(uint16_t); i++) {
            x[i] = static_cast<uint8_t>(rand() % 256);
        }
        reinterpret_cast<int64_t*>(groupIndexRaw)[0] = kGuardToken;
        memset(y, kSentinel, outputSize);
        memset(scale, kSentinel, scaleSize);
    }

    ~CumsumTestBuffers()
    {
        AscendC::GmFree(x);
        AscendC::GmFree(groupIndexRaw);
        AscendC::GmFree(y);
        AscendC::GmFree(scale);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }

    // group_index as the kernel sees it (the guard slot is not part of it)
    int64_t* Tokens() { return reinterpret_cast<int64_t*>(groupIndexRaw) + 1; }

    // Runs the cumsum instance with group_index holding groupIndexCount elements.
    void Launch(int64_t groupIndexCount)
    {
        InitTilingData(reinterpret_cast<SituGluGroupQuantTilingData*>(tiling), kRows, kEpr, groupIndexCount, 1.0f,
                       2.0f);

        auto KernelFunc = [](GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR y_scale,
                             GM_ADDR workspace, GM_ADDR tiling) {
            ::situ_glu_group_quant<TPL_HAS_GROUP_INDEX, TPL_NO_WEIGHT, TPL_ACTIVATE_NOT_LEFT, TPL_GROUP_LIST_CUMSUM,
                                   TPL_LINEAR_ENABLED>(x, weight, groupIndex, y, y_scale, workspace, tiling);
        };
        uint32_t blockDim = 24;
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(KernelFunc, blockDim, x, nullptr, reinterpret_cast<uint8_t*>(Tokens()), y, scale, workspace,
                    tiling);
    }

    // True when the kernel wrote the row: at least one y or y_scale byte of the
    // row no longer holds the sentinel.
    bool RowIsWritten(int64_t row) const
    {
        return !AllBytesAre(y + row * kEpr, kEpr, kSentinel) ||
               !AllBytesAre(scale + row * kScaleCols, kScaleCols, kSentinel);
    }
};

// cumsum mode: [2, 5, 8] are cumulative row ends, so all 8 rows are valid.
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_cumsum_all_rows)
{
    CumsumTestBuffers buf;
    buf.Tokens()[0] = 2;
    buf.Tokens()[1] = 5;
    buf.Tokens()[2] = 8;
    buf.Launch(3);

    for (int64_t row = 0; row < CumsumTestBuffers::kRows; row++) {
        EXPECT_TRUE(buf.RowIsWritten(row)) << "row " << row;
    }
}

// cumsum mode with padding: the last cumulative offset 5 is below the 8 rows of
// x, so rows [0, 5) are written and rows [5, 8) keep the sentinel.
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_cumsum_padding_rows)
{
    CumsumTestBuffers buf;
    buf.Tokens()[0] = 2;
    buf.Tokens()[1] = 5;
    buf.Launch(2);

    for (int64_t row = 0; row < CumsumTestBuffers::kRows; row++) {
        EXPECT_EQ(row < 5, buf.RowIsWritten(row)) << "row " << row;
    }
}

// cumsum mode with an empty group_index: there is no last element to read, so
// no row is valid and the outputs keep the sentinel.
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_quant_cumsum_empty_group_index)
{
    CumsumTestBuffers buf;
    buf.Launch(0);

    for (int64_t row = 0; row < CumsumTestBuffers::kRows; row++) {
        EXPECT_FALSE(buf.RowIsWritten(row)) << "row " << row;
    }
}

// cumsum mode with the last element above totalRows: clamped to totalRows, so
// every row is valid and written. Guards the upper clamp — without it the
// kernel would write past the output buffer.
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_cumsum_last_above_total_clamped)
{
    CumsumTestBuffers buf;
    buf.Tokens()[0] = kGuardToken;
    buf.Launch(1);

    for (int64_t row = 0; row < CumsumTestBuffers::kRows; row++) {
        EXPECT_TRUE(buf.RowIsWritten(row)) << "row " << row;
    }
}

// cumsum mode with a negative last element: clamped to 0 valid rows, no row
// is written. Guards the lower clamp — without it the row loop would iterate
// with a negative count (or huge unsigned) and write out of bounds.
TEST_F(SituGluGroupQuantKernelTest, test_situ_glu_group_quant_cumsum_last_negative_clamped)
{
    CumsumTestBuffers buf;
    buf.Tokens()[0] = -3;
    buf.Launch(1);

    for (int64_t row = 0; row < CumsumTestBuffers::kRows; row++) {
        EXPECT_FALSE(buf.RowIsWritten(row)) << "row " << row;
    }
}
