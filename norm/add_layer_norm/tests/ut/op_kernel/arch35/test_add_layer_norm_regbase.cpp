/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_operator.h"

// Make the explicit register API template calls visible to the host C++ compiler.
namespace AddLayerNorm {
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
} // namespace AddLayerNorm
#include "arch35/add_layer_norm.cpp"

namespace {
namespace fs = std::filesystem;
constexpr int64_t ROWS = 37;
constexpr int64_t VL_FP32 = 64;
constexpr int64_t WELFORD_TILE_COLS = 2048;

auto AllocateGm(size_t bytes)
{
    return std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)),
                                                                AscendC::GmFree);
}

class AddLayerNormRegbaseTest : public testing::Test {
protected:
    void SetUp() override
    {
        char pattern[] = "add_layer_norm_regbase_XXXXXX";
        ASSERT_NE(mkdtemp(pattern), nullptr);
        dir = pattern;
        fs::copy_file(fs::path(ADD_LAYER_NORM_DATA_DIR) / "gen_data.py", dir / "gen_data.py");
        fs::copy_file(fs::path(ADD_LAYER_NORM_DATA_DIR) / "compare_data.py", dir / "compare_data.py");
    }

    void TearDown() override
    {
        if (!dir.empty()) {
            fs::remove_all(dir);
        }
    }

    void Run(uint64_t key)
    {
        SCOPED_TRACE(key);
        const bool welford = key >= 8100;
        const int64_t cols = welford ? 13000 : 13;
        const int64_t tileCols = welford ? WELFORD_TILE_COLS : cols;
        const auto biasKind = key % 10;
        const char* biasMode[] = {"none", "elementwise", "broadcast"};
        const std::string cd = "cd " + dir.string() + " && ";
        const std::string colStr = std::to_string(cols);
        const std::string generate = cd + "python3 gen_data.py '(" + std::to_string(ROWS) + "," + colStr + ")' '(" +
                                     colStr + ")' float32 " + biasMode[biasKind];
        ASSERT_EQ(std::system(generate.c_str()), 0);

        const size_t colBytes = cols * sizeof(float);
        const size_t inputBytes = ROWS * colBytes;
        const size_t statBytes = ROWS * sizeof(float);
        const size_t biasBytes = biasKind == 1 ? inputBytes : colBytes;
        auto x1 = AllocateGm(inputBytes);
        auto x2 = AllocateGm(inputBytes);
        auto gamma = AllocateGm(colBytes);
        auto beta = AllocateGm(colBytes);
        auto bias = AllocateGm(biasBytes);
        auto y = AllocateGm(inputBytes);
        auto mean = AllocateGm(statBytes);
        auto rstd = AllocateGm(statBytes);
        auto x = AllocateGm(inputBytes);
        auto tiling = AllocateGm(sizeof(AddLayerNormRegbaseTilingData));
        const auto read = [&](const char* name, uint8_t* buf, size_t bytes) {
            size_t actual = 0;
            return ReadFile((dir / (std::string("float32_input_") + name + ".bin")).string(), actual, buf, bytes) &&
                   actual == bytes;
        };
        ASSERT_TRUE(read("x1", x1.get(), inputBytes));
        ASSERT_TRUE(read("x2", x2.get(), inputBytes));
        ASSERT_TRUE(read("gamma", gamma.get(), colBytes));
        ASSERT_TRUE(read("beta", beta.get(), colBytes));
        if (biasKind != 0) {
            ASSERT_TRUE(read("bias", bias.get(), biasBytes));
        }

        AddLayerNormRegbaseTilingData td{};
        td.blockSize = 32;
        td.usedCoreNum = 1;
        td.vlFp32 = VL_FP32;
        td.tailCoreStartIndex = 1;
        td.rowsPerCore = ROWS;
        td.rowsPerLoop = welford ? 1 : 8;
        td.cols = cols;
        td.colsPerLoop = tileCols;
        td.colsLoopCount = (cols + tileCols - 1) / tileCols;
        td.colsTail = cols - (td.colsLoopCount - 1) * tileCols;
        td.binaryAddNum = welford ? WELFORD_TILE_COLS / 2 : VL_FP32;
        td.binaryAddLastNum = td.binaryAddNum / VL_FP32;
        td.eps = 1e-5f;
        td.outputX = 1;
        ASSERT_NE(tiling.get(), nullptr);
        std::memcpy(tiling.get(), &td, sizeof(td));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_SET_TILING_KEY(key);
        ICPU_RUN_KF(add_layer_norm, 1, x1.get(), x2.get(), gamma.get(), beta.get(), biasKind ? bias.get() : nullptr,
                    y.get(), mean.get(), rstd.get(), x.get(), nullptr, tiling.get());

        ASSERT_TRUE(WriteFile((dir / "float32_output_y.bin").string(), y.get(), inputBytes));
        ASSERT_TRUE(WriteFile((dir / "float32_output_mean.bin").string(), mean.get(), statBytes));
        ASSERT_TRUE(WriteFile((dir / "float32_output_rstd.bin").string(), rstd.get(), statBytes));
        ASSERT_TRUE(WriteFile((dir / "float32_output_x.bin").string(), x.get(), inputBytes));
        ASSERT_EQ(std::system((cd + "python3 compare_data.py float32").c_str()), 0);
    }

private:
    fs::path dir;
};

TEST_F(AddLayerNormRegbaseTest, FullLoadNoBias) { Run(8000); }

TEST_F(AddLayerNormRegbaseTest, FullLoadElementwiseBias) { Run(8001); }

TEST_F(AddLayerNormRegbaseTest, FullLoadBroadcastBias) { Run(8002); }

TEST_F(AddLayerNormRegbaseTest, WelfordNoBias) { Run(8100); }

TEST_F(AddLayerNormRegbaseTest, WelfordElementwiseBias) { Run(8101); }

TEST_F(AddLayerNormRegbaseTest, WelfordBroadcastBias) { Run(8102); }
} // namespace
