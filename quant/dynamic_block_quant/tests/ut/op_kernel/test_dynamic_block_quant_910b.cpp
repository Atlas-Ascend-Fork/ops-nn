/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dynamic_block_quant_910b.cpp
 * \brief
 */

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

extern "C" __global__ __aicore__ void dynamic_block_quant(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace,
                                                          GM_ADDR tiling);

namespace {
struct GmFreeDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(static_cast<void*>(ptr));
        }
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmFreeDeleter>;

bool ReadFileWithExpectedSize(const std::string& path, size_t expectedSize, uint8_t* buffer)
{
    size_t actualSize = 0;
    if (!ReadFile(path, actualSize, buffer, expectedSize)) {
        return false;
    }
    return actualSize == expectedSize;
}
} // namespace

class dynamic_block_quant_910b : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "dynamic_block_quant_910b_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "dynamic_block_quant_910b_test TearDown\n" << std::endl; }
};

TEST_F(dynamic_block_quant_910b, test_case_float16_1)
{
    ASSERT_EQ(system("cp -rf "
                     "../../../../quant/dynamic_block_quant/tests/ut/op_kernel/dynamic_block_quant_data_910b ./"),
              0);
    ASSERT_EQ(system("chmod -R 755 ./dynamic_block_quant_data_910b/"), 0);
    ASSERT_EQ(system("cd ./dynamic_block_quant_data_910b/ && python3 gen_data.py '(1, 128)' 'float16'"), 0);

    const size_t expectedXByteSize = 1 * 128 * sizeof(half);
    const size_t yByteSize = 1 * 128 * sizeof(int8_t);
    const size_t scaleByteSize = 1 * 1 * sizeof(float);
    const size_t workspaceSize = 32;
    const uint32_t blockDim = 1;

    GmBuffer x(static_cast<uint8_t*>(AscendC::GmAlloc(expectedXByteSize)));
    GmBuffer y(static_cast<uint8_t*>(AscendC::GmAlloc(yByteSize)));
    GmBuffer scale(static_cast<uint8_t*>(AscendC::GmAlloc(scaleByteSize)));
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(workspaceSize)));
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(DynamicBlockQuantTilingData))));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(scale.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    const std::string dataDir = "./dynamic_block_quant_data_910b";
    const std::string inputXPath = dataDir + "/float16_input_x_dynamic_block_quant.bin";
    const std::string outputScalePath = dataDir + "/float16_output_scale_dynamic_block_quant.bin";
    ASSERT_TRUE(ReadFileWithExpectedSize(inputXPath, expectedXByteSize, x.get()));

    DynamicBlockQuantTilingData* tilingDatafromBin = reinterpret_cast<DynamicBlockQuantTilingData*>(tiling.get());

    tilingDatafromBin->tilingKey = 0;
    tilingDatafromBin->totalCoreNum = 40;
    tilingDatafromBin->ubSize = 196352;
    tilingDatafromBin->minScale = 0.0001f;
    tilingDatafromBin->roundMode = 1;
    tilingDatafromBin->dstType = 2;
    tilingDatafromBin->blockSizeRow = 1;
    tilingDatafromBin->blockSizeCol = 128;
    tilingDatafromBin->rowNum = 1;
    tilingDatafromBin->colNum = 128;
    tilingDatafromBin->usedCoreNum = 1;
    tilingDatafromBin->perCoreRowNum = 0;
    tilingDatafromBin->tailColBlockEndList[0] = 1;

    ICPU_SET_TILING_KEY(0);

    ICPU_RUN_KF(dynamic_block_quant, blockDim, x.get(), y.get(), scale.get(), workspace.get(), tiling.get());

    ASSERT_TRUE(WriteFile(outputScalePath, scale.get(), scaleByteSize));

    ASSERT_EQ(system(("cd " + dataDir + " && python3 compare_data.py").c_str()), 0);

    // 追加 1 字节，验证 compare_data.py 能识别非完整 float32 记录。
    {
        std::ofstream outputFile(outputScalePath, std::ios::binary | std::ios::app);
        ASSERT_TRUE(outputFile.is_open());
        outputFile.put('\0');
    }
    EXPECT_NE(system(("cd " + dataDir + " && python3 compare_data.py").c_str()), 0);
}

TEST_F(dynamic_block_quant_910b, truncated_input_is_rejected)
{
    const size_t expectedXByteSize = 1 * 128 * sizeof(half);
    const std::string dataDir = "./dynamic_block_quant_data_910b";
    const std::string truncatedPath = dataDir + "/float16_input_x_truncated.bin";
    ASSERT_EQ(system("mkdir -p ./dynamic_block_quant_data_910b"), 0);

    {
        std::ofstream outputFile(truncatedPath, std::ios::binary);
        ASSERT_TRUE(outputFile.is_open());
        std::vector<char> data(expectedXByteSize - sizeof(half), 0);
        outputFile.write(data.data(), data.size());
    }

    GmBuffer x(static_cast<uint8_t*>(AscendC::GmAlloc(expectedXByteSize)));
    ASSERT_NE(x.get(), nullptr);
    EXPECT_FALSE(ReadFileWithExpectedSize(truncatedPath, expectedXByteSize, x.get()));
    std::remove(truncatedPath.c_str());
}
