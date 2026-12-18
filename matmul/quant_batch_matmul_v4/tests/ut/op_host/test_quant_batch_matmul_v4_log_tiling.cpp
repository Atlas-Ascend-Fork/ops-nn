/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>

#include "../../../op_host/op_tiling/quant_batch_matmul_v4_msd_tiling.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_perblock_tiling.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"

namespace optiling {
class QuantBatchMatmulV4TilingLogTest : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_NE(raw_, nullptr);
        ASSERT_NE(workspace_, nullptr);
        platform_.Init();
        gert::StorageShape x1({64, 256}, {64, 256});
        gert::StorageShape x2({256, 128}, {256, 128});
        gert::StorageShape y({64, 128}, {64, 128});
        holder_ = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&y})
                      .CompileInfo(&compileInfo_)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(raw_.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace_.get()))
                      .SetOpType("QuantBatchMatmulV4")
                      .Build();
        context_ = holder_.GetContext<gert::TilingContext>();
        ASSERT_NE(context_, nullptr);
        ASSERT_NE(context_->GetRawTilingData(), nullptr);
    }

    gert::TilingContext* context_ = nullptr;

private:
    QuantBatchMatmulV4CompileInfo compileInfo_{};
    fe::PlatFormInfos platform_;
    decltype(gert::TilingData::CreateCap(4096)) raw_ = gert::TilingData::CreateCap(4096);
    decltype(gert::ContinuousVector::Create<size_t>(1)) workspace_ = gert::ContinuousVector::Create<size_t>(1);
    gert::KernelRunContextHolder holder_;
};

TEST_F(QuantBatchMatmulV4TilingLogTest, MsdFormatsApiAndMatmulFields)
{
    QuantBatchMatmulV4MsdTiling tiling(context_);
    QuantBatchMatmulV4MsdTilingData data{};
    data.coreNum = 8;
    data.mSize = 128;
    data.kSize = 512;
    data.nSize = 256;
    data.groupSize = 64;
    data.matmulTiling.usedCoreNum = 4;
    data.matmulTiling.baseK = 32;
    tiling.tilingData_ = &data;

    const auto api = tiling.FormatTilingData();
    EXPECT_NE(api.find("CoreNum: 8 "), std::string::npos);
    EXPECT_NE(api.find("mSize: 128 kSize: 512 nSize: 256 groupSize: 64"), std::string::npos);
    const auto matmul = tiling.FormatMatmulTilingData();
    EXPECT_NE(matmul.find("usedCoreNum: 4 "), std::string::npos);
    EXPECT_NE(matmul.find("baseK: 32 "), std::string::npos);
}

TEST_F(QuantBatchMatmulV4TilingLogTest, PerblockAlignsBaseNAndUsesOneCoreForSmallOutput)
{
    QuantBatchMatmulV4PerblockTilingData data{};
    QuantBatchMatmulV4PerblockTiling tiling(context_);
    tiling.tilingData_ = &data;
    tiling.aicoreParams_.aicNum = 16;
    auto& info = tiling.compileInfo_;
    info.aicNum = tiling.aicoreParams_.aicNum;
    info.l0aSize = 64 * 1024;
    info.l0bSize = 64 * 1024;
    info.l0cSize = 128 * 1024;
    info.l1Size = 512 * 1024;
    info.l2Size = 32 * 1024 * 1024;

    auto& params = tiling.inputParams_;
    const auto savedParams = params;
    params = QuantBatchMatmulInfo{};
    params.opName = "QuantBatchMatmulV4";
    params.mSize = 64;
    params.kSize = 256;
    params.nSize = 128;
    params.batchA = params.batchB = params.batchC = 1;
    params.scaleDtype = ge::DT_FLOAT;
    params.cDtype = ge::DT_BF16;
    params.isPerBlock = true;
    const auto status = tiling.SetBasicTilingValue();
    params = savedParams;

    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.basicTiling_.baseN, 256U);
    EXPECT_EQ(tiling.basicTiling_.baseN % 32U, 0U);
    EXPECT_EQ(tiling.basicTiling_.usedCoreNum, 1U);
}

TEST_F(QuantBatchMatmulV4TilingLogTest, PerblockFormatsMatmulFields)
{
    QuantBatchMatmulV4PerblockTiling tiling(context_);
    QuantBatchMatmulV4PerblockTilingData data{};
    data.matmulTiling.M = 64;
    data.matmulTiling.N = 128;
    data.matmulTiling.Ka = 256;
    data.matmulTiling.Kb = 512;
    data.matmulTiling.usedCoreNum = 16;
    tiling.tilingData_ = &data;
    tiling.compileInfo_.aicNum = data.matmulTiling.usedCoreNum;
    const auto savedName = tiling.inputParams_.opName;
    tiling.inputParams_.opName = "QuantBatchMatmulV4";
    const auto status = tiling.DoLibApiTiling();
    tiling.inputParams_.opName = savedName;
    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(context_->GetRawTilingData()->GetDataSize(), sizeof(data));

    const auto matmul = tiling.FormatMatmulTilingData();
    EXPECT_NE(matmul.find("M: 64 N: 128 Ka: 256 Kb: 512 "), std::string::npos);
    EXPECT_NE(matmul.find("usedCoreNum: 16 "), std::string::npos);
}

} // namespace optiling
