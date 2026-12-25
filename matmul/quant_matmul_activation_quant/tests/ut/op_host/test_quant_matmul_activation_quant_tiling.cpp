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
#include <stdlib.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "../../../op_kernel/arch35/quant_matmul_activation_quant_tiling_key.h"

#define protected public
#define private public
#include "op_host/tiling_templates_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_compile_info.h"
#include "../../../op_host/op_tiling/quant_matmul_activation_quant_helper.h"
#include "../../../op_host/op_tiling/quant_matmul_activation_quant_base_block_calculator.h"
#include "../../../op_host/op_tiling/quant_matmul_activation_mx_quant_tiling.h"
#include "../../../op_kernel/arch35/quant_matmul_activation_quant_tiling_data.h"
#include "ut_string_utils.h"
#undef private
#undef protected

using namespace ut_str;
using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;

static_assert(sizeof(QMMAQ::QMMAQTilingData) == 104);
static_assert(alignof(QMMAQ::QMMAQTilingData) == 8);
static_assert(offsetof(QMMAQ::QMMAQTilingData, windowLen) == 99);
static_assert(offsetof(QMMAQ::QMMAQTilingData, activationType) == 100);
static_assert(offsetof(QMMAQ::QMMAQTilingData, scaleAlg) == 101);
static_assert(offsetof(QMMAQ::QMMAQTilingData, roundMode) == 102);
static_assert(sizeof(QMMAQ::QMMAQWithoutBatchTilingData) == 56);
static_assert(alignof(QMMAQ::QMMAQWithoutBatchTilingData) == 8);
static_assert(offsetof(QMMAQ::QMMAQWithoutBatchTilingData, windowLen) == 46);
static_assert(offsetof(QMMAQ::QMMAQWithoutBatchTilingData, activationType) == 47);
static_assert(offsetof(QMMAQ::QMMAQWithoutBatchTilingData, scaleAlg) == 48);
static_assert(offsetof(QMMAQ::QMMAQWithoutBatchTilingData, roundMode) == 49);

constexpr uint32_t kDav9201CubeCores = 36;
constexpr uint16_t kDav9201WindowLength = 6;
constexpr uint32_t kDav9201ExpectedMaxTileRows = 128;
constexpr uint32_t kDav9201ExpectedMaxCubeTileColumns = 256;
constexpr uint32_t kDav9201ExpectedMaxTileBaseK = 128;
constexpr uint32_t kDav9201ExpectedEpilogueUbBytes = 233 * 1024;

static const string kDav3510CompileInfo = R"({
    "hardware_info": {
        "BT_SIZE": 4096, "load3d_constraints": "0",
        "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
        "intrinsic_fix_pipe_l0c2out_f322bf16": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
        "Intrinsic_fix_pipe_pre_conv_cast": true,
        "Intrinsic_data_move_l12bt": true,
        "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
        "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"
    }
})";

struct QuantMatmulActivationQuantTilingParam {
    std::string socVersion;
    std::string caseName;
    std::string activationType = "gelu_tanh";
    std::string quantMode = "mx";
    std::string roundMode = "rint";
    gert::Shape x1Shape;
    gert::Shape x2OriginShape;
    gert::Shape x2StorageShape;
    gert::Shape x1ScaleShape;
    gert::Shape x2ScaleShape;
    gert::Shape biasShape;
    gert::Shape x3Shape;
    gert::Shape yShape;
    gert::Shape yScaleShape;
    int64_t groupSize = 0;
    int64_t scaleAlg = 0;
    int64_t expectTilingKey = -1;
    ge::DataType x1Dtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType x2Dtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType x1ScaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType x2ScaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType biasDtype = ge::DT_FLOAT;
    ge::DataType x3Dtype = ge::DT_BF16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    float dstTypeMax = 6.0f;
    bool hasBias = false;
    bool hasX3 = false;
    bool x2IsNz = true;
    bool transposeX1 = false;
    bool transposeX2 = false;
    bool expectResult = true;
    uint32_t dav9201CubeCores = kDav9201CubeCores;
    uint16_t expectedDav9201WindowLen = kDav9201WindowLength;
    uint32_t vectorCoresOverride = 0;
    uint32_t ubBytesOverride = 0;
};

struct QuantMatmulActivationQuantTilingCsvLoadResult {
    std::vector<QuantMatmulActivationQuantTilingParam> params;
    std::vector<std::string> errors;
};

static QuantMatmulActivationQuantTilingCsvLoadResult LoadParams(const std::string& socVersion)
{
    QuantMatmulActivationQuantTilingCsvLoadResult result;
    std::string rootPath(ut_str::GetExeDirPath() + "../../../../");
    std::string casePath(rootPath + "matmul/quant_matmul_activation_quant/tests/ut/op_host/"
                                    "test_quant_matmul_activation_quant_tiling.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        result.errors.push_back("cannot open case file: " + casePath);
        return result;
    }

    std::string line;
    bool skipHeader = true;
    constexpr size_t kExpectedCols = 31UL;
    size_t lineNo = 0UL;
    while (std::getline(csvData, line)) {
        ++lineNo;
        const std::string trimLine = Trim(line);
        if (trimLine.empty() || trimLine[0] == '#') {
            continue;
        }
        if (skipHeader) {
            skipHeader = false;
            continue;
        }

        std::vector<std::string> cols;
        SplitStr2Vec(line, ",", cols);
        if (cols.size() != kExpectedCols) {
            result.errors.push_back("skip invalid csv line " + std::to_string(lineNo) + " in " + casePath +
                                    ": expected " + std::to_string(kExpectedCols) + " columns, got " +
                                    std::to_string(cols.size()));
            continue;
        }

        try {
            QuantMatmulActivationQuantTilingParam param;
            size_t idx = 0UL;
            param.socVersion = Trim(cols[idx++]);
            param.caseName = Trim(cols[idx++]);
            param.x1Shape = ParseShape(cols[idx++]);
            param.x2OriginShape = ParseShape(cols[idx++]);
            param.x2StorageShape = ParseShape(cols[idx++]);
            param.x1ScaleShape = ParseShape(cols[idx++]);
            param.x2ScaleShape = ParseShape(cols[idx++]);
            std::string biasShapeStr = Trim(cols[idx++]);
            if (!biasShapeStr.empty()) {
                param.biasShape = ParseShape(biasShapeStr);
            }
            param.yShape = ParseShape(cols[idx++]);
            param.yScaleShape = ParseShape(cols[idx++]);
            param.x2IsNz = (strcasecmp(Trim(cols[idx++]).c_str(), "NZ") == 0);
            param.hasBias = (strcasecmp(Trim(cols[idx++]).c_str(), "true") == 0);
            param.transposeX1 = (strcasecmp(Trim(cols[idx++]).c_str(), "true") == 0);
            param.transposeX2 = (strcasecmp(Trim(cols[idx++]).c_str(), "true") == 0);
            param.x1Dtype = ParseDtype(Trim(cols[idx++]));
            param.x2Dtype = ParseDtype(Trim(cols[idx++]));
            param.x1ScaleDtype = ParseDtype(Trim(cols[idx++]));
            param.x2ScaleDtype = ParseDtype(Trim(cols[idx++]));
            std::string biasDtypeStr = Trim(cols[idx++]);
            if (!biasDtypeStr.empty()) {
                param.biasDtype = ParseDtype(biasDtypeStr);
            }
            param.yDtype = ParseDtype(Trim(cols[idx++]));
            param.groupSize = stoll(Trim(cols[idx++]));
            param.activationType = Trim(cols[idx++]);
            param.quantMode = Trim(cols[idx++]);
            param.roundMode = Trim(cols[idx++]);
            param.scaleAlg = stoll(Trim(cols[idx++]));
            param.dstTypeMax = static_cast<float>(std::stod(Trim(cols[idx++])));
            param.expectResult = (strcasecmp(Trim(cols[idx++]).c_str(), "true") == 0);
            std::string tilingKeyStr = Trim(cols[idx++]);
            param.expectTilingKey = tilingKeyStr.empty() ? -1 : stoll(tilingKeyStr);
            ++idx; // comment column
            param.hasX3 = !Trim(cols[idx]).empty();
            param.x3Shape = ParseShape(cols[idx++]);
            if (!Trim(cols[idx]).empty()) {
                param.x3Dtype = ParseDtype(Trim(cols[idx]));
            }

            if (param.socVersion != socVersion) {
                continue;
            }

            result.params.push_back(param);
        } catch (const std::exception& e) {
            result.errors.push_back("skip invalid csv line " + std::to_string(lineNo) + " in " + casePath + ": " +
                                    e.what());
        }
    }

    if (result.params.empty()) {
        result.errors.push_back("no valid tiling cases loaded from: " + casePath + " for socVersion: " + socVersion);
    }
    return result;
}

static const std::array<QuantMatmulActivationQuantTilingCsvLoadResult, 2>& GetParamsLoadResults()
{
    static const std::array<QuantMatmulActivationQuantTilingCsvLoadResult, 2> kCases{LoadParams("Dav3510"),
                                                                                     LoadParams("Dav9201")};
    return kCases;
}

static std::vector<QuantMatmulActivationQuantTilingParam> GetParams()
{
    std::vector<QuantMatmulActivationQuantTilingParam> params;
    for (const auto& cases : GetParamsLoadResults()) {
        params.insert(params.end(), cases.params.begin(), cases.params.end());
        if (cases.params.empty() || cases.params.front().socVersion == "Dav3510") {
            continue;
        }
        // Reuse the valid SiLU case with only its platform resources changed.
        const auto& valid = cases.params.front();
        auto windowAt32Cores = valid;
        windowAt32Cores.caseName += "_32_cube_cores";
        windowAt32Cores.dav9201CubeCores = 32;
        windowAt32Cores.expectedDav9201WindowLen = 4;
        params.push_back(windowAt32Cores);

        auto badRatio = valid;
        badRatio.caseName += "_rejects_1_to_2";
        badRatio.vectorCoresOverride = 2 * valid.dav9201CubeCores;
        badRatio.expectResult = false;
        params.push_back(badRatio);

        auto smallUb = valid;
        smallUb.caseName += "_rejects_small_ub";
        smallUb.ubBytesOverride = kDav9201ExpectedEpilogueUbBytes - 1;
        smallUb.expectResult = false;
        params.push_back(smallUb);

        for (const auto& param : cases.params) {
            if (param.caseName != "dav9201_sigmoid_nd_base_n32") {
                continue;
            }
            auto exactUb = param;
            exactUb.caseName += "_accepts_exact_ub";
            exactUb.ubBytesOverride = kDav9201ExpectedEpilogueUbBytes;
            params.push_back(exactUb);

            auto insufficientUb = param;
            insufficientUb.caseName += "_rejects_small_ub";
            insufficientUb.ubBytesOverride = kDav9201ExpectedEpilogueUbBytes - 1;
            insufficientUb.expectResult = false;
            params.push_back(insufficientUb);
            break;
        }
    }
    return params;
}

using QuantMatmulActivationQuantMxHelper = QuantMatmulActivationQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>;

TEST(QuantMatmulActivationQuantContext, RejectsMissingRawTilingData)
{
    gert::StorageShape shape({1}, {1});
    QuantBatchMatmulV3CompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("QuantMatmulActivationQuant")
                      .NodeIoNum(6, 2)
                      .InputShapes({&shape, &shape, nullptr, &shape, &shape, nullptr})
                      .OutputShapes({&shape, &shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(nullptr)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetRawTilingData(), nullptr);
    // Construction must not dereference framework storage before CheckContext.
    QuantMatmulActivationQuantMXBasicAPITiling tiling(context);
    EXPECT_EQ(tiling.CheckContext(), ge::GRAPH_FAILED);
}

// These two tests are white-box checks of the tail-search ordering.  They inject an
// adaptive-window state that cannot be expressed by the public tiling CSV schema;
// ordinary operator cases remain data-driven by the CSV below.
static void SetupTailSplitHelper(QuantMatmulActivationQuantMxHelper& helper, bool isAFullLoad,
                                 QMMAQ::ActivationAlg activationType)
{
    ResetQuantBatchMatmulV3InputParams();
    helper.activationType_ = activationType;
    helper.aicoreParams_.aicNum = 32UL;
    helper.inputParams_.mSize = isAFullLoad ? 256UL : 258UL;
    helper.inputParams_.nSize = isAFullLoad ? 4352UL : 256UL;
    helper.inputParams_.transA = false;
    helper.inputParams_.bFormat = ge::FORMAT_ND;
    helper.inputParams_.aDtype = ge::DT_FLOAT8_E4M3FN;
    helper.inputParams_.bDtype = ge::DT_FLOAT8_E4M3FN;
    helper.isAFullLoad_ = isAFullLoad;
    helper.adaptiveWin_.useTailWinLogic = true;
    helper.adaptiveWin_.baseM = 128UL;
    helper.adaptiveWin_.baseN = 256UL;
    helper.adaptiveWin_.mBlockCnt = isAFullLoad ? 2UL : 3UL;
    helper.adaptiveWin_.nBlockCnt = isAFullLoad ? 17UL : 1UL;
    helper.adaptiveWin_.totalBlockCnt = isAFullLoad ? 34UL : 3UL;
    helper.adaptiveWin_.totalWinCnt = isAFullLoad ? 2UL : 1UL;
    helper.adaptiveWin_.tailWinBlockCnt = isAFullLoad ? 2UL : 3UL;
    helper.adaptiveWin_.mTail = isAFullLoad ? 128UL : 2UL;
    helper.adaptiveWin_.nTail = 256UL;
    helper.adaptiveWin_.mTailTile = 7UL;
    helper.adaptiveWin_.nTailTile = 5UL;
    helper.adaptiveWin_.nBaseTailSplitCnt = 4UL;
    helper.adaptiveWin_.nTailMain = 64UL;
}

TEST(QuantMatmulActivationQuantTailSplit, SwiGluNonFullLoadSearchesMOnlyBeforeCoreCount)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    SetupTailSplitHelper(helper, false, QMMAQ::ActivationAlg::SWIGLU);

    helper.CalcTailRoundBasicBlockSplit();

    // A coupled M/N search would spend cores on N=2 and stop M at 5 for this shape.
    EXPECT_EQ(helper.adaptiveWin_.mTailTile, 8UL);
    EXPECT_EQ(helper.adaptiveWin_.nTailTile, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nBaseTailSplitCnt, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nTailMain, 0UL);
    EXPECT_EQ(helper.CalUsedCoreNum(), 24U);
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantTailSplit, SwiGluAFullLoadKeepsTailRoundUnsplit)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    SetupTailSplitHelper(helper, true, QMMAQ::ActivationAlg::SWIGLU);

    helper.CalcTailRoundBasicBlockSplit();

    EXPECT_EQ(helper.adaptiveWin_.mTailTile, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nTailTile, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nBaseTailSplitCnt, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nTailMain, 0UL);
    EXPECT_EQ(helper.CalUsedCoreNum(), 32U);
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantTailSplit, RebalancesNBlocksOnlyForPhysicalN)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    SetupTailSplitHelper(helper, true, QMMAQ::ActivationAlg::SILU);
    helper.inputParams_.nSize = 640UL;
    helper.adaptiveWin_.nBlockCnt = 3UL;
    helper.adaptiveWin_.nTail = 128UL;
    helper.adaptiveWin_.totalBlockCnt = 6UL;
    helper.adaptiveWin_.totalWinCnt = 1UL;
    helper.adaptiveWin_.tailWinBlockCnt = 6UL;

    // The original 256 + 256 + 128 can be split into 224 + 224 + 192 in one round.
    uint64_t splitCount = 1UL;
    uint64_t tailMain = 0UL;
    helper.GetOuterNAxisTailCnt(splitCount, tailMain);
    EXPECT_EQ(splitCount, 3UL);
    EXPECT_EQ(tailMain, 224UL);

    // SwiGLU schedules N/2 and must discard the split computed for the physical N.
    helper.activationType_ = QMMAQ::ActivationAlg::SWIGLU;
    helper.GetOuterNAxisTailCnt(splitCount, tailMain);
    EXPECT_EQ(splitCount, 1UL);
    EXPECT_EQ(tailMain, 0UL);
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantTailSplit, CompleteMRoundsRespectWindowLength)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    SetupTailSplitHelper(helper, true, QMMAQ::ActivationAlg::SILU);
    auto& window = helper.adaptiveWin_;
    window.mBlockCnt = helper.aicoreParams_.aicNum;
    helper.inputParams_.mSize = window.mBlockCnt * window.baseM;
    window.nTail = 128UL;
    // Two N blocks divide the four-block window. With three blocks the shorter last round
    // already runs separately, so redistributing the same tail would save no work.
    for (uint64_t nBlocks : {2UL, 3UL}) {
        window.nBlockCnt = nBlocks;
        window.totalBlockCnt = window.mBlockCnt * nBlocks;
        window.totalWinCnt = nBlocks;
        window.tailWinBlockCnt = 0UL;
        helper.inputParams_.nSize = (nBlocks - 1UL) * window.baseN + window.nTail;
        uint64_t splitCount = 1UL;
        uint64_t tailMain = 0UL;
        helper.GetOuterNAxisTailCnt(splitCount, tailMain);
        EXPECT_EQ(splitCount, nBlocks == 2UL ? 2UL : 1UL);
        EXPECT_EQ(tailMain, nBlocks == 2UL ? 192UL : 0UL);
        EXPECT_EQ(helper.IsAligned32(tailMain), splitCount > 1UL);
    }
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantTailSplit, AFullLoadRespectsFp4NzAlignment)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    SetupTailSplitHelper(helper, true, QMMAQ::ActivationAlg::SILU);
    helper.inputParams_.aDtype = ge::DT_FLOAT4_E2M1;
    helper.inputParams_.bDtype = ge::DT_FLOAT4_E2M1;
    helper.CalcTailBasicBlockAfullLoad();
    EXPECT_EQ(helper.adaptiveWin_.mTailTile, 1UL);
    EXPECT_EQ(helper.adaptiveWin_.nTailTile, 8UL);

    // A 32-byte NZ block holds 64 FP4 values.
    helper.inputParams_.bFormat = ge::FORMAT_FRACTAL_NZ;
    helper.CalcTailBasicBlockAfullLoad();
    EXPECT_EQ(helper.adaptiveWin_.nTailTile, 4UL);

    helper.adaptiveWin_.tailWinBlockCnt = 0UL;
    helper.CalcTailBasicBlockAfullLoad();
    EXPECT_EQ(helper.adaptiveWin_.nTailTile, 1UL);
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantDef, TilingScaleIndexMatchesRegisteredWeightScale)
{
    auto def = ops::OpDefFactory::OpDefCreate("QuantMatmulActivationQuant");
    auto& inputs = def.GetInputs();
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    const auto scaleIdx = helper.GetScaleIdx();
    ASSERT_LT(scaleIdx, inputs.size());
    EXPECT_STREQ(inputs[scaleIdx].GetParamName().GetString(), "x2_scale");
    EXPECT_EQ(inputs[scaleIdx].GetParamType(), ops::OPTIONAL);
}

TEST(QuantMatmulActivationQuantMx, RequiresSameWidthInputsAndBothGroupScales)
{
    QuantMatmulActivationQuantMxHelper helper(nullptr);
    ResetQuantBatchMatmulV3InputParams();
    auto& params = helper.inputParams_;
    params.aDtype = ge::DT_FLOAT8_E4M3FN;
    params.bDtype = ge::DT_FLOAT8_E5M2;
    params.scaleDtype = ge::DT_FLOAT8_E8M0;
    params.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    params.isMxPerGroup = true;
    // E8M0 is reserved for scales.
    EXPECT_FALSE(helper.IsFp8Dtype(params.scaleDtype));
    EXPECT_FALSE(helper.IsFp4Dtype(params.scaleDtype));
    EXPECT_TRUE(helper.IsMxQuant());
    params.aDtype = ge::DT_FLOAT4_E2M1;
    EXPECT_FALSE(helper.IsMxQuant());
    params.bDtype = ge::DT_FLOAT4_E2M1;
    EXPECT_TRUE(helper.IsMxQuant());
    params.isMxPerGroup = false;
    EXPECT_FALSE(helper.IsMxQuant());
    params.isMxPerGroup = true;
    params.perTokenScaleDtype = ge::DT_FLOAT;
    EXPECT_FALSE(helper.IsMxQuant());
    ResetQuantBatchMatmulV3InputParams();
}

static auto MakeTilingContext(QuantBatchMatmulV3CompileInfo& compileInfo, fe::PlatFormInfos& platformInfo,
                              const uint8_t* rawTiling)
{
    // The tiling constructor clears the output buffer. Only placeholder tensors are needed to build the context.
    return gert::TilingContextFaker()
        .SetOpType("QuantMatmulActivationQuant")
        .NodeIoNum(1, 1)
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo)
        .TilingData(rawTiling)
        .Build();
}

TEST(QuantMatmulActivationQuantContext, RejectsUnsupportedArchitectureBeforeTiling)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantMatmulActivationQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    QuantBatchMatmulV3CompileInfo compileInfo{};
    compileInfo.npuArch = Ops::Base::DAV_9202;
    fe::PlatFormInfos platformInfo;
    auto rawData = gert::TilingData::CreateCap(sizeof(QMMAQ::QMMAQTilingData));
    ASSERT_NE(rawData, nullptr);
    auto holder = MakeTilingContext(compileInfo, platformInfo, rawData.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
}

TEST(QuantMatmulActivationQuantTilingData, GeluVariantsShareKernelButPreserveActivationMode)
{
    using namespace QuantMatmulActivationQuantArch35TilingKey;
    auto rawData = gert::TilingData::CreateCap(sizeof(QMMAQ::QMMAQTilingData));
    ASSERT_NE(rawData, nullptr);
    QuantBatchMatmulV3CompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto holder = MakeTilingContext(compileInfo, platformInfo, rawData.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ResetQuantBatchMatmulV3InputParams();
    QuantMatmulActivationQuantMXBasicAPITiling tiling(context);
    tiling.inputParams_.batchA = tiling.inputParams_.batchB = tiling.inputParams_.batchC = 1;
    for (bool fullLoad : {false, true}) {
        tiling.isAFullLoad_ = fullLoad;
        tiling.activationType_ = QMMAQ::ActivationAlg::TANH;
        tiling.SetQuantParams(tiling.tilingData_);
        const auto tanhKey = tiling.GetTilingKey();
        EXPECT_EQ(tiling.tilingData_.activationType, QMMAQ::ActivationAlg::TANH);
        EXPECT_EQ(tiling.GetFullLoadMode(), fullLoad ? TPL_A_FULLLOAD : TPL_NO_FULLLOAD);
        tiling.activationType_ = QMMAQ::ActivationAlg::ERF;
        tiling.SetQuantParams(tiling.tilingData_);
        EXPECT_EQ(tiling.GetActivationType(), QMMAQ::ActivationAlg::ERF);
        EXPECT_EQ(tiling.tilingData_.activationType, QMMAQ::ActivationAlg::ERF);
        EXPECT_EQ(tiling.GetEpilogueType(), TPL_EPILOGUE_GELU);
        EXPECT_EQ(tiling.GetTilingKey(), tanhKey);
    }
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantTilingData, Dav9201RejectsEachInsufficientL0Buffer)
{
    auto rawTiling = gert::TilingData::CreateCap(sizeof(QMMAQ::QMMAQTilingData));
    ASSERT_NE(rawTiling, nullptr);
    QuantBatchMatmulV3CompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto holder = MakeTilingContext(compileInfo, platformInfo, rawTiling.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    constexpr uint64_t tileM = 16;
    constexpr uint64_t tileN = 32;
    constexpr uint64_t tileK = 64;
    ResetQuantBatchMatmulV3InputParams();
    QuantMatmulActivationQuantMXBasicAPITiling tiling(context);
    tiling.inputParams_.opName = "QuantMatmulActivationQuant";
    tiling.inputParams_.mSize = tileM;
    tiling.inputParams_.nSize = tileN;
    tiling.inputParams_.kSize = tileK;
    tiling.inputParams_.batchC = 1;
    tiling.inputParams_.aDtype = ge::DT_FLOAT8_E4M3FN;
    tiling.inputParams_.bDtype = ge::DT_FLOAT8_E4M3FN;
    tiling.inputParams_.scaleDtype = ge::DT_FLOAT8_E8M0;
    tiling.inputParams_.isMxPerGroup = true;

    auto& resources = tiling.compileInfo_;
    resources.npuArch = Ops::Base::DAV_9201;
    resources.aicNum = 1;
    resources.aivNum = 1;
    resources.ubSize = kDav9201ExpectedEpilogueUbBytes;
    // FP8 operands use one byte per element and two L0 buffers. The FP32 accumulator uses four bytes per element.
    resources.l0aSize = 2 * tileM * tileK;
    resources.l0bSize = 2 * tileN * tileK;
    resources.l0cSize = tileM * tileN * sizeof(float);
    EXPECT_TRUE(tiling.CalcBasicBlock());
    EXPECT_EQ(tiling.adaptiveWin_.baseM, tileM);
    EXPECT_EQ(tiling.adaptiveWin_.baseN, tileN);
    EXPECT_EQ(tiling.adaptiveWin_.baseK, tileK);

    struct BufferCase {
        const char* name;
        uint64_t QuantBatchMatmulV3CompileInfo::*capacity;
    };
    const BufferCase cases[] = {
        {"L0A", &QuantBatchMatmulV3CompileInfo::l0aSize},
        {"L0B", &QuantBatchMatmulV3CompileInfo::l0bSize},
        {"L0C", &QuantBatchMatmulV3CompileInfo::l0cSize},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.name);
        auto& capacity = resources.*test.capacity;
        --capacity;
        EXPECT_FALSE(tiling.CalcBasicBlock());
        // The shared calculator must still supply a tile for the DAV_9201 guard to reject.
        EXPECT_TRUE(tiling.QuantMatmulActivationQuantMxHelper::CalcBasicBlock());
        EXPECT_EQ(tiling.adaptiveWin_.baseM, tileM);
        EXPECT_EQ(tiling.adaptiveWin_.baseN, tileN);
        EXPECT_EQ(tiling.adaptiveWin_.baseK, tileK);
        ++capacity;
    }
    ResetQuantBatchMatmulV3InputParams();
}

TEST(QuantMatmulActivationQuantBaseBlock, AlignsPackedColumnsAndPairedSwigluBranches)
{
    QuantBatchMatmulV3CompileInfo compileInfo{};
    QuantBatchMatmulInfo input{};
    input.bDtype = ge::DT_FLOAT4_E2M1;
    for (bool transpose : {false, true}) {
        input.transB = transpose;
        std::unique_ptr<BaseBlockCalculator> calculator = std::make_unique<QuantBaseBlockCalculator>(input,
                                                                                                     compileInfo);
        // A 32-byte inner block holds 64 FP4 values. Transposed B aligns N to 32 columns.
        EXPECT_EQ(calculator->GetBaseNAlignSize(32), transpose ? 32U : 64U);
        calculator = std::make_unique<QuantBaseBlockCalculator>(input, compileInfo, 1, true);
        EXPECT_EQ(calculator->GetBaseNAlignSize(32), 128U);
    }
}

TEST(QuantMatmulActivationQuantTailSplit, Dav9201ClearsUnsafeNResplit)
{
    auto rawTiling = gert::TilingData::CreateCap(sizeof(QMMAQ::QMMAQTilingData));
    ASSERT_NE(rawTiling, nullptr);
    QuantBatchMatmulV3CompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto holder = MakeTilingContext(compileInfo, platformInfo, rawTiling.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    QuantMatmulActivationQuantMXBasicAPITiling tiling(context);
    tiling.compileInfo_.npuArch = Ops::Base::DAV_9201;
    tiling.activationType_ = QMMAQ::ActivationAlg::SILU;
    tiling.adaptiveWin_.baseN = 128UL;
    tiling.adaptiveWin_.nTail = 96UL;
    // Four slices of the actual N=224 tail would be 24 columns wide.
    tiling.adaptiveWin_.nTailTile = 4UL;
    tiling.adaptiveWin_.mTailTile = 2UL;

    tiling.CalcTailRoundBasicBlockSplit();

    EXPECT_EQ(tiling.adaptiveWin_.nTailTile, 1UL);
    EXPECT_EQ(tiling.adaptiveWin_.mTailTile, 1UL);
}

TEST(QuantMatmulActivationQuantTilingData, ChecksBaseNAndTailAlignmentAcrossArchitectures)
{
    auto rawTiling = gert::TilingData::CreateCap(sizeof(QMMAQ::QMMAQTilingData));
    ASSERT_NE(rawTiling, nullptr);
    QuantBatchMatmulV3CompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto holder = MakeTilingContext(compileInfo, platformInfo, rawTiling.get());
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    QuantMatmulActivationQuantMXBasicAPITiling tiling(context);
    tiling.inputParams_.opName = "QuantMatmulActivationQuant";

    using QMMAQ::ActivationAlg;
    struct TileCase {
        ActivationAlg activation;
        uint16_t baseN;
        uint16_t nTailTile;
        ge::graphStatus expected;
    };
    const TileCase cases[] = {
        {ActivationAlg::SWIGLU, 32, 1, ge::GRAPH_FAILED},   {ActivationAlg::SWIGLU, 64, 1, ge::GRAPH_FAILED},
        {ActivationAlg::SWIGLU, 128, 1, ge::GRAPH_SUCCESS}, {ActivationAlg::SILU, 32, 1, ge::GRAPH_SUCCESS},
        {ActivationAlg::SIGMOID, 32, 1, ge::GRAPH_SUCCESS}, {ActivationAlg::SIGMOID, 48, 1, ge::GRAPH_FAILED},
        {ActivationAlg::SIGMOID, 64, 2, ge::GRAPH_SUCCESS}, {ActivationAlg::SIGMOID, 96, 1, ge::GRAPH_SUCCESS},
        {ActivationAlg::SIGMOID, 96, 2, ge::GRAPH_FAILED},
    };
    for (const auto arch : {Ops::Base::DAV_3510, Ops::Base::DAV_9201}) {
        SCOPED_TRACE(static_cast<int32_t>(arch));
        tiling.compileInfo_.npuArch = arch;
        EXPECT_EQ(tiling.IsSingleVectorArch(), arch == Ops::Base::DAV_9201);
        for (const auto& test : cases) {
            tiling.tilingData_.activationType = test.activation;
            tiling.tilingData_.baseN = test.baseN;
            tiling.tilingData_.nTailTile = test.nTailTile;
            EXPECT_EQ(tiling.ValidateTilingData(), test.expected)
                << "activation=" << static_cast<int32_t>(test.activation) << ", baseN=" << test.baseN
                << ", nTailTile=" << test.nTailTile;
        }
    }
}

static void SetPlatformResources(fe::PlatFormInfos& platformInfo, const QuantMatmulActivationQuantTilingParam& param)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kDav3510CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    const bool isDav9201 = param.socVersion == "Dav9201";
    const char* arch = isDav9201 ? "9201" : "3510";
    if (isDav9201) {
        socInfos["ai_core_cnt"] = to_string(param.dav9201CubeCores);
        socInfos["cube_core_cnt"] = to_string(param.dav9201CubeCores);
        socInfos["vector_core_cnt"] = to_string(param.vectorCoresOverride != 0 ? param.vectorCoresOverride :
                                                                                 param.dav9201CubeCores);
        aicoreSpec["l0_c_size"] = "262144";
        if (param.ubBytesOverride != 0) {
            aicoreSpec["ub_size"] = to_string(param.ubBytesOverride);
        }
    }

    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> socVersionInfos{{"NpuArch", arch}};
    platformInfo.SetPlatformRes("version", socVersionInfos);
}

static void SetupTilingParse(const string& opType, const QuantMatmulActivationQuantTilingParam& param,
                             fe::PlatFormInfos& platformInfo, QuantBatchMatmulV3CompileInfo& compileInfo)
{
    platformInfo.Init();

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(kDav3510CompileInfo.c_str()), static_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    ASSERT_NE(parsePlatform, nullptr);
    parsePlatform->Init();
    SetPlatformResources(*parsePlatform, param);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

class TestQuantMatmulActivationQuantTiling : public testing::TestWithParam<QuantMatmulActivationQuantTilingParam> {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

static uint64_t GetBatchCount(const gert::Shape& shape)
{
    uint64_t count = 1;
    for (size_t dim = 0; dim + 2 < shape.GetDimNum(); ++dim) {
        count *= static_cast<uint64_t>(shape.GetDim(dim));
    }
    return count;
}

static void CheckBatchDims(const std::array<uint32_t, 4>& dims, const gert::Shape& shape)
{
    const size_t batchRank = shape.GetDimNum() - 2;
    ASSERT_LE(batchRank, 4U);
    const size_t leading = 4U - batchRank;
    for (size_t dim = 0; dim < 4U; ++dim) {
        EXPECT_EQ(dims[dim], dim < leading ? 1 : shape.GetDim(dim - leading));
    }
}

TEST_P(TestQuantMatmulActivationQuantTiling, generalTest)
{
    const auto& param = GetParam();
    SCOPED_TRACE(param.caseName);
    const string opType = "QuantMatmulActivationQuant";

    gert::StorageShape x1Shape;
    x1Shape.MutableOriginShape() = param.x1Shape;
    x1Shape.MutableStorageShape() = param.x1Shape;

    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = param.x2OriginShape;
    if (param.x2IsNz) {
        x2Shape.MutableStorageShape() = param.x2StorageShape;
    } else {
        x2Shape.MutableStorageShape() = param.x2OriginShape;
    }

    gert::StorageShape x1ScaleShape;
    x1ScaleShape.MutableOriginShape() = param.x1ScaleShape;
    x1ScaleShape.MutableStorageShape() = param.x1ScaleShape;

    gert::StorageShape x2ScaleShape;
    x2ScaleShape.MutableOriginShape() = param.x2ScaleShape;
    x2ScaleShape.MutableStorageShape() = param.x2ScaleShape;

    gert::StorageShape biasShape;
    biasShape.MutableOriginShape() = param.biasShape;
    biasShape.MutableStorageShape() = param.biasShape;

    gert::StorageShape x3Shape;
    x3Shape.MutableOriginShape() = param.x3Shape;
    x3Shape.MutableStorageShape() = param.x3Shape;

    gert::StorageShape yShape;
    yShape.MutableOriginShape() = param.yShape;
    yShape.MutableStorageShape() = param.yShape;

    gert::StorageShape yScaleShape;
    yScaleShape.MutableOriginShape() = param.yScaleShape;
    yScaleShape.MutableStorageShape() = param.yScaleShape;

    fe::PlatFormInfos platformInfo;
    QuantBatchMatmulV3CompileInfo compileInfo;
    ASSERT_NO_FATAL_FAILURE(SetupTilingParse(opType, param, platformInfo, compileInfo));
    const bool isDav9201 = param.socVersion == "Dav9201";
    if (isDav9201) {
        ASSERT_EQ(compileInfo.npuArch, Ops::Base::DAV_9201);
        ASSERT_EQ(compileInfo.aicNum, param.dav9201CubeCores);
        ASSERT_EQ(compileInfo.aivNum,
                  param.vectorCoresOverride != 0 ? param.vectorCoresOverride : param.dav9201CubeCores);
        ASSERT_TRUE(compileInfo.supportL12BtBf16);
        if (param.ubBytesOverride != 0) {
            ASSERT_EQ(compileInfo.ubSize, param.ubBytesOverride);
        }
    }

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, param.hasBias ? &biasShape : nullptr,
                                    param.x1ScaleShape.GetDimNum() > 0UL ? &x1ScaleShape : nullptr,
                                    param.x2ScaleShape.GetDimNum() > 0UL ? &x2ScaleShape : nullptr,
                                    param.hasX3 ? &x3Shape : nullptr})
                      .OutputShapes({&yShape, &yScaleShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, param.x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.x2Dtype, param.x2IsNz ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND,
                                   param.x2IsNz ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND)
                      .NodeInputTd(2, param.biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, param.x1ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, param.x2ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, param.x3Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.transposeX1)},
                           {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.transposeX2)},
                           {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groupSize)},
                           {"activation_type", Ops::NN::AnyValue::CreateFrom<string>(param.activationType)},
                           {"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(param.yDtype))},
                           {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>(param.quantMode)},
                           {"round_mode", Ops::NN::AnyValue::CreateFrom<string>(param.roundMode)},
                           {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(param.scaleAlg)},
                           {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(param.dstTypeMax)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    // Faker packs absent inputs; verify IR lookup independently of that packing.
    EXPECT_EQ(tilingContext->GetOptionalInputShape(QuantMatmulActivationQuantTilingConstant::BIAS_INDEX) != nullptr,
              param.hasBias);
    EXPECT_EQ(tilingContext->GetOptionalInputShape(QuantMatmulActivationQuantTilingConstant::X3_INDEX) != nullptr,
              param.hasX3);
    for (const auto& scale :
         {std::make_pair(QuantMatmulActivationQuantTilingConstant::X1_SCALE_INDEX, &param.x1ScaleShape),
          std::make_pair(QuantMatmulActivationQuantTilingConstant::X2_SCALE_INDEX, &param.x2ScaleShape)}) {
        const auto* shape = tilingContext->GetOptionalInputShape(scale.first);
        ASSERT_EQ(shape != nullptr, scale.second->GetDimNum() > 0UL);
        if (shape != nullptr) {
            EXPECT_EQ(shape->GetOriginShape(), *scale.second);
        }
    }
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    SetPlatformResources(*tilingContext->GetPlatformInfo(), param);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr) << "caseName=" << param.caseName;

    if (param.expectResult) {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS) << "caseName=" << param.caseName;
        using namespace QuantMatmulActivationQuantArch35TilingKey;
        const bool withoutBatch = GetBatchCount(param.x1Shape) == 1 && GetBatchCount(param.x2OriginShape) == 1 &&
                                  GetBatchCount(param.yShape) == 1;
        const uint64_t batchMode = withoutBatch ? TPL_WITHOUT_BATCH : TPL_WITH_BATCH;
        auto* rawTiling = tilingContext->GetRawTilingData();
        const auto checkTilingFields = [&param, &compileInfo, isDav9201, tilingContext](const auto& data) {
            EXPECT_EQ(static_cast<int64_t>(data.scaleAlg), param.scaleAlg);
            EXPECT_EQ(data.isBias, param.hasBias ? 1U : 0U);
            const uint64_t tileBytes = static_cast<uint64_t>(data.baseM) * data.baseN * sizeof(float);
            EXPECT_EQ(data.dbL0C, 2U * tileBytes <= compileInfo.l0cSize ? 2U : 1U) << param.caseName;
            EXPECT_EQ(data.m, param.yShape.GetDim(param.yShape.GetDimNum() - 2));
            EXPECT_EQ(data.n,
                      param.x2OriginShape.GetDim(param.x2OriginShape.GetDimNum() - (param.transposeX2 ? 2 : 1)));
            EXPECT_EQ(data.k, param.x1Shape.GetDim(param.x1Shape.GetDimNum() - (param.transposeX1 ? 2 : 1)));
            if (param.activationType == "swiglu") {
                EXPECT_EQ(data.activationType, QMMAQ::ActivationAlg::SWIGLU);
                EXPECT_EQ(data.n % 64U, 0U);
                EXPECT_EQ(data.baseN % 128U, 0U);
                EXPECT_LE(static_cast<uint64_t>(data.baseM) * (data.baseN / 2U), 64UL * 256UL);
                EXPECT_EQ(data.nTailTile, 1U);
                EXPECT_EQ(data.nBaseTailSplitCnt, 1U);
                EXPECT_EQ(data.nTailMain, 0U);
                EXPECT_LE(ops::CeilAlign(static_cast<uint64_t>(data.baseM), 2UL) * data.baseN, 2UL * 64UL * 256UL);
                EXPECT_LE(ops::CeilAlign(static_cast<uint64_t>(data.baseK), 64UL) * data.baseN, 65536UL / 2UL);
            } else if (param.activationType == "sigmoid") {
                EXPECT_EQ(data.activationType, QMMAQ::ActivationAlg::SIGMOID);
                EXPECT_LE(data.baseM, 256U);
                EXPECT_LE(data.baseN, 256U);
            } else if (param.activationType == "silu") {
                EXPECT_EQ(data.activationType, QMMAQ::ActivationAlg::SILU);
            } else {
                EXPECT_EQ(data.activationType,
                          param.activationType == "gelu_erf" ? QMMAQ::ActivationAlg::ERF : QMMAQ::ActivationAlg::TANH);
            }
            EXPECT_EQ(data.windowLen, isDav9201 ? param.expectedDav9201WindowLen : 4U);
            if (isDav9201) {
                EXPECT_GT(tilingContext->GetBlockDim(), 0U);
                EXPECT_LE(tilingContext->GetBlockDim(), param.dav9201CubeCores);
                EXPECT_GT(data.baseM, 0U);
                EXPECT_GT(data.baseN, 0U);
                EXPECT_GT(data.baseK, 0U);
                EXPECT_LE(data.baseM, kDav9201ExpectedMaxTileRows);
                EXPECT_LE(data.baseN, kDav9201ExpectedMaxCubeTileColumns);
                EXPECT_LE(data.baseK, kDav9201ExpectedMaxTileBaseK);
                EXPECT_EQ(data.baseN % 32U, 0U);
                EXPECT_EQ(data.mTailTile, 1U);
                EXPECT_EQ(data.nTailTile, 1U);
                EXPECT_EQ(data.mBaseTailSplitCnt, 1U);
                EXPECT_EQ(data.nBaseTailSplitCnt, 1U);
                EXPECT_EQ(data.mTailMain, 0U);
                EXPECT_EQ(data.nTailMain, 0U);
                if (param.roundMode == "round") {
                    EXPECT_EQ(data.roundMode, QMMAQ::MxQuantRoundMode::ROUND);
                } else if (param.roundMode == "floor") {
                    EXPECT_EQ(data.roundMode, QMMAQ::MxQuantRoundMode::FLOOR);
                } else {
                    ASSERT_EQ(param.roundMode, "rint");
                    EXPECT_EQ(data.roundMode, QMMAQ::MxQuantRoundMode::RINT);
                }
                EXPECT_FLOAT_EQ(data.dstTypeMax, param.dstTypeMax);
            }
        };
        if (withoutBatch) {
            ASSERT_EQ(rawTiling->GetDataSize(), sizeof(QMMAQ::QMMAQWithoutBatchTilingData));
            const auto* data = static_cast<const QMMAQ::QMMAQWithoutBatchTilingData*>(rawTiling->GetData());
            checkTilingFields(*data);
        } else {
            ASSERT_EQ(rawTiling->GetDataSize(), sizeof(QMMAQ::QMMAQTilingData));
            const auto* batchData = static_cast<const QMMAQ::QMMAQTilingData*>(rawTiling->GetData());
            EXPECT_EQ(batchData->batchCount, GetBatchCount(param.yShape));
            CheckBatchDims({batchData->batchA1, batchData->batchA2, batchData->batchA3, batchData->batchA4},
                           param.x1Shape);
            CheckBatchDims({batchData->batchB1, batchData->batchB2, batchData->batchB3, batchData->batchB4},
                           param.x2OriginShape);
            CheckBatchDims({batchData->batchC1, batchData->batchC2, batchData->batchC3, batchData->batchC4},
                           param.yShape);
            checkTilingFields(*batchData);
        }
        const bool isSwiglu = param.activationType == "swiglu";
        const bool isSilu = param.activationType == "silu";
        const uint64_t epilogueType = param.activationType == "sigmoid" ? TPL_EPILOGUE_SIGMOID_MUL :
                                      isSwiglu                          ? TPL_EPILOGUE_SWIGLU :
                                                 (isSilu ? TPL_EPILOGUE_SILU : TPL_EPILOGUE_GELU);
        const uint64_t noFullLoadKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(param.transposeX1),
                                                          static_cast<uint64_t>(param.transposeX2), batchMode,
                                                          TPL_NO_FULLLOAD, epilogueType);
        const uint64_t fullLoadKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(param.transposeX1),
                                                        static_cast<uint64_t>(param.transposeX2), batchMode,
                                                        TPL_A_FULLLOAD, epilogueType);
        const uint64_t actualTilingKey = tilingContext->GetTilingKey();
        EXPECT_TRUE(actualTilingKey == noFullLoadKey || (!isDav9201 && actualTilingKey == fullLoadKey))
            << "caseName=" << param.caseName
            << " activation/transpose/batch kernel dispatch mismatch, tilingKey=" << actualTilingKey;
        if (param.expectTilingKey >= 0) {
            EXPECT_EQ(static_cast<int64_t>(actualTilingKey), param.expectTilingKey)
                << "caseName=" << param.caseName << " tilingKey mismatch, expected=" << param.expectTilingKey
                << " actual=" << actualTilingKey;
        }
    } else {
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED) << "caseName=" << param.caseName;
    }
}

TEST(QuantMatmulActivationQuantTilingCsv, ShouldLoadValidCases)
{
    for (const auto& loadResult : GetParamsLoadResults()) {
        for (const auto& error : loadResult.errors) {
            ADD_FAILURE() << error;
        }
        EXPECT_FALSE(loadResult.params.empty());
        for (const auto& param : loadResult.params) {
            if (!param.expectResult || !param.x2IsNz) {
                continue;
            }
            // Validate the fixture itself; public ACLNN tests cover rejection of invalid NZ storage.
            const auto& logical = param.x2OriginShape;
            const auto& storage = param.x2StorageShape;
            const size_t rank = logical.GetDimNum();
            ASSERT_GE(rank, 2UL) << param.caseName;
            ASSERT_EQ(storage.GetDimNum(), rank + 2) << param.caseName;
            constexpr int64_t nzRowBlock = 16;
            const int64_t nzColumnBlock = param.x2Dtype == ge::DT_FLOAT4_E2M1 ? 64 : 32;
            for (size_t dim = 0; dim + 2 < rank; ++dim) {
                EXPECT_EQ(storage.GetDim(dim), logical.GetDim(dim)) << param.caseName;
            }
            EXPECT_EQ(storage.GetDim(rank - 2), (logical.GetDim(rank - 1) + nzColumnBlock - 1) / nzColumnBlock)
                << param.caseName;
            EXPECT_EQ(storage.GetDim(rank - 1), (logical.GetDim(rank - 2) + nzRowBlock - 1) / nzRowBlock)
                << param.caseName;
            EXPECT_EQ(storage.GetDim(rank), nzRowBlock) << param.caseName;
            EXPECT_EQ(storage.GetDim(rank + 1), nzColumnBlock) << param.caseName;
        }
    }
}

INSTANTIATE_TEST_CASE_P(QuantMatmulActivationQuantTilingCsv, TestQuantMatmulActivationQuantTiling,
                        testing::ValuesIn(GetParams()));
