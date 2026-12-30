/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_situ_glu_group_quant_tiling_hif4.cpp
 * \brief Tiling UT of the hifloat4 quantization path (quant_mode = 1) of SituGluGroupQuant.
 *        The platform info, including the SoC version, is set by the test itself, so the suite
 *        runs on any build SoC (same approach as the arch35 tiling UT).
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "version/metadef_version.h"

#if defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90300000

#include "../../../../../../common/inc/op_host/op_const_def_nn.h"
#include "../../../../op_host/arch92/situ_glu_group_quant_tiling_arch92.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

namespace {
constexpr int64_t QUANT_MODE_HIFLOAT4 = 1;
constexpr int64_t DST_TYPE_HIFLOAT4 = 42;
constexpr int64_t DST_TYPE_E4M3FN = 36;

struct HiF4Case {
    ge::DataType xDtype = ge::DT_BF16;
    ge::DataType yDtype = Ops::NN::DT_HIFLOAT4;
    ge::DataType yScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    vector<int64_t> xDims = {8, 1024};      // 2 * EPR = 1024
    vector<int64_t> yDims = {8, 512};       // EPR = 512
    vector<int64_t> yScaleDims = {8, 8, 1}; // ceil(512 / 64) = 8 groups
    bool hasWeight = false;
    vector<int64_t> weightDims = {8};
    ge::DataType weightDtype = ge::DT_FLOAT;
    bool hasGroupIndex = false;
    vector<int64_t> groupIndexDims = {4};
    float beta = 1.0f;
    float linearBeta = 0.0f;
    bool activateLeft = false;
    int64_t quantMode = QUANT_MODE_HIFLOAT4;
    int64_t dstType = DST_TYPE_HIFLOAT4;
    float dstTypeMax = 0.0f;
    string roundMode = "rint";
    int64_t groupListType = 1;
    string socVersion = "Ascend960DT";
    string npuArch = "9201";
    uint32_t coreNum = 64U;
    uint64_t ubSize = 253952U;
    // expectations (checked when the tiling succeeds)
    int64_t expectedUsedCoreNum = -1;
    int64_t expectedUbLoopPerRow = -1;
    int64_t expectedUbTailPerRow = -1;
    int64_t expectedMaxBasicNumUbDimNeg1 = -1;
    int64_t expectedMaxBasicNumUbDimNeg2 = -1;
    int64_t expectedFrontCoreNum = -1;
};

gert::Shape MakeShape(const vector<int64_t>& dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); i++) {
        shape.SetDim(i, dims[i]);
    }
    return shape;
}

gert::StorageShape MakeStorageShape(const vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    storageShape.MutableOriginShape() = MakeShape(dims);
    storageShape.MutableStorageShape() = MakeShape(dims);
    return storageShape;
}
} // namespace

class SituGluGroupQuantHiF4TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluGroupQuantHiF4TilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SituGluGroupQuantHiF4TilingTest TearDown" << std::endl; }
};

// attrs follow the def registration order: beta, linear_beta, activate_left, axis, quant_mode,
// dst_type, dst_type_max, round_mode, group_list_type
static void ExecuteHiF4TestCase(const HiF4Case& c, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
            "CORE_NUM": 64}
    })";
    const string defaultUbSize = "253952";
    compileInfoString.replace(compileInfoString.find(defaultUbSize), defaultUbSize.size(), std::to_string(c.ubSize));
    const string defaultCoreNum = "\"CORE_NUM\": 64";
    compileInfoString.replace(compileInfoString.find(defaultCoreNum), defaultCoreNum.size(),
                              string("\"CORE_NUM\": ") + std::to_string(c.coreNum));
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersions = {{"Short_SoC_version", c.socVersion}, {"NpuArch", c.npuArch}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::SituGluGroupQuantCompileInfo compileInfo;

    const string opType("SituGluGroupQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext->GetPlatformInfo(), nullptr);
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersions);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xShape = MakeStorageShape(c.xDims);
    gert::StorageShape yShape = MakeStorageShape(c.yDims);
    gert::StorageShape yScaleShape = MakeStorageShape(c.yScaleDims);
    gert::StorageShape weightShape = MakeStorageShape(c.weightDims);
    gert::StorageShape groupIndexShape = MakeStorageShape(c.groupIndexDims);
    // Instantiated inputs only, in IR order: the instance nums map them back to the IR input
    // indices (x = 0, weight = 1, group_index = 2). NodeInputTd appends one input desc per
    // call, so the descs are declared in the same order.
    vector<void*> inputShapes = {&xShape};
    vector<ge::DataType> inputDtypes = {c.xDtype};
    if (c.hasWeight) {
        inputShapes.push_back(&weightShape);
        inputDtypes.push_back(c.weightDtype);
    }
    if (c.hasGroupIndex) {
        inputShapes.push_back(&groupIndexShape);
        inputDtypes.push_back(ge::DT_INT64);
    }
    const vector<uint32_t> inputInstanceNum = {1U, c.hasWeight ? 1U : 0U, c.hasGroupIndex ? 1U : 0U};

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(param, nullptr);
    gert::TilingContextFaker holderBuilder;
    holderBuilder.SetOpType(opType)
        .NodeIoNum(3, 2)
        .IrInstanceNum(inputInstanceNum)
        .InputShapes(inputShapes)
        .OutputShapes({&yShape, &yScaleShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeOutputTd(0, c.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, c.yScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(c.beta)},
                    {"linear_beta", Ops::NN::AnyValue::CreateFrom<float>(c.linearBeta)},
                    {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(c.activateLeft)},
                    {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(c.quantMode)},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.dstType)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(c.dstTypeMax)},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>(c.roundMode)},
                    {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.groupListType)}})
        .TilingData(param.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get()));
    for (size_t i = 0; i < inputDtypes.size(); i++) {
        holderBuilder.NodeInputTd(static_cast<int32_t>(i), inputDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = holderBuilder.Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersions);

    EXPECT_EQ(tilingFunc(tilingContext), status);
    if (status != ge::GRAPH_SUCCESS) {
        return;
    }
    auto* tilingData = tilingContext->GetTilingData<SituGluGroupQuantTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->quantMode, SITU_GLU_QUANT_MODE_HIFLOAT4);
    EXPECT_EQ(tilingData->beta, c.beta);
    EXPECT_EQ(tilingData->linearBeta, c.linearBeta);
    EXPECT_EQ(tilingData->inputDimNeg1, c.xDims.back());
    EXPECT_EQ(tilingData->outputYDimNeg1, c.xDims.back() / 2);
    // the optional inputs are really seen by the tiling
    EXPECT_EQ(tilingData->hasWeight, c.hasWeight ? 1 : 0);
    EXPECT_EQ(tilingData->groupIndexCount, c.hasGroupIndex ? c.groupIndexDims[0] : 0);
    int64_t expectedRows = 1;
    for (size_t i = 0; i + 1 < c.xDims.size(); i++) {
        expectedRows *= c.xDims[i];
    }
    EXPECT_EQ(tilingData->inputDimNeg2, expectedRows);
    if (c.expectedUsedCoreNum >= 0) {
        EXPECT_EQ(tilingData->usedCoreNum, c.expectedUsedCoreNum);
        EXPECT_EQ(tilingContext->GetBlockDim(), static_cast<uint32_t>(c.expectedUsedCoreNum));
    }
    if (c.expectedUbLoopPerRow >= 0) {
        EXPECT_EQ(tilingData->ubLoopPerRow, c.expectedUbLoopPerRow);
    }
    if (c.expectedUbTailPerRow >= 0) {
        EXPECT_EQ(tilingData->ubTailPerRow, c.expectedUbTailPerRow);
    }
    if (c.expectedMaxBasicNumUbDimNeg1 >= 0) {
        EXPECT_EQ(tilingData->maxBasicNumUbDimNeg1, c.expectedMaxBasicNumUbDimNeg1);
    }
    if (c.expectedMaxBasicNumUbDimNeg2 >= 0) {
        EXPECT_EQ(tilingData->maxBasicNumUbDimNeg2, c.expectedMaxBasicNumUbDimNeg2);
    }
    if (c.expectedFrontCoreNum >= 0) {
        EXPECT_EQ(tilingData->frontCoreNum, c.expectedFrontCoreNum);
    }
}

// ---- positive: full-row load (EPR = 512) ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_bf16_basic)
{
    HiF4Case c;
    c.expectedUsedCoreNum = 8;
    c.expectedUbLoopPerRow = 1;
    c.expectedUbTailPerRow = 512;
    c.expectedMaxBasicNumUbDimNeg1 = 1;
    ExecuteHiF4TestCase(c);
}

// ---- positive: ascend960pr (dav_9202) also serves the hifloat4 path ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_bf16_soc_ascend960pr)
{
    HiF4Case c;
    c.socVersion = "Ascend960PR";
    c.npuArch = "9202";
    c.expectedUsedCoreNum = 8;
    c.expectedUbLoopPerRow = 1;
    c.expectedUbTailPerRow = 512;
    c.expectedMaxBasicNumUbDimNeg1 = 1;
    ExecuteHiF4TestCase(c);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_fp16)
{
    HiF4Case c;
    c.xDtype = ge::DT_FLOAT16;
    c.expectedUsedCoreNum = 8;
    c.expectedUbLoopPerRow = 1;
    ExecuteHiF4TestCase(c);
}

// ---- positive: weight, group_index, activate_left and linear_beta all engaged ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_weight_group_index_linear_beta)
{
    HiF4Case c;
    c.hasWeight = true;
    c.hasGroupIndex = true;
    c.linearBeta = 2.0f;
    c.activateLeft = true;
    c.beta = 1.5f;
    c.expectedUsedCoreNum = 8;
    ExecuteHiF4TestCase(c);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_weight_only)
{
    HiF4Case c;
    c.hasWeight = true;
    c.expectedUsedCoreNum = 8;
    ExecuteHiF4TestCase(c);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_group_index_only)
{
    HiF4Case c;
    c.hasGroupIndex = true;
    c.expectedUsedCoreNum = 8;
    ExecuteHiF4TestCase(c);
}

// ---- positive: EPR exceeds what one UB load holds, so the row is split into column chunks ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_row_split_by_ub)
{
    HiF4Case c;
    c.xDims = {8, 32768}; // EPR = 16384 = 32 basic blocks of 512
    c.yDims = {8, 16384};
    c.yScaleDims = {8, 256, 1}; // ceil(16384 / 64) = 256
    c.expectedUsedCoreNum = 8;
    c.expectedUbLoopPerRow = 2;
    c.expectedUbTailPerRow = 2560; // 16384 - 27 * 512
    c.expectedMaxBasicNumUbDimNeg1 = 27;
    c.expectedMaxBasicNumUbDimNeg2 = 1;
    ExecuteHiF4TestCase(c);
}

// ---- positive: rank 2 and rank 7 inputs ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_rank7)
{
    HiF4Case c;
    c.xDims = {2, 2, 2, 2, 2, 2, 1024};
    c.yDims = {2, 2, 2, 2, 2, 2, 512};
    c.yScaleDims = {2, 2, 2, 2, 2, 2, 8, 1};
    c.expectedUsedCoreNum = 64;
    c.expectedFrontCoreNum = 0; // 64 rows on 64 cores
    ExecuteHiF4TestCase(c);
}

// ---- positive: more rows than cores ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_rows_more_than_cores)
{
    HiF4Case c;
    c.xDims = {100, 1024};
    c.yDims = {100, 512};
    c.yScaleDims = {100, 8, 1};
    c.expectedUsedCoreNum = 64;
    c.expectedFrontCoreNum = 36; // 36 cores get 2 rows, the other 28 get 1
    ExecuteHiF4TestCase(c);
}

// ---- positive: zero rows still yields a launchable blockDim ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_zero_rows)
{
    HiF4Case c;
    c.xDims = {0, 1024};
    c.yDims = {0, 512};
    c.yScaleDims = {0, 8, 1};
    c.expectedUsedCoreNum = 1;
    ExecuteHiF4TestCase(c);
}

// ---- positive: dst_type_max and round_mode have no effect on the hifloat4 path ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_dst_type_max_and_round_mode_not_effective)
{
    HiF4Case c;
    c.dstTypeMax = -1.0f;
    c.roundMode = "floor";
    c.expectedUsedCoreNum = 8;
    ExecuteHiF4TestCase(c);
}

// ---- negative: an A5 chip does not serve the hifloat4 path ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_soc_not_a6)
{
    HiF4Case c;
    c.socVersion = "Ascend950";
    c.npuArch = "3510";
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: last dim of x ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_last_dim_not_multiple_of_128)
{
    HiF4Case c;
    c.xDims = {8, 960};
    c.yDims = {8, 480};
    c.yScaleDims = {8, 8, 1}; // ceil(480 / 64) = 8
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: rank of x ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_rank1)
{
    HiF4Case c;
    c.xDims = {1024};
    c.yDims = {512};
    c.yScaleDims = {8, 1};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_rank8)
{
    HiF4Case c;
    c.xDims = {2, 2, 2, 2, 2, 2, 2, 1024};
    c.yDims = {2, 2, 2, 2, 2, 2, 2, 512};
    c.yScaleDims = {2, 2, 2, 2, 2, 2, 2, 8, 1};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: output dtypes ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_y_dtype_not_hifloat4)
{
    HiF4Case c;
    c.yDtype = ge::DT_FLOAT8_E4M3FN;
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_scale_dtype_not_hifloat4_scale)
{
    HiF4Case c;
    c.yScaleDtype = ge::DT_FLOAT8_E8M0;
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: output shapes ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_y_shape)
{
    HiF4Case c;
    c.yDims = {8, 256};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_scale_shape)
{
    HiF4Case c;
    c.yScaleDims = {8, 8, 2};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: group_index ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_group_index_rank2)
{
    HiF4Case c;
    c.hasGroupIndex = true;
    c.groupIndexDims = {2, 2};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_group_index_too_long)
{
    HiF4Case c;
    c.hasGroupIndex = true;
    c.groupIndexDims = {513};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_group_index_empty)
{
    HiF4Case c;
    c.hasGroupIndex = true;
    c.groupIndexDims = {0};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: weight element count must equal the row count ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_weight_numel_mismatch)
{
    HiF4Case c;
    c.hasWeight = true;
    c.weightDims = {7};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: weight must be float32 ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_weight_dtype_not_float32)
{
    HiF4Case c;
    c.hasWeight = true;
    c.weightDtype = ge::DT_BF16;
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: the hifloat4 path supports count mode (group_list_type = 1) only ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_group_list_type_cumsum)
{
    HiF4Case c;
    c.groupListType = 0;
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: dst_type must be 42 when quant_mode = 1 ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_dst_type_not_hifloat4)
{
    HiF4Case c;
    c.dstType = DST_TYPE_E4M3FN;
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

// ---- negative: quant_mode out of range (rejected by the shared ParseAttrs) ----
TEST_F(SituGluGroupQuantHiF4TilingTest, test_hif4_tiling_error_quant_mode_out_of_range)
{
    HiF4Case c;
    c.quantMode = 2;
    c.dstType = DST_TYPE_E4M3FN;
    c.yDtype = ge::DT_FLOAT8_E4M3FN;
    c.yScaleDtype = ge::DT_FLOAT8_E8M0;
    c.yScaleDims = {8, 8, 2};
    ExecuteHiF4TestCase(c, ge::GRAPH_FAILED);
}

#else

// The hifloat4 path does not exist below CANN 9.3.0 (see the version guards in the op sources).
TEST(SituGluGroupQuantHiF4TilingBelow93Test, test_hif4_tiling_disabled_below_cann_9_3_0)
{
    GTEST_SKIP() << "hifloat4 path requires CANN >= 9.3.0";
}

#endif // defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90300000
