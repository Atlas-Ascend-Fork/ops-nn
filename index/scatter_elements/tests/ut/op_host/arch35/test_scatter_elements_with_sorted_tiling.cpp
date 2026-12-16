/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../../scatter_elements_v2/op_host/arch35/scatter_elements_v2_base_tiling.h"

namespace {
constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16777216;

struct WithSortedTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    uint32_t localMemorySize = 0;
    uint64_t indicesTotalNum = 0;
    uint64_t keySize = 0;
    uint64_t permSize = 0;
    int32_t countMode = -1;
    int32_t shapeMode = -1;
    uint64_t wsSrcPosOff = 0;
    uint64_t copyDataElements = 0;
};

void RunWithSortedTilingCase(ge::DataType inputDtype, ge::DataType indicesDtype, gert::StorageShape& inputShape,
                             gert::StorageShape& indicesShape, int64_t axis, const std::string& reduction,
                             int32_t deterministic, WithSortedTilingResult& result,
                             gert::StorageShape* updates = nullptr, size_t tilingCapacity = 4096,
                             int64_t coreCount = -1, const char* arch = "3510")
{
    const std::string opType("ScatterElements");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> npuArch = {{"NpuArch", arch}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ScatterElementsV2CompileInfoArch35 compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", npuArch);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    if (coreCount >= 0) {
        compileInfo.totalCoreNum = coreCount;
    }
    auto tilingData = gert::TilingData::CreateCap(tilingCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(tilingData, nullptr);
    gert::StorageShape updatesShape = updates == nullptr ? indicesShape : *updates;
    gert::StorageShape outputShape = inputShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(deterministic)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto tilingContext = holder.GetContext<gert::TilingContext>();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", npuArch);

    result.status = tilingFunc(tilingContext);
    if (result.status != ge::GRAPH_SUCCESS) {
        return;
    }
    result.tilingKey = tilingContext->GetTilingKey();
    result.blockDim = tilingContext->GetBlockDim();
    result.workspaceSize = *tilingContext->GetWorkspaceSizes(0);
    result.localMemorySize = tilingContext->GetDynUBufSize();

    auto raw = tilingContext->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_NE(raw->GetData(), nullptr);
    const auto* p64 = reinterpret_cast<const int64_t*>(raw->GetData());
    const auto* p32 = reinterpret_cast<const uint32_t*>(raw->GetData());
    if (result.tilingKey == 4000000) {
        ASSERT_EQ(raw->GetDataSize(), sizeof(uint64_t));
        result.copyDataElements = static_cast<uint64_t>(p64[0]) / ge::GetSizeByDataType(inputDtype);
        return;
    }
    if (result.tilingKey / 1000000 == 3) {
        ASSERT_EQ(raw->GetDataSize(), 128U);
        result.copyDataElements = static_cast<uint64_t>(p64[15]) / ge::GetSizeByDataType(inputDtype);
        return;
    }
    if (result.tilingKey / 1000000 == 5) {
        ASSERT_EQ(raw->GetDataSize(), 40U);
        result.copyDataElements = p32[1];
        return;
    }
    ASSERT_GE(raw->GetDataSize(), 47 * sizeof(int64_t));
    result.copyDataElements = static_cast<uint64_t>(p64[23]);
    result.indicesTotalNum = static_cast<uint64_t>(p64[35]);
    result.keySize = static_cast<uint64_t>(p64[36]);
    result.permSize = static_cast<uint64_t>(p64[37]);
    result.countMode = static_cast<int32_t>(p32[76]);
    result.shapeMode = static_cast<int32_t>(p32[77]);
    result.wsSrcPosOff = static_cast<uint64_t>(p64[46]);
}
} // namespace

TEST(ScatterElementsWithSortedTiling, DeterministicAddUsesSortedRoute)
{
    gert::StorageShape dataShape = {{130000}, {130000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000100UL);
    EXPECT_GT(result.blockDim, 1U);
    EXPECT_GT(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
    EXPECT_EQ(result.indicesTotalNum, 100000UL);
    EXPECT_EQ(result.keySize, 4UL);
    EXPECT_EQ(result.permSize, 4UL);
    EXPECT_EQ(result.shapeMode, 1);
    EXPECT_GT(result.wsSrcPosOff, 0UL);
}

TEST(ScatterElementsWithSortedTiling, Int64IndicesUseSortedRoute)
{
    gert::StorageShape dataShape = {{130000}, {130000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT16, ge::DT_INT64, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2001101UL);
}

TEST(ScatterElementsWithSortedTiling, LargeCountUses64BitPermutation)
{
    constexpr int64_t largeCount = (1LL << 30) + 1;
    gert::StorageShape dataShape = {{largeCount}, {largeCount}};
    gert::StorageShape indicesShape = {{largeCount}, {largeCount}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.countMode, 1);
    EXPECT_EQ(result.permSize, 8UL);
}

TEST(ScatterElementsWithSortedTiling, DeterministicNoneUsesSortedRoute)
{
    gert::StorageShape dataShape = {{100000}, {100000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_UINT8, ge::DT_INT32, dataShape, indicesShape, 0, "none", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000001UL);
    EXPECT_EQ(result.shapeMode, 0);
    EXPECT_EQ(result.wsSrcPosOff, 0UL);
}

TEST(ScatterElementsWithSortedTiling, NonDominantScatterAxisKeepsOriginalRoute)
{
    gert::StorageShape dataShape = {{64, 64}, {64, 64}};
    gert::StorageShape indicesShape = {{64, 64}, {64, 64}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1000100UL);
    EXPECT_EQ(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, WellParallelizedFloatRouteKeepsOriginalRoute)
{
    // The shared tiler keeps at least eight INT32 indices along the outer axis per core.
    // An outer axis of 256 can use half of the 64 available cores.
    gert::StorageShape dataShape = {{256, 12800}, {256, 12800}};
    gert::StorageShape indicesShape = {{256, 12800}, {256, 12800}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 1, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1000100UL);
    EXPECT_EQ(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, MultiDimensionalInt32KeepsOriginalRoute)
{
    gert::StorageShape dataShape = {{1, 100000}, {1, 100000}};
    gert::StorageShape indicesShape = {{1, 100000}, {1, 100000}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_INT32, ge::DT_INT32, dataShape, indicesShape, 1, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1000103UL);
    EXPECT_EQ(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, EqualIndexAndAxisParallelismKeepsOriginalRoute)
{
    gert::StorageShape dataShape = {{1024}, {1024}};
    gert::StorageShape indicesShape = {{1024}, {1024}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1000100UL);
    EXPECT_EQ(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, FloatNoneUsesSortedRoute)
{
    gert::StorageShape dataShape = {{100000}, {100000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "none", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000004UL);
    EXPECT_GT(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, Float16AndBfloat16NoneUseSortedRoute)
{
    gert::StorageShape dataShape = {{100000}, {100000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult float16Result;
    RunWithSortedTilingCase(ge::DT_FLOAT16, ge::DT_INT64, dataShape, indicesShape, 0, "none", 1, float16Result);
    EXPECT_EQ(float16Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(float16Result.tilingKey, 2001002UL);
    EXPECT_GT(float16Result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);

    WithSortedTilingResult bfloat16Result;
    RunWithSortedTilingCase(ge::DT_BF16, ge::DT_INT32, dataShape, indicesShape, 0, "none", 1, bfloat16Result);
    EXPECT_EQ(bfloat16Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(bfloat16Result.tilingKey, 2000002UL);
    EXPECT_GT(bfloat16Result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, SingleCoreSortKeepsOneCaller)
{
    gert::StorageShape dataShape = {{65536}, {65536}};
    gert::StorageShape indicesShape = {{2048}, {2048}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000100UL);
    EXPECT_GT(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
    EXPECT_EQ(result.blockDim, 1U);
}

TEST(ScatterElementsWithSortedTiling, EightDimensionalUint8UsesSortedRoute)
{
    gert::StorageShape dataShape = {{1, 1, 1, 1, 1, 1, 1, 16384}, {1, 1, 1, 1, 1, 1, 1, 16384}};
    gert::StorageShape indicesShape = {{1, 1, 1, 1, 1, 1, 1, 8192}, {1, 1, 1, 1, 1, 1, 1, 8192}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_UINT8, ge::DT_INT32, dataShape, indicesShape, 7, "none", 1, result);

    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 2000001UL);
    EXPECT_GT(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
}

TEST(ScatterElementsWithSortedTiling, UnsupportedModesKeepOriginalRoute)
{
    gert::StorageShape dataShape = {{130000}, {130000}};
    gert::StorageShape indicesShape = {{100000}, {100000}};
    WithSortedTilingResult nonDeterm;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 0, nonDeterm);
    EXPECT_EQ(nonDeterm.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(nonDeterm.tilingKey, 1000100UL);

    WithSortedTilingResult mul;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "mul", 1, mul);
    EXPECT_EQ(mul.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(mul.tilingKey, 1000200UL);
}

TEST(ScatterElementsWithSortedTiling, SmallUpdateCopiesFullData)
{
    gert::StorageShape dataShape = {{65536}, {65536}};
    gert::StorageShape indicesShape = {{7}, {7}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT64, dataShape, indicesShape, 0, "none", 0, result);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 3001004UL);
    EXPECT_EQ(result.copyDataElements, 65536UL);
    EXPECT_GT(result.blockDim, 1U);
    EXPECT_GE(result.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
    EXPECT_GE(result.localMemorySize, 16U * 1024);
}

TEST(ScatterElementsWithSortedTiling, LargeDataWithSmallUpdateUsesWideOffset)
{
    constexpr int64_t dataElements = (1LL << 32) + 7;
    gert::StorageShape dataShape = {{dataElements}, {dataElements}};
    gert::StorageShape indicesShape = {{7}, {7}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "none", 0, result);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1010004UL);
    EXPECT_EQ(result.copyDataElements, dataElements);
}

TEST(ScatterElementsWithSortedTiling, EmptyDeterministicUpdateStillCopiesData)
{
    gert::StorageShape dataShape = {{32}, {32}};
    gert::StorageShape indicesShape = {{0}, {0}};
    WithSortedTilingResult result;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 4000000UL);
    EXPECT_EQ(result.copyDataElements, 32UL);
    EXPECT_EQ(result.localMemorySize, 16U * 1024);
    EXPECT_EQ(result.workspaceSize, 0U);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(ScatterElementsWithSortedTiling, RejectsMismatchedRanks)
{
    gert::StorageShape dataShape = {{2, 4}, {2, 4}};
    gert::StorageShape indicesShape = {{2}, {2}};
    WithSortedTilingResult result;
    auto& errors = ErrorManager::GetInstance();
    (void)errors.GetRawErrorMessages();
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "none", 0, result);

    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0013");
    EXPECT_EQ(reports[0].args_map.at("incorrect_dims"), "2, 1, 1");
}

TEST(ScatterElementsWithSortedTiling, RejectsIndicesLargerThanUpdates)
{
    gert::StorageShape dataShape = {{2, 4}, {2, 4}};
    gert::StorageShape indicesShape = {{2, 3}, {2, 3}};
    gert::StorageShape updatesShape = {{2, 2}, {2, 2}};
    WithSortedTilingResult result;
    auto& errors = ErrorManager::GetInstance();
    (void)errors.GetRawErrorMessages();
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 1, "none", 0, result, &updatesShape);

    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0010");
    EXPECT_EQ(reports[0].args_map.at("param_names"), "indices, updates");
    EXPECT_EQ(reports[0].args_map.at("reason"), "indices must not exceed updates at dimension 1");
}

TEST(ScatterElementsWithSortedTiling, RejectsShortCopyOnlyTilingBuffer)
{
    gert::StorageShape dataShape = {{32}, {32}};
    gert::StorageShape indicesShape = {{0}, {0}};
    WithSortedTilingResult result;
    constexpr size_t shortCapacity = sizeof(uint64_t) - 1;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "add", 1, result, nullptr,
                            shortCapacity);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST(ScatterElementsWithSortedTiling, Large1dNoneUsesBucketRoute)
{
    struct Case {
        ge::DataType dtype;
        ge::DataType indexType;
        int64_t dataLen;
        int64_t indexLen;
        uint64_t expectedKey;
    };
    const Case cases[] = {
        {ge::DT_BF16, ge::DT_INT64, 12966987, 12966987, 5001002UL},
        {ge::DT_FLOAT16, ge::DT_INT64, 12966987, 12966987, 5001002UL},
        {ge::DT_INT16, ge::DT_INT64, 12966987, 12966987, 5001002UL},
        {ge::DT_BF16, ge::DT_INT32, 12966987, 12966987, 5000002UL},
        {ge::DT_FLOAT16, ge::DT_INT32, 12966987, 12966987, 5000002UL},
        {ge::DT_INT16, ge::DT_INT32, 12966987, 12966987, 5000002UL},
        {ge::DT_INT8, ge::DT_INT32, 74484498, 74484492, 5000001UL},
        {ge::DT_UINT8, ge::DT_INT32, 27415282, 27415279, 5000001UL},
    };
    for (const auto& c : cases) {
        gert::StorageShape dataShape = {{c.dataLen}, {c.dataLen}};
        gert::StorageShape indicesShape = {{c.indexLen}, {c.indexLen}};
        WithSortedTilingResult result;
        RunWithSortedTilingCase(c.dtype, c.indexType, dataShape, indicesShape, 0, "none", 0, result);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, c.expectedKey);
        EXPECT_EQ(result.copyDataElements, static_cast<uint64_t>(c.dataLen));
        EXPECT_EQ(result.workspaceSize, 48U << 20);
        EXPECT_EQ(result.blockDim, 64U);
        EXPECT_GE(result.localMemorySize, 16U * 1024);
    }
}

TEST(ScatterElementsWithSortedTiling, BucketRouteOnOtherRegbaseArchitectures)
{
    gert::StorageShape data = {{12966988}, {12966988}};
    gert::StorageShape indices = {{12966987}, {12966987}};
    for (const char* arch : {"9201", "9202"}) {
        SCOPED_TRACE(arch);
        WithSortedTilingResult result;
        RunWithSortedTilingCase(ge::DT_BF16, ge::DT_INT64, data, indices, 0, "none", 0, result, nullptr, 4096, 56,
                                arch);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, 5001002U);
        EXPECT_EQ(result.copyDataElements, 12966988U);
        EXPECT_EQ(result.workspaceSize, 48U << 20);
    }
}

TEST(ScatterElementsWithSortedTiling, RegisteredBucketTilingLayoutsDoNotConflictWithCopyOnly)
{
    auto copyOnly = optiling::CTilingDataClassFactory::GetInstance().CreateTilingDataInstance(
        "ScatterElements_4000000");
    ASSERT_NE(copyOnly, nullptr);
    EXPECT_STREQ(copyOnly->GetTilingClassName(), "ScatterElementsCopyTilingData");

    for (const char* name : {"ScatterElements_5000001", "ScatterElements_5000002", "ScatterElements_5001002",
                             "ScatterElements_5000004", "ScatterElements_5001004"}) {
        auto bucket = optiling::CTilingDataClassFactory::GetInstance().CreateTilingDataInstance(name);
        ASSERT_NE(bucket, nullptr) << name;
        EXPECT_STREQ(bucket->GetTilingClassName(), "ScatterElementsV2BucketTilingData");
        EXPECT_EQ(bucket->GetDataSize(), 40U);
    }
}

TEST(ScatterElementsWithSortedTiling, Fp32BucketCase10CopiesTheFullDestination)
{
    // #10's updates have an unused tail; V1 copies dataLen elements, not indexLen or updatesLen.
    gert::StorageShape data({18821439}, {18821439});
    gert::StorageShape indices({18821432}, {18821432});
    gert::StorageShape updates({18821440}, {18821440});
    for (const auto idxType : {ge::DT_INT32, ge::DT_INT64}) {
        SCOPED_TRACE(testing::Message() << "index type " << idxType);
        WithSortedTilingResult r;
        ASSERT_NO_FATAL_FAILURE(
            RunWithSortedTilingCase(ge::DT_FLOAT, idxType, data, indices, 0, "none", 0, r, &updates));
        ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(r.tilingKey, idxType == ge::DT_INT32 ? 5000004U : 5001004U);
        EXPECT_EQ(r.copyDataElements, 18821439U);
        EXPECT_EQ(r.workspaceSize, 48U << 20);
    }
}

TEST(ScatterElementsWithSortedTiling, Int32ValuesDoNotUseTheFp32Bucket)
{
    gert::StorageShape data({18821439}, {18821439});
    gert::StorageShape indices({18821432}, {18821432});
    for (const auto idxType : {ge::DT_INT32, ge::DT_INT64}) {
        SCOPED_TRACE(testing::Message() << "index type " << idxType);
        WithSortedTilingResult r;
        RunWithSortedTilingCase(ge::DT_INT32, idxType, data, indices, 0, "none", 0, r);
        ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(r.tilingKey, idxType == ge::DT_INT32 ? 1000004U : 1001004U);
        EXPECT_EQ(r.workspaceSize, ASCENDC_TOOLS_WORKSPACE);
    }
}

TEST(ScatterElementsWithSortedTiling, reports_invalid_data_dtype_and_platform_core_count)
{
    gert::StorageShape dataShape = {{4, 4}, {4, 4}};
    gert::StorageShape indicesShape = {{2, 4}, {2, 4}};
    auto& manager = ErrorManager::GetInstance();
    WithSortedTilingResult dtypeResult;
    (void)manager.GetRawErrorMessages();
    RunWithSortedTilingCase(ge::DT_UNDEFINED, ge::DT_INT32, dataShape, indicesShape, 0, "none", 0, dtypeResult);
    EXPECT_EQ(dtypeResult.status, ge::GRAPH_FAILED);
    auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.front().error_id, "EZ0020");

    WithSortedTilingResult coreResult;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, dataShape, indicesShape, 0, "none", 0, coreResult, nullptr,
                            4096, 0);
    EXPECT_EQ(coreResult.status, ge::GRAPH_FAILED);
    reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.front().error_id, "EZ9999");
    EXPECT_NE(reports.front().error_message.find("positive AIV core count"), std::string::npos);
}
