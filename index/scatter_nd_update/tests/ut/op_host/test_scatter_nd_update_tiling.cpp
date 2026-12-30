/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_nd_update_tiling.cpp
 * \brief ScatterNdUpdate Kirin arch22 tiling UT.
 *
 * The root tiling UT directory is collected for every SoC build of the operator. On arch35 builds the
 * operator dispatches to the arch35 implementation (tiling key 100/200), so the arch22 assertions are
 * skipped after a lightweight probe instead of failing on arch35 behaviour.
 */

#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "any_value.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_context_faker.h"

using namespace ge;
using namespace std;

namespace {

using KirinPlatform = std::pair<const char*, const char*>;

const std::vector<KirinPlatform>& KirinPlatformList()
{
    static const std::vector<KirinPlatform> platforms = {{"KirinX90", "3003"}, {"Kirin9030", "3113"}};
    return platforms;
}

struct ScatterTestCompileInfo {
    // Layout compatible with both arch22 (uint32 vectorCoreNum + uint64 ubSize) and
    // arch35 (int64 core_num + int64 ub_size + bool is_950) compile-info structures.
    int64_t coreNum = 40;
    int64_t ubSize = 196608;
    int64_t is950 = 0;
};

// ScatterNdUpdateArch22TilingData layout: scatter(13) + linear(21) + hp(11) + view(3) + local(1) uint64_t fields.
constexpr size_t kScatterTilingOffset = 0;
constexpr size_t kLinearIndexTilingOffset = kScatterTilingOffset + 13 * sizeof(uint64_t);
constexpr size_t kHpTilingOffset = kLinearIndexTilingOffset + 21 * sizeof(uint64_t);
constexpr size_t kViewTilingOffset = kHpTilingOffset + 11 * sizeof(uint64_t);
constexpr size_t kLocalIndexModeOffset = kViewTilingOffset + 3 * sizeof(uint64_t);
constexpr size_t kScatterTilingDataBytes = kLocalIndexModeOffset + sizeof(uint64_t);

struct ScatterArch22Layout {
    uint64_t scatterLength;
    uint64_t tailRow;
    uint64_t frontRow;
    uint64_t frontNum;
    uint64_t tailNum;
    uint64_t ubLengthForUpdates;
    uint64_t scatterAlignLength;
    uint64_t formDim;
    uint64_t copyRow;
    uint64_t scatterTileNum;
    uint64_t scatterTileLength;
    uint64_t scatterTileTail;
    uint64_t scatterTileAlignLength;

    uint64_t coreNum;
    uint64_t ubSize;
    uint64_t indexDim;
    uint64_t blockLength;
    uint64_t blockNum;
    uint64_t blockRemainLength;
    uint64_t tailBlockNum;
    uint64_t frontBlockNum;
    uint64_t frontCoreNum;
    uint64_t tailCoreNum;
    uint64_t sortWorkspace;
    uint64_t indicesMask[8];
    uint64_t isInt64Indices;
    uint64_t needLargeIndexKernel;

    uint64_t isViewStride0;
    uint64_t varStride0Elements;
    uint64_t firstDimStrideRows;

    uint64_t hpCoreNum;
    uint64_t hpFrontIndexNum;
    uint64_t hpTailIndexNum;
    uint64_t hpFrontCoreNum;
    uint64_t hpTailCoreNum;
    uint64_t hpIndexTileLength;
    uint64_t hpScatterTileLength;
    uint64_t hpScatterTileNum;
    uint64_t hpScatterTileTail;
    uint64_t hpRowBytesAligned;
    uint64_t hpRowsPerBatch;

    uint64_t localIndexMode;
};

struct ScatterTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    uint32_t scheduleMode = 0;
    size_t workspaceSize = 0;
    size_t tilingDataSize = 0;
    ScatterArch22Layout data{};
};

struct ScatterTilingSpec {
    std::vector<int64_t> varShape;
    ge::DataType varDtype = ge::DT_FLOAT;
    std::vector<int64_t> indicesShape;
    ge::DataType indicesDtype = ge::DT_INT32;
    std::vector<int64_t> updatesShape;
    ge::DataType updatesDtype = ge::DT_FLOAT;
    std::vector<int64_t> varStorageShape;
    std::vector<int64_t> varStride;
    bool provideCompileInfo = true;
    std::string soc = "KirinX90";
    std::string arch = "3003";
};

void AppendShape(gert::Shape& shape, const std::vector<int64_t>& dims)
{
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
}

void AppendStorageShape(gert::StorageShape& shape, const std::vector<int64_t>& dims)
{
    AppendShape(shape.MutableOriginShape(), dims);
    AppendShape(shape.MutableStorageShape(), dims);
}

ScatterTilingSpec MakeBasicSpec()
{
    ScatterTilingSpec spec;
    spec.varShape = {4, 8};
    spec.indicesShape = {3, 1};
    spec.updatesShape = {3, 8};
    return spec;
}

ScatterTilingResult RunScatterTiling(const ScatterTilingSpec& spec, bool withStrideView = false)
{
    ScatterTilingResult result;
    const std::string opType = "ScatterNdUpdate";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return result;
    }

    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40, "cube_core_cnt": 40, "vector_core_cnt": 40}
    })";
    std::map<string, string> socInfos;
    std::map<string, string> aicoreSpec;
    std::map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platform;
    if (!platform.Init()) {
        return result;
    }
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<string, string> version = {{"Short_SoC_version", spec.soc}, {"NpuArch", spec.arch}};
    platform.SetPlatformRes("version", version);

    ScatterTestCompileInfo compileInfo{};

    gert::StorageShape varShape;
    AppendStorageShape(varShape, spec.varShape);
    if (!spec.varStorageShape.empty()) {
        AppendShape(varShape.MutableStorageShape(), spec.varStorageShape);
    }
    gert::StorageShape indicesShape;
    AppendStorageShape(indicesShape, spec.indicesShape);
    gert::StorageShape updatesShape;
    AppendStorageShape(updatesShape, spec.updatesShape);

    gert::StorageFormat format{ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()};
    gert::TensorV2 varTensor(varShape, format, gert::TensorPlacement::kOnHost, spec.varDtype, nullptr, nullptr);
    gert::TensorV2 indicesTensor(indicesShape, format, gert::TensorPlacement::kOnHost, spec.indicesDtype, nullptr,
                                 nullptr);
    gert::TensorV2 updatesTensor(updatesShape, format, gert::TensorPlacement::kOnHost, spec.updatesDtype, nullptr,
                                 nullptr);
    if (withStrideView) {
        gert::Stride stride;
        stride.SetDimNum(spec.varStride.size());
        for (size_t i = 0; i < spec.varStride.size(); ++i) {
            stride.SetStride(i, spec.varStride[i]);
        }
        varTensor.MutableStride() = stride;
    }

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (rawTilingData == nullptr || workspace == nullptr) {
        return result;
    }

    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1}, {1})
        .InputShapes({&varShape, &indicesShape, &updatesShape})
        .InputTensors({&varTensor, &indicesTensor, &updatesTensor})
        .OutputShapes({&varShape})
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, spec.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, spec.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, spec.updatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, spec.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
        .TilingData(rawTilingData.get())
        .Workspace(workspace);
    faker.CompileInfo(&compileInfo);
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    if (!spec.provideCompileInfo) {
        const auto* nodeInfo = context->GetComputeNodeInfo();
        if (nodeInfo == nullptr) {
            return result;
        }
        const size_t compileInfoIndex = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum();
        holder.GetContext<gert::KernelContext>()->MutableInput(compileInfoIndex)->Set(nullptr, nullptr);
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", version);

    result.status = opImpl->tiling(context);
    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    result.scheduleMode = context->GetScheduleMode();
    auto* ws = context->GetWorkspaceSizes(1);
    result.workspaceSize = ws == nullptr ? 0 : ws[0];

    auto* rawData = context->GetRawTilingData();
    if (result.status == ge::GRAPH_SUCCESS && rawData != nullptr && rawData->GetData() != nullptr) {
        result.tilingDataSize = rawData->GetDataSize();
        const uint8_t* base = reinterpret_cast<const uint8_t*>(rawData->GetData());
        auto readWord = [&](size_t offset) -> uint64_t {
            uint64_t value = 0;
            if (offset + sizeof(uint64_t) <= result.tilingDataSize) {
                std::memcpy(&value, base + offset, sizeof(uint64_t));
            }
            return value;
        };
        const size_t scatterOff = kScatterTilingOffset;
        const size_t linearOff = kLinearIndexTilingOffset;
        const size_t viewOff = kViewTilingOffset;
        const size_t hpOff = kHpTilingOffset;
        result.data.scatterLength = readWord(scatterOff + 0 * 8);
        result.data.tailRow = readWord(scatterOff + 1 * 8);
        result.data.frontRow = readWord(scatterOff + 2 * 8);
        result.data.frontNum = readWord(scatterOff + 3 * 8);
        result.data.tailNum = readWord(scatterOff + 4 * 8);
        result.data.ubLengthForUpdates = readWord(scatterOff + 5 * 8);
        result.data.scatterAlignLength = readWord(scatterOff + 6 * 8);
        result.data.formDim = readWord(scatterOff + 7 * 8);
        result.data.copyRow = readWord(scatterOff + 8 * 8);
        result.data.scatterTileNum = readWord(scatterOff + 9 * 8);
        result.data.scatterTileLength = readWord(scatterOff + 10 * 8);
        result.data.scatterTileTail = readWord(scatterOff + 11 * 8);
        result.data.scatterTileAlignLength = readWord(scatterOff + 12 * 8);

        result.data.coreNum = readWord(linearOff + 0 * 8);
        result.data.ubSize = readWord(linearOff + 1 * 8);
        result.data.indexDim = readWord(linearOff + 2 * 8);
        result.data.blockLength = readWord(linearOff + 3 * 8);
        result.data.blockNum = readWord(linearOff + 4 * 8);
        result.data.blockRemainLength = readWord(linearOff + 5 * 8);
        result.data.tailBlockNum = readWord(linearOff + 6 * 8);
        result.data.frontBlockNum = readWord(linearOff + 7 * 8);
        result.data.frontCoreNum = readWord(linearOff + 8 * 8);
        result.data.tailCoreNum = readWord(linearOff + 9 * 8);
        result.data.sortWorkspace = readWord(linearOff + 10 * 8);
        for (size_t i = 0; i < 8; ++i) {
            result.data.indicesMask[i] = readWord(linearOff + (11 + i) * 8);
        }
        result.data.isInt64Indices = readWord(linearOff + 19 * 8);
        result.data.needLargeIndexKernel = readWord(linearOff + 20 * 8);

        result.data.isViewStride0 = readWord(viewOff + 0 * 8);
        result.data.varStride0Elements = readWord(viewOff + 1 * 8);
        result.data.firstDimStrideRows = readWord(viewOff + 2 * 8);

        result.data.hpCoreNum = readWord(hpOff + 0 * 8);
        result.data.hpFrontIndexNum = readWord(hpOff + 1 * 8);
        result.data.hpTailIndexNum = readWord(hpOff + 2 * 8);
        result.data.hpFrontCoreNum = readWord(hpOff + 3 * 8);
        result.data.hpTailCoreNum = readWord(hpOff + 4 * 8);
        result.data.hpIndexTileLength = readWord(hpOff + 5 * 8);
        result.data.hpScatterTileLength = readWord(hpOff + 6 * 8);
        result.data.hpScatterTileNum = readWord(hpOff + 7 * 8);
        result.data.hpScatterTileTail = readWord(hpOff + 8 * 8);
        result.data.hpRowBytesAligned = readWord(hpOff + 9 * 8);
        result.data.hpRowsPerBatch = readWord(hpOff + 10 * 8);

        result.data.localIndexMode = readWord(kLocalIndexModeOffset);
    }
    return result;
}

bool IsArch35ScatterBuild()
{
    // Only a successful probe with an arch35 tiling key means the arch35 implementation is active.
    // A failed probe must not skip all arch22 assertions silently.
    const auto result = RunScatterTiling(MakeBasicSpec());
    return result.status == ge::GRAPH_SUCCESS && (result.tilingKey == 100U || result.tilingKey == 200U);
}

size_t ExpectedSystemWorkspace()
{
    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40, "cube_core_cnt": 40, "vector_core_cnt": 40}
    })";
    std::map<string, string> socInfos;
    std::map<string, string> aicoreSpec;
    std::map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platform;
    platform.Init();
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<string, string> version = {{"Short_SoC_version", "KirinX90"}, {"NpuArch", "3003"}};
    platform.SetPlatformRes("version", version);
    return platform_ascendc::PlatformAscendC(&platform).GetLibApiWorkSpaceSize();
}

class ScatterNdUpdateKirinTiling : public testing::TestWithParam<KirinPlatform> {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdUpdateKirinTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterNdUpdateKirinTiling TearDown" << std::endl; }

    ScatterTilingResult Run(const ScatterTilingSpec& spec, bool withStrideView = false)
    {
        ScatterTilingSpec platformSpec = spec;
        platformSpec.soc = GetParam().first;
        platformSpec.arch = GetParam().second;
        return RunScatterTiling(platformSpec, withStrideView);
    }
};

INSTANTIATE_TEST_SUITE_P(KirinSocs, ScatterNdUpdateKirinTiling, testing::ValuesIn(KirinPlatformList()));

} // namespace

TEST_P(ScatterNdUpdateKirinTiling, BasicInt32IndexTiling)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    const auto result = Run(MakeBasicSpec());
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 11U);
    EXPECT_EQ(result.blockDim, 3U);
    EXPECT_EQ(result.scheduleMode, 1U);
    EXPECT_EQ(result.workspaceSize, ExpectedSystemWorkspace() + 8U * sizeof(int) * 2U);
    EXPECT_EQ(result.tilingDataSize, kScatterTilingDataBytes);

    EXPECT_EQ(result.data.scatterLength, 8U);
    EXPECT_EQ(result.data.tailRow, 1U);
    EXPECT_EQ(result.data.frontRow, 2U);
    EXPECT_EQ(result.data.frontNum, 1U);
    EXPECT_EQ(result.data.tailNum, 2U);
    EXPECT_EQ(result.data.ubLengthForUpdates, 40960U);
    EXPECT_EQ(result.data.scatterAlignLength, 8U);
    EXPECT_EQ(result.data.formDim, 0U);
    EXPECT_EQ(result.data.copyRow, 5120U);
    EXPECT_EQ(result.data.scatterTileNum, 1U);
    EXPECT_EQ(result.data.scatterTileLength, 8U);
    EXPECT_EQ(result.data.scatterTileTail, 8U);
    EXPECT_EQ(result.data.scatterTileAlignLength, 8U);

    EXPECT_EQ(result.data.coreNum, 3U);
    EXPECT_EQ(result.data.ubSize, 196608U);
    EXPECT_EQ(result.data.indexDim, 1U);
    EXPECT_EQ(result.data.blockLength, 4096U);
    EXPECT_EQ(result.data.blockNum, 0U);
    EXPECT_EQ(result.data.blockRemainLength, 3U);
    EXPECT_EQ(result.data.tailBlockNum, 0U);
    EXPECT_EQ(result.data.frontBlockNum, 0U);
    EXPECT_EQ(result.data.frontCoreNum, 1U);
    EXPECT_EQ(result.data.tailCoreNum, 0U);
    EXPECT_EQ(result.data.sortWorkspace, 8U);
    EXPECT_EQ(result.data.indicesMask[0], 1U);
    EXPECT_EQ(result.data.isInt64Indices, 0U);
    EXPECT_EQ(result.data.needLargeIndexKernel, 0U);

    EXPECT_EQ(result.data.isViewStride0, 0U);
    EXPECT_EQ(result.data.varStride0Elements, 8U);
    EXPECT_EQ(result.data.firstDimStrideRows, 1U);

    EXPECT_EQ(result.data.hpCoreNum, 3U);
    EXPECT_EQ(result.data.hpFrontIndexNum, 2U);
    EXPECT_EQ(result.data.hpTailIndexNum, 1U);
    EXPECT_EQ(result.data.hpFrontCoreNum, 0U);
    EXPECT_EQ(result.data.hpTailCoreNum, 3U);
    EXPECT_EQ(result.data.hpIndexTileLength, 4096U);
    EXPECT_EQ(result.data.hpScatterTileLength, 8U);
    EXPECT_EQ(result.data.hpScatterTileNum, 1U);
    EXPECT_EQ(result.data.hpScatterTileTail, 8U);
    EXPECT_EQ(result.data.hpRowBytesAligned, 32U);
    EXPECT_EQ(result.data.hpRowsPerBatch, 256U);
    EXPECT_EQ(result.data.localIndexMode, 0U);
}

TEST_P(ScatterNdUpdateKirinTiling, Int64IndexCastTiling)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    auto spec = MakeBasicSpec();
    spec.indicesDtype = ge::DT_INT64;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 21U);
    EXPECT_EQ(result.blockDim, 3U);
    EXPECT_EQ(result.data.sortWorkspace, 8U);
    EXPECT_EQ(result.workspaceSize, ExpectedSystemWorkspace() + 8U * sizeof(int) * 2U);
    EXPECT_EQ(result.data.isInt64Indices, 1U);
    EXPECT_EQ(result.data.needLargeIndexKernel, 0U);
    EXPECT_EQ(result.data.blockLength, 4096U);
    EXPECT_EQ(result.data.frontCoreNum, 1U);
    EXPECT_EQ(result.data.localIndexMode, 0U);
}

TEST_P(ScatterNdUpdateKirinTiling, Int64LargeIndexTiling)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    ScatterTilingSpec spec;
    spec.varShape = {2147483648LL, 32768}; // totalLength = 2^31, exceeds INT32_MAX
    spec.indicesShape = {4, 1};
    spec.indicesDtype = ge::DT_INT64;
    spec.updatesShape = {4, 32768};
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 30U);
    EXPECT_EQ(result.blockDim, 4U);
    EXPECT_EQ(result.workspaceSize, ExpectedSystemWorkspace());
    EXPECT_EQ(result.data.isInt64Indices, 1U);
    EXPECT_EQ(result.data.needLargeIndexKernel, 1U);
    EXPECT_EQ(result.data.scatterLength, 32768U);
    EXPECT_EQ(result.data.tailRow, 536870912U);
    EXPECT_EQ(result.data.frontRow, 536870913U);
    EXPECT_EQ(result.data.frontNum, 0U);
    EXPECT_EQ(result.data.tailNum, 4U);
    EXPECT_EQ(result.data.hpScatterTileLength, 12288U);
    EXPECT_EQ(result.data.hpScatterTileNum, 3U);
    EXPECT_EQ(result.data.hpScatterTileTail, 8192U);
    EXPECT_EQ(result.data.hpRowsPerBatch, 1U);
    EXPECT_EQ(result.data.coreNum, 4U);
    EXPECT_EQ(result.data.localIndexMode, 0U);
}

TEST_P(ScatterNdUpdateKirinTiling, Int32NonSortLinearIndexTiling)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    ScatterTilingSpec spec;
    spec.varShape = {16777216, 1048576}; // totalLength = 2^24, exceeds float-expressible int32 range
    spec.indicesShape = {4, 1};
    spec.indicesDtype = ge::DT_INT32;
    spec.updatesShape = {4, 1048576};
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // int32 index type (1) + non-sort flag (0) => key 10; linear index path still adds one workspace.
    EXPECT_EQ(result.tilingKey, 10U);
    EXPECT_EQ(result.blockDim, 4U);
    EXPECT_EQ(result.workspaceSize, ExpectedSystemWorkspace() + 8U * sizeof(int));
    EXPECT_EQ(result.data.isInt64Indices, 0U);
    EXPECT_EQ(result.data.needLargeIndexKernel, 0U);
    EXPECT_EQ(result.data.scatterLength, 1048576U);
    EXPECT_EQ(result.data.coreNum, 4U);
    EXPECT_EQ(result.data.localIndexMode, 0U);
}

TEST_P(ScatterNdUpdateKirinTiling, KirinDisablesBalancedPath)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    // scatterLength >= 128 would select the balanced path (key 40) on DAV_2201; Kirin must keep the
    // regular arch22 path and never set localIndexMode.
    ScatterTilingSpec spec;
    spec.varShape = {8, 256};
    spec.indicesShape = {6, 1};
    spec.indicesDtype = ge::DT_INT32;
    spec.updatesShape = {6, 256};
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 11U);
    EXPECT_NE(result.tilingKey, 40U);
    EXPECT_EQ(result.data.localIndexMode, 0U);
    EXPECT_EQ(result.data.coreNum, 6U);
    EXPECT_EQ(result.blockDim, 6U);
    EXPECT_EQ(result.data.scatterLength, 256U);
}

TEST_P(ScatterNdUpdateKirinTiling, ViewStrideTiling)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    auto spec = MakeBasicSpec();
    spec.varStorageShape = {4, 16};
    spec.varStride = {16, 1};
    const auto result = Run(spec, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 11U);
    EXPECT_EQ(result.data.isViewStride0, 1U);
    EXPECT_EQ(result.data.varStride0Elements, 16U);
    EXPECT_EQ(result.data.firstDimStrideRows, 1U);
    EXPECT_EQ(result.data.scatterLength, 8U);
    EXPECT_EQ(result.blockDim, 3U);
}

TEST_P(ScatterNdUpdateKirinTiling, InvalidViewStrideRejected)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    auto spec = MakeBasicSpec();
    spec.varStorageShape = {4, 16};
    spec.varStride = {16, 2}; // non-indexed trailing dimension is not contiguous
    const auto result = Run(spec, true);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(ScatterNdUpdateKirinTiling, MissingCompileInfoRejected)
{
    if (IsArch35ScatterBuild()) {
        GTEST_SKIP() << "ScatterNdUpdate is built with arch35 tiling on this SoC";
    }
    auto spec = MakeBasicSpec();
    spec.provideCompileInfo = false;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}
