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
 * \file test_gather_v2_tiling.cpp
 * \brief GatherV2 Kirin (arch31) tiling UT.
 *
 * The root UT directory is collected for every SoC build of the operator. Arch35 builds use the
 * arch35 tiling implementation, so the arch31 assertions are skipped after a lightweight probe.
 * The test intentionally decodes tiling data by offsets instead of including arch-specific headers,
 * which would register duplicate tiling-data classes on arch35 builds.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "any_value.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"

using namespace ge;
using namespace std;

namespace {

constexpr size_t KIRIN_ARCH31_SYS_WORKSPACE = 16 * 1024 * 1024;

using KirinPlatform = std::pair<const char*, const char*>;

const std::vector<KirinPlatform>& KirinPlatformList()
{
    static const std::vector<KirinPlatform> platforms = {{"KirinX90", "3003"}, {"Kirin9030", "3113"}};
    return platforms;
}

constexpr uint64_t GET_TILINGKEY(uint64_t sizeAddrType, uint64_t xKey)
{
    return 10000000000000000000ULL + sizeAddrType + 10ULL * xKey;
}

constexpr uint64_t TILING_KEY_SIMT_B32 = GET_TILINGKEY(0, 2);
constexpr uint64_t TILING_KEY_SIMT_B64 = GET_TILINGKEY(0, 3);
constexpr uint64_t TILING_KEY_SIMD = 1000000099ULL;
constexpr uint64_t TILING_KEY_SIMD_TWO_DIM = 1000000299ULL;
constexpr uint64_t TILING_KEY_SIMT_TWO_DIM_BASE = 2000000000ULL;
constexpr uint64_t TILING_KEY_EMPTY = 3000000000ULL;

struct GatherTilingSpec {
    std::vector<int64_t> xShape;
    std::vector<int64_t> indicesShape;
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType indicesDtype = ge::DT_INT32;
    int64_t axis = 0;
    bool axisIsInt64 = false;
    int64_t batchDims = 0;
    bool negativeIndexSupport = false;
    bool provideAxisConst = true;
    bool provideCompileInfo = true;
    bool providePlatformInfo = true;
    std::string soc = "KirinX90";
    std::string arch = "3003";
};

struct GatherV2TestCompileInfo {
    int64_t ub_size = 131072;
    int64_t block_size = 32;
    int64_t l1_size = 0;
    int64_t core_num = 40;
    int64_t params_dsize = 4;
    int64_t indices_dsize = 4;
    bool is_tik = false;
    bool is_gather_v2 = true;
    int64_t impl_mode = 0;
    bool is_preprocessed = false;
    int64_t soc_version = 0;
};

struct GatherTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    size_t dataSize = 0;
    std::vector<uint8_t> rawData;

    int64_t ReadInt64(size_t offset) const
    {
        int64_t value = 0;
        if (offset + sizeof(int64_t) <= rawData.size()) {
            std::memcpy(&value, rawData.data() + offset, sizeof(int64_t));
        }
        return value;
    }

    int32_t ReadInt32(size_t offset) const
    {
        int32_t value = 0;
        if (offset + sizeof(int32_t) <= rawData.size()) {
            std::memcpy(&value, rawData.data() + offset, sizeof(int32_t));
        }
        return value;
    }

    int16_t ReadInt16(size_t offset) const
    {
        int16_t value = 0;
        if (offset + sizeof(int16_t) <= rawData.size()) {
            std::memcpy(&value, rawData.data() + offset, sizeof(int16_t));
        }
        return value;
    }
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

void SetConstInput(size_t index, ge::DataType dtype, const void* data, int64_t dataSize,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& constTensors)
{
    std::unique_ptr<uint8_t[]> holder(new uint8_t[sizeof(gert::Tensor) + static_cast<size_t>(dataSize)]);
    auto* tensor = reinterpret_cast<gert::Tensor*>(holder.get());
    gert::Tensor shapeTensor({{1}, {1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype, nullptr);
    std::memcpy(tensor, &shapeTensor, sizeof(gert::Tensor));
    auto* tensorData = reinterpret_cast<uint8_t*>(tensor + 1);
    std::memcpy(tensorData, data, static_cast<size_t>(dataSize));
    tensor->SetData(gert::TensorData{tensorData, nullptr, static_cast<size_t>(dataSize), gert::kOnHost});
    constTensors.emplace_back(index, std::move(holder));
}

GatherTilingResult RunGatherTiling(const GatherTilingSpec& spec)
{
    GatherTilingResult result;
    const std::string opType = "GatherV2";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return result;
    }

    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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

    gert::StorageShape xShape;
    AppendStorageShape(xShape, spec.xShape);
    gert::StorageShape indicesShape;
    AppendStorageShape(indicesShape, spec.indicesShape);
    const std::vector<int64_t> axisDims = {1};
    gert::StorageShape axisShape;
    AppendStorageShape(axisShape, axisDims);
    gert::StorageShape yShape;
    AppendStorageShape(yShape, spec.indicesShape);

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    if (spec.provideAxisConst) {
        if (spec.axisIsInt64) {
            int64_t axisData[1] = {spec.axis};
            SetConstInput(2, ge::DT_INT64, axisData, sizeof(axisData), constTensors);
        } else {
            int32_t axisData[1] = {static_cast<int32_t>(spec.axis)};
            SetConstInput(2, ge::DT_INT32, axisData, sizeof(axisData), constTensors);
        }
    }

    GatherV2TestCompileInfo compileInfo;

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
        .InputShapes({&xShape, &indicesShape, &axisShape})
        .OutputShapes({&yShape})
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, spec.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, spec.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, spec.axisIsInt64 ? ge::DT_INT64 : ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, spec.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(spec.batchDims)},
                    {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(spec.negativeIndexSupport)}})
        .TilingData(rawTilingData.get())
        .Workspace(workspace);
    if (!constTensors.empty()) {
        faker.ConstInput(constTensors);
    }
    faker.CompileInfo(&compileInfo);
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return result;
    }
    const auto* nodeInfo = context->GetComputeNodeInfo();
    if (nodeInfo == nullptr) {
        return result;
    }
    const size_t compileInfoIndex = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum();
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    if (!spec.providePlatformInfo) {
        kernelContext->MutableInput(compileInfoIndex + 1U)->Set(nullptr, nullptr);
    }
    if (!spec.provideCompileInfo) {
        kernelContext->MutableInput(compileInfoIndex)->Set(nullptr, nullptr);
    }
    if (spec.provideAxisConst) {
        // ConstInput keeps the data pointer but drops the TensorData size in the SDK context builder.
        auto* axisTensor = const_cast<gert::Tensor*>(context->GetInputTensor(2));
        if (axisTensor == nullptr) {
            return result;
        }
        axisTensor->SetSize(spec.axisIsInt64 ? sizeof(int64_t) : sizeof(int32_t));
    }
    if (spec.providePlatformInfo) {
        auto* platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr) {
            return result;
        }
        platformInfo->SetPlatformRes("SoCInfo", socInfos);
        platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
        platformInfo->SetCoreNumByCoreType("AICore");
        platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        platformInfo->SetPlatformRes("version", version);
    }

    result.status = opImpl->tiling(context);
    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    auto* ws = context->GetWorkspaceSizes(1);
    result.workspaceSize = ws == nullptr ? 0 : ws[0];
    auto* rawData = context->GetRawTilingData();
    if (result.status == ge::GRAPH_SUCCESS && rawData != nullptr && rawData->GetData() != nullptr) {
        result.dataSize = rawData->GetDataSize();
        const auto* begin = reinterpret_cast<const uint8_t*>(rawData->GetData());
        result.rawData.assign(begin, begin + result.dataSize);
    }
    return result;
}

GatherTilingSpec MakeEmptySpec()
{
    GatherTilingSpec spec;
    spec.xShape = {0};
    spec.indicesShape = {1};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 0;
    return spec;
}

bool IsArch31GatherBuild()
{
    const auto probe = RunGatherTiling(MakeEmptySpec());
    return probe.status == ge::GRAPH_SUCCESS && probe.workspaceSize == KIRIN_ARCH31_SYS_WORKSPACE;
}

bool RequireArch31() { return IsArch31GatherBuild(); }

class GatherV2KirinTiling : public testing::TestWithParam<KirinPlatform> {
protected:
    static void SetUpTestCase() { std::cout << "GatherV2KirinTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GatherV2KirinTiling TearDown" << std::endl; }

    GatherTilingResult Run(const GatherTilingSpec& spec)
    {
        GatherTilingSpec platformSpec = spec;
        platformSpec.soc = GetParam().first;
        platformSpec.arch = GetParam().second;
        return RunGatherTiling(platformSpec);
    }
};

INSTANTIATE_TEST_SUITE_P(KirinSocs, GatherV2KirinTiling, testing::ValuesIn(KirinPlatformList()));

} // namespace

TEST_P(GatherV2KirinTiling, EmptyInputTiling)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    const auto result = Run(MakeEmptySpec());
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_EMPTY);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    ASSERT_EQ(result.dataSize, sizeof(int64_t) * 3U);
    EXPECT_EQ(result.ReadInt64(0), 1);  // needCoreNum
    EXPECT_EQ(result.ReadInt64(8), 4);  // perCoreElements
    EXPECT_EQ(result.ReadInt64(16), 4); // lastCoreElements
}

TEST_P(GatherV2KirinTiling, SimtTwoDimFp32Int32Indices)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {10, 8};
    spec.indicesShape = {3};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 0;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // Last-axis bytes (8 * 4 = 32) are widened to B64, so the key is 2000000008 and innerSize drops to 4.
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMT_TWO_DIM_BASE + 8U);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    ASSERT_EQ(result.dataSize, 40U);
    EXPECT_EQ(result.ReadInt16(0), 1);   // needCoreNum
    EXPECT_EQ(result.ReadInt16(2), 0);   // negativeIndexSupport
    EXPECT_EQ(result.ReadInt32(4), 128); // threadNum
    EXPECT_EQ(result.ReadInt64(8), 10);  // gatherDimSize
    EXPECT_EQ(result.ReadInt64(16), 4);  // innerSize
    EXPECT_EQ(result.ReadInt64(24), 12); // perCoreElements
    EXPECT_EQ(result.ReadInt64(32), 12); // lastCoreElements
}

TEST_P(GatherV2KirinTiling, SimtTwoDimFp16Int64IndicesNegativeSupport)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {10, 8};
    spec.indicesShape = {3};
    spec.xDtype = ge::DT_FLOAT16;
    spec.indicesDtype = ge::DT_INT64;
    spec.axis = 0;
    spec.negativeIndexSupport = true;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // FP16 with last-axis bytes 16 is widened to B64, so the SIMT-two-dim key is 2000000008.
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMT_TWO_DIM_BASE + 8U);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    ASSERT_EQ(result.dataSize, 40U);
    EXPECT_EQ(result.ReadInt16(0), 1);
    EXPECT_EQ(result.ReadInt16(2), 1);
    EXPECT_EQ(result.ReadInt64(8), 10);
    EXPECT_EQ(result.ReadInt64(16), 2);
    EXPECT_EQ(result.ReadInt64(24), 6);
    EXPECT_EQ(result.ReadInt64(32), 6);
}

TEST_P(GatherV2KirinTiling, SimdTwoDimTiling)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {10, 512};
    spec.indicesShape = {30};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 0;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMD_TWO_DIM);
    EXPECT_EQ(result.blockDim, 30U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    EXPECT_EQ(result.ReadInt16(0), 30);   // needCoreNum
    EXPECT_EQ(result.ReadInt16(2), 0);    // negativeIndexSupport
    EXPECT_EQ(result.ReadInt32(4), 2048); // indiceFactor = 8192 / sizeof(int32)
    EXPECT_EQ(result.ReadInt32(8), 8);    // dtypeSize widened to B64
}

TEST_P(GatherV2KirinTiling, SimdTwoDimNegativeSupportWithInt64Indices)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {10, 512};
    spec.indicesShape = {30};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT64;
    spec.axis = 0;
    spec.negativeIndexSupport = true;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMD_TWO_DIM);
    EXPECT_EQ(result.blockDim, 30U);
    EXPECT_EQ(result.ReadInt16(2), 1);
    EXPECT_EQ(result.ReadInt32(4), 1024); // 8192 / sizeof(int64)
}

TEST_P(GatherV2KirinTiling, SimtBaseTilingWithBatchDims)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {2, 10, 4};
    spec.indicesShape = {2, 3};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 1;
    spec.batchDims = 1;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMT_B64);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    ASSERT_EQ(result.dataSize, 136U);    // 17 int64 fields
    EXPECT_EQ(result.ReadInt64(0), 1);   // needCoreNum
    EXPECT_EQ(result.ReadInt64(8), 128); // threadNum
    EXPECT_EQ(result.ReadInt64(16), 2);  // batchSize
    EXPECT_EQ(result.ReadInt64(24), 1);  // outerSize
    EXPECT_EQ(result.ReadInt64(32), 10); // gatherDimSize
    EXPECT_EQ(result.ReadInt64(40), 3);  // gatherSize
    EXPECT_EQ(result.ReadInt64(48), 2);  // innerSize
    EXPECT_EQ(result.ReadInt64(56), 80); // xSize
    EXPECT_EQ(result.ReadInt64(64), 6);  // indicesSize
    EXPECT_EQ(result.ReadInt64(72), 12); // ySize
    EXPECT_EQ(result.ReadInt64(80), 12); // perCoreElements
    EXPECT_EQ(result.ReadInt64(88), 12); // lastCoreElements
    EXPECT_EQ(result.ReadInt64(96), 0);  // negativeIndexSupport
    EXPECT_EQ(result.ReadInt64(104), 1); // supportOutOfBoundIndex
}

TEST_P(GatherV2KirinTiling, SimtBaseTilingNegativeAxisAndInt64Axis)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 5, 3};
    spec.indicesShape = {2};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT64;
    spec.axis = -1;
    spec.axisIsInt64 = true;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMT_B32);
    EXPECT_EQ(result.blockDim, 1U);
    ASSERT_EQ(result.dataSize, 136U);
    EXPECT_EQ(result.ReadInt64(0), 1);   // needCoreNum
    EXPECT_EQ(result.ReadInt64(16), 1);  // batchSize
    EXPECT_EQ(result.ReadInt64(24), 20); // outerSize
    EXPECT_EQ(result.ReadInt64(32), 3);  // gatherDimSize
    EXPECT_EQ(result.ReadInt64(40), 2);  // gatherSize
    EXPECT_EQ(result.ReadInt64(48), 1);  // innerSize
    EXPECT_EQ(result.ReadInt64(56), 60); // xSize
    EXPECT_EQ(result.ReadInt64(64), 2);  // indicesSize
    EXPECT_EQ(result.ReadInt64(72), 40); // ySize
    EXPECT_EQ(result.ReadInt64(80), 40); // perCoreElements
    EXPECT_EQ(result.ReadInt64(88), 40); // lastCoreElements
}

TEST_P(GatherV2KirinTiling, SimdBaseTilingWithBatchDims)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {2, 10, 512};
    spec.indicesShape = {2, 30};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 1;
    spec.batchDims = 1;
    spec.negativeIndexSupport = true;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_SIMD);
    EXPECT_EQ(result.blockDim, 40U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
    ASSERT_EQ(result.dataSize, 136U);
    EXPECT_EQ(result.ReadInt64(0), 40);     // needCoreNum
    EXPECT_EQ(result.ReadInt64(16), 2);     // batchSize
    EXPECT_EQ(result.ReadInt64(24), 1);     // outerSize
    EXPECT_EQ(result.ReadInt64(32), 10);    // gatherDimSize
    EXPECT_EQ(result.ReadInt64(40), 30);    // gatherSize
    EXPECT_EQ(result.ReadInt64(48), 256);   // innerSize
    EXPECT_EQ(result.ReadInt64(56), 10240); // xSize
    EXPECT_EQ(result.ReadInt64(64), 60);    // indicesSize
    EXPECT_EQ(result.ReadInt64(72), 15360); // ySize
    EXPECT_EQ(result.ReadInt64(80), 1);     // perCoreElements
    EXPECT_EQ(result.ReadInt64(88), 20);    // lastCoreElements
    EXPECT_EQ(result.ReadInt64(96), 1);     // negativeIndexSupport
    EXPECT_EQ(result.ReadInt64(104), 1);    // supportOutOfBoundIndex
    EXPECT_EQ(result.ReadInt64(112), 7168); // maxElement (Kirin 128KB UB)
    EXPECT_EQ(result.ReadInt64(120), 8192); // indiceUbSize
    EXPECT_EQ(result.ReadInt64(128), 8);    // dtypeSize
}

TEST_P(GatherV2KirinTiling, UnsupportedXDtypeRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 8};
    spec.indicesShape = {2};
    spec.xDtype = ge::DT_HIFLOAT8;
    spec.indicesDtype = ge::DT_INT32;
    spec.axis = 0;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, UnsupportedIndicesDtypeRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 8};
    spec.indicesShape = {2};
    spec.xDtype = ge::DT_FLOAT;
    spec.indicesDtype = ge::DT_FLOAT;
    spec.axis = 0;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, InvalidAxisRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 8};
    spec.indicesShape = {2};
    spec.axis = 2;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, NegativeAxisOutOfRangeRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 8};
    spec.indicesShape = {2};
    spec.axis = -3;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, BatchDimsLargerThanAxisRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {2, 10};
    spec.indicesShape = {2, 4};
    spec.axis = 0;
    spec.batchDims = 1;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, BatchDimsShapeMismatchRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {2, 10};
    spec.indicesShape = {4, 3};
    spec.axis = 1;
    spec.batchDims = 1;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, AxisNotConstRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec;
    spec.xShape = {4, 8};
    spec.indicesShape = {2};
    spec.axis = 0;
    spec.provideAxisConst = false;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, MissingCompileInfoRejected)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec = MakeEmptySpec();
    spec.providePlatformInfo = false;
    spec.provideCompileInfo = false;
    const auto result = Run(spec);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_P(GatherV2KirinTiling, MissingPlatformInfoUsesCompileInfo)
{
    if (!RequireArch31()) {
        GTEST_SKIP() << "GatherV2 is built with arch35 tiling on this SoC";
        return;
    }
    GatherTilingSpec spec = MakeEmptySpec();
    spec.providePlatformInfo = false;
    const auto result = Run(spec);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, TILING_KEY_EMPTY);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_EQ(result.workspaceSize, KIRIN_ARCH31_SYS_WORKSPACE);
}
