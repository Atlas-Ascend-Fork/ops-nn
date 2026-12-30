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
 * \file test_matmul_v3_kirin_tiling.cpp
 * \brief MatMulV3 KirinX90/Kirin9030 (arch31) tiling UT.
 *
 * The platform version map is pinned to Kirin so the arch31 dispatch is exercised regardless of the
 * SoC used to build this UT binary. The raw tiling data is decoded by ABI offsets instead of including
 * op_host tiling headers, keeping the root test portable across arch35 builds.
 */

#include <array>
#include <cstdint>
#include <cstring>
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
#include "tiling_context_faker.h"

using namespace ge;
using namespace std;

namespace {

constexpr const char* KIRIN_X90_HARDWARE_INFO = R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l12bt": false, "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 1048576,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 1, "cube_core_cnt": 1, "vector_core_cnt": 1,
                      "core_type_list": "CubeCore,VectorCore"}
})";

constexpr const char* KIRIN_9030_HARDWARE_INFO = R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l12bt": false, "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 32768, "L0B_SIZE": 32768, "L0C_SIZE": 65536,
                      "CORE_NUM": 1, "cube_core_cnt": 1, "vector_core_cnt": 1,
                      "core_type_list": "CubeCore,VectorCore"}
})";

const char* HardwareInfoForSoc(const char* soc)
{
    return std::string(soc) == "Kirin9030" ? KIRIN_9030_HARDWARE_INFO : KIRIN_X90_HARDWARE_INFO;
}

constexpr size_t kMatmulTilingDataBytes = 280U;

// TCubeTiling starts at offset 0 (50 int32 fields, 200 bytes).
constexpr size_t kOffUsedCoreNum = 0 * 4;
constexpr size_t kOffM = 1 * 4;
constexpr size_t kOffN = 2 * 4;
constexpr size_t kOffKa = 3 * 4;
constexpr size_t kOffKb = 4 * 4;
constexpr size_t kOffSingleCoreM = 5 * 4;
constexpr size_t kOffSingleCoreN = 6 * 4;
constexpr size_t kOffSingleCoreK = 7 * 4;
constexpr size_t kOffBaseM = 8 * 4;
constexpr size_t kOffBaseN = 9 * 4;
constexpr size_t kOffBaseK = 10 * 4;
constexpr size_t kOffDepthA1 = 11 * 4;
constexpr size_t kOffDepthB1 = 12 * 4;
constexpr size_t kOffStepM = 13 * 4;
constexpr size_t kOffStepN = 14 * 4;
constexpr size_t kOffIsBias = 15 * 4;
constexpr size_t kOffStepKa = 26 * 4;
constexpr size_t kOffStepKb = 27 * 4;
constexpr size_t kOffDbL0A = 30 * 4;
constexpr size_t kOffDbL0B = 31 * 4;
constexpr size_t kOffDbL0C = 32 * 4;
constexpr size_t kOffBatchNum = 48 * 4;
constexpr size_t kOffMxTypePara = 49 * 4;
// L2cacheTilePara, MatMulRunInfo, L2cacheUseInfo and base fields follow TCubeTiling.
constexpr size_t kOffL2MTileCnt = 200 + 0 * 4;
constexpr size_t kOffL2NTileCnt = 200 + 1 * 4;
constexpr size_t kOffL2MTileBlock = 200 + 2 * 4;
constexpr size_t kOffL2NTileBlock = 200 + 3 * 4;
constexpr size_t kOffL2CalOrder = 200 + 4 * 4;
constexpr size_t kOffRunTransA = 224 + 0 * 4;
constexpr size_t kOffRunTransB = 224 + 1 * 4;
constexpr size_t kOffL2CacheFlag = 256;
constexpr size_t kOffBaseAN = 264;
constexpr size_t kOffBaseAD = 268;
constexpr size_t kOffBaseBN = 272;
constexpr size_t kOffBaseBD = 276;

constexpr int32_t kAl1StripMarker = 0x414C3101;
constexpr int32_t kSplitKAl1Marker = 0x414C3102;

const std::array<std::pair<const char*, const char*>, 2> KIRIN_PLATFORMS = {
    {{"KirinX90", "3003"}, {"Kirin9030", "3113"}}};

struct MatMulV3Spec {
    const char* soc = "KirinX90";
    const char* arch = "3003";
    int64_t m = 32;
    int64_t k = 64;
    int64_t n = 64;
    bool transA = false;
    bool transB = false;
    int64_t offsetX = 0;
    int64_t opImplMode = 1;
    bool hasBias = false;
    std::vector<int64_t> x1Shape;
    std::vector<int64_t> x2Shape;
    std::vector<int64_t> yShape;
    std::vector<int64_t> biasShape;
    ge::DataType x1Dtype = ge::DT_FLOAT16;
    ge::DataType x2Dtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT16;
    ge::DataType biasDtype = ge::DT_FLOAT16;
    ge::Format x1Format = ge::FORMAT_ND;
    ge::Format x2Format = ge::FORMAT_ND;
    ge::Format yFormat = ge::FORMAT_ND;
    ge::Format biasFormat = ge::FORMAT_ND;
    size_t rawCapacity = 4096U;
};

struct MatMulV3TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool workspaceNull = false;
    size_t dataSize = 0;
    std::array<uint8_t, 512> raw{};

    int32_t ReadInt32(size_t offset) const
    {
        int32_t value = 0;
        if (offset + sizeof(int32_t) <= dataSize) {
            std::memcpy(&value, raw.data() + offset, sizeof(int32_t));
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

bool InitKirinPlatform(const char* soc, const char* arch, fe::PlatFormInfos& platform,
                       std::map<string, string>& socInfos, std::map<string, string>& aicoreSpec,
                       std::map<string, string>& intrinsics, std::map<string, string>& version)
{
    if (!platform.Init()) {
        return false;
    }
    GetPlatFormInfos(HardwareInfoForSoc(soc), socInfos, aicoreSpec, intrinsics);
    version = {{"Short_SoC_version", soc}, {"NpuArch", arch}};
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platform.SetPlatformRes("version", version);
    return true;
}

void ApplyKirinPlatformConfig(fe::PlatFormInfos* platformInfo, std::map<string, string>& socInfos,
                              std::map<string, string>& aicoreSpec, std::map<string, string>& intrinsics,
                              std::map<string, string>& version)
{
    if (platformInfo == nullptr) {
        return;
    }
    platformInfo->SetPlatformRes("SoCInfo", socInfos);
    platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");
    platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo->SetPlatformRes("version", version);
}

MatMulV3TilingResult RunMatMulV3Tiling(const MatMulV3Spec& spec)
{
    MatMulV3TilingResult result;
    const std::string opType = "MatMulV3";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return result;
    }

    fe::PlatFormInfos platform;
    std::map<string, string> socInfos;
    std::map<string, string> aicoreSpec;
    std::map<string, string> intrinsics;
    std::map<string, string> version;
    if (!InitKirinPlatform(spec.soc, spec.arch, platform, socInfos, aicoreSpec, intrinsics, version)) {
        return result;
    }

    const std::vector<int64_t> x1Dims = spec.x1Shape.empty() ? std::vector<int64_t>{spec.m, spec.k} : spec.x1Shape;
    const std::vector<int64_t> x2Dims = spec.x2Shape.empty() ? (spec.transB ? std::vector<int64_t>{spec.n, spec.k} :
                                                                              std::vector<int64_t>{spec.k, spec.n}) :
                                                               spec.x2Shape;
    const std::vector<int64_t> yDims = spec.yShape.empty() ? std::vector<int64_t>{spec.m, spec.n} : spec.yShape;
    const std::vector<int64_t> biasDims = spec.biasShape.empty() ? std::vector<int64_t>{spec.n} : spec.biasShape;

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape yShape;
    gert::StorageShape biasShape;
    AppendStorageShape(x1Shape, x1Dims);
    AppendStorageShape(x2Shape, x2Dims);
    AppendStorageShape(yShape, yDims);
    AppendStorageShape(biasShape, biasDims);

    auto rawTilingData = gert::TilingData::CreateCap(spec.rawCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (rawTilingData == nullptr || workspace == nullptr) {
        return result;
    }

    const std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(spec.transA)},
        {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(spec.transB)},
        {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(spec.offsetX)},
        {"opImplMode", Ops::NN::AnyValue::CreateFrom<int64_t>(spec.opImplMode)}};

    std::array<uint64_t, 64> compileInfo{};
    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(spec.hasBias ? 3U : 2U, 1U)
        .IrInstanceNum(spec.hasBias ? std::vector<uint32_t>{1, 1, 1} : std::vector<uint32_t>{1, 1})
        .OutputShapes({&yShape})
        .NodeAttrs(attrs)
        .NodeInputTd(0, spec.x1Dtype, spec.x1Format, spec.x1Format)
        .NodeInputTd(1, spec.x2Dtype, spec.x2Format, spec.x2Format)
        .NodeOutputTd(0, spec.yDtype, spec.yFormat, spec.yFormat)
        .CompileInfo(compileInfo.data())
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(rawTilingData.get())
        .Workspace(workspace);
    if (spec.hasBias) {
        faker.InputShapes({&x1Shape, &x2Shape, &biasShape})
            .NodeInputTd(2, spec.biasDtype, spec.biasFormat, spec.biasFormat);
    } else {
        faker.InputShapes({&x1Shape, &x2Shape});
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    ApplyKirinPlatformConfig(context->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, version);

    result.status = opImpl->tiling(context);
    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    result.workspaceNull = workspaceSizes == nullptr;
    result.workspaceSize = workspaceSizes == nullptr ? 0U : workspaceSizes[0];

    auto* rawData = context->GetRawTilingData();
    if (result.status == ge::GRAPH_SUCCESS && rawData != nullptr && rawData->GetData() != nullptr) {
        result.dataSize = rawData->GetDataSize();
        const size_t copySize = result.dataSize < result.raw.size() ? result.dataSize : result.raw.size();
        std::memcpy(result.raw.data(), rawData->GetData(), copySize);
    }
    return result;
}

TEST(MatMulV3KirinTiling, TilingParseSucceedsForBothKirinSocs)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MatMulV3");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    for (const auto& platformInfo : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platformInfo.first);
        fe::PlatFormInfos platform;
        platform.Init();
        std::array<uint64_t, 64> compileInfo{};
        auto kernelHolder = gert::KernelRunContextFaker()
                                .KernelIONum(2, 1)
                                .Inputs(
                                    {reinterpret_cast<void*>(const_cast<char*>(HardwareInfoForSoc(platformInfo.first))),
                                     reinterpret_cast<void*>(&platform)})
                                .Outputs({compileInfo.data()})
                                .Build();
        auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
        ASSERT_NE(parseContext, nullptr);
        ASSERT_NE(parseContext->GetPlatformInfo(), nullptr);
        ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
        std::map<string, string> socInfos;
        std::map<string, string> aicoreSpec;
        std::map<string, string> intrinsics;
        GetPlatFormInfos(HardwareInfoForSoc(platformInfo.first), socInfos, aicoreSpec, intrinsics);
        std::map<string, string> version = {{"Short_SoC_version", platformInfo.first},
                                            {"NpuArch", platformInfo.second}};
        ApplyKirinPlatformConfig(parseContext->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, version);
        EXPECT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    }
}

TEST(MatMulV3KirinTiling, BasicFp16TilingForBothKirinSocs)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, 0U);
        EXPECT_EQ(result.blockDim, 1U);
        EXPECT_FALSE(result.workspaceNull);
        EXPECT_EQ(result.workspaceSize, 32U);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffUsedCoreNum), 1);
        EXPECT_EQ(result.ReadInt32(kOffM), 32);
        EXPECT_EQ(result.ReadInt32(kOffN), 64);
        EXPECT_EQ(result.ReadInt32(kOffKa), 64);
        EXPECT_EQ(result.ReadInt32(kOffKb), 64);
        EXPECT_EQ(result.ReadInt32(kOffSingleCoreM), 32);
        EXPECT_EQ(result.ReadInt32(kOffSingleCoreN), 64);
        EXPECT_EQ(result.ReadInt32(kOffSingleCoreK), 64);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 32);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 64);
        EXPECT_EQ(result.ReadInt32(kOffBaseK), 64);
        EXPECT_EQ(result.ReadInt32(kOffDepthA1), 2);
        EXPECT_EQ(result.ReadInt32(kOffDepthB1), 2);
        EXPECT_EQ(result.ReadInt32(kOffStepM), 1);
        EXPECT_EQ(result.ReadInt32(kOffStepN), 1);
        EXPECT_EQ(result.ReadInt32(kOffIsBias), 0);
        EXPECT_EQ(result.ReadInt32(kOffStepKa), 1);
        EXPECT_EQ(result.ReadInt32(kOffStepKb), 1);
        EXPECT_EQ(result.ReadInt32(kOffDbL0A), 2);
        EXPECT_EQ(result.ReadInt32(kOffDbL0B), 2);
        EXPECT_EQ(result.ReadInt32(kOffDbL0C), 1);
        EXPECT_EQ(result.ReadInt32(kOffBatchNum), 1);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), 0);
        EXPECT_EQ(result.ReadInt32(kOffL2MTileCnt), 1);
        EXPECT_EQ(result.ReadInt32(kOffL2NTileCnt), 1);
        EXPECT_EQ(result.ReadInt32(kOffL2MTileBlock), 0);
        EXPECT_EQ(result.ReadInt32(kOffL2NTileBlock), 0);
        EXPECT_EQ(result.ReadInt32(kOffL2CalOrder), 1);
        EXPECT_EQ(result.ReadInt32(kOffRunTransA), 0);
        EXPECT_EQ(result.ReadInt32(kOffRunTransB), 0);
        EXPECT_EQ(result.ReadInt32(kOffL2CacheFlag), 1);
        EXPECT_EQ(result.ReadInt32(kOffBaseAN), 0);
        EXPECT_EQ(result.ReadInt32(kOffBaseAD), 0);
        EXPECT_EQ(result.ReadInt32(kOffBaseBN), 0);
        EXPECT_EQ(result.ReadInt32(kOffBaseBD), 0);
    }
}

TEST(MatMulV3KirinTiling, BiasTilingTilesNBiasToSixteenColumns)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 128;
        spec.k = 128;
        spec.n = 128;
        spec.hasBias = true;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, 0U);
        EXPECT_EQ(result.blockDim, 1U);
        EXPECT_EQ(result.workspaceSize, 32U);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 128);
        EXPECT_EQ(result.ReadInt32(kOffSingleCoreN), 16);
        EXPECT_EQ(result.ReadInt32(kOffIsBias), 1);
        EXPECT_EQ(result.ReadInt32(kOffDepthA1), 2);
        EXPECT_EQ(result.ReadInt32(kOffDepthB1), 2);
        EXPECT_EQ(result.ReadInt32(kOffStepKa), 1);
        EXPECT_EQ(result.ReadInt32(kOffStepKb), 1);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), 0);
    }
}

TEST(MatMulV3KirinTiling, TransBTilingRecordsRunInfoTransB)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 64;
        spec.k = 64;
        spec.n = 64;
        spec.transB = true;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffM), 64);
        EXPECT_EQ(result.ReadInt32(kOffN), 64);
        EXPECT_EQ(result.ReadInt32(kOffKa), 64);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 64);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 64);
        EXPECT_EQ(result.ReadInt32(kOffRunTransA), 0);
        EXPECT_EQ(result.ReadInt32(kOffRunTransB), 1);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), 0);
        EXPECT_EQ(result.workspaceSize, 32U);
    }
}

TEST(MatMulV3KirinTiling, WideNoTransBUsesBaseN128AndCapsSingleCoreN)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 16;
        spec.k = 64;
        spec.n = 65536;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 32);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 128);
        EXPECT_EQ(result.ReadInt32(kOffSingleCoreN), 32768);
        EXPECT_EQ(result.ReadInt32(kOffN), 65536);
        EXPECT_EQ(result.workspaceSize, 32U);
    }
}

TEST(MatMulV3KirinTiling, StepKExpansionFor128x128WithK512)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 128;
        spec.k = 512;
        spec.n = 128;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseK), 64);
        EXPECT_EQ(result.ReadInt32(kOffStepKa), 8);
        EXPECT_EQ(result.ReadInt32(kOffStepKb), 8);
        EXPECT_EQ(result.ReadInt32(kOffDepthA1), 16);
        EXPECT_EQ(result.ReadInt32(kOffDepthB1), 16);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), 0);
        EXPECT_EQ(result.workspaceSize, 32U);
    }
}

TEST(MatMulV3KirinTiling, Al1StripTilingSetsStripMarker)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 96;
        spec.k = 2048;
        spec.n = 512;
        spec.transB = true;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 96);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseK), 64);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), kAl1StripMarker);
        EXPECT_EQ(result.ReadInt32(kOffRunTransB), 1);
        EXPECT_EQ(result.ReadInt32(kOffStepKa), 1);
        EXPECT_EQ(result.workspaceSize, 32U);
    }
}

TEST(MatMulV3KirinTiling, SplitKAl1TilingSetsMarkerStepAndOutputWorkspace)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        MatMulV3Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 128;
        spec.k = 2048;
        spec.n = 512;
        spec.transB = true;
        const auto result = RunMatMulV3Tiling(spec);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(result.dataSize, kMatmulTilingDataBytes);
        EXPECT_EQ(result.ReadInt32(kOffBaseM), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseN), 128);
        EXPECT_EQ(result.ReadInt32(kOffBaseK), 64);
        EXPECT_EQ(result.ReadInt32(kOffStepKa), 24);
        EXPECT_EQ(result.ReadInt32(kOffStepKb), 1);
        EXPECT_EQ(result.ReadInt32(kOffMxTypePara), kSplitKAl1Marker);
        EXPECT_EQ(result.ReadInt32(kOffRunTransB), 1);
        EXPECT_EQ(result.workspaceSize, static_cast<size_t>(128 * 512 * 2));
    }
}

TEST(MatMulV3KirinTiling, RejectsUnsupportedInputsAndAttributes)
{
    auto expectFailure = [](const MatMulV3Spec& spec) {
        const auto result = RunMatMulV3Tiling(spec);
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    };

    MatMulV3Spec transA;
    transA.transA = true;
    expectFailure(transA);

    MatMulV3Spec offsetX;
    offsetX.offsetX = 1;
    expectFailure(offsetX);

    MatMulV3Spec opImplMode;
    opImplMode.opImplMode = 0;
    expectFailure(opImplMode);

    MatMulV3Spec x1Rank;
    x1Rank.x1Shape = {32, 64, 1};
    expectFailure(x1Rank);

    MatMulV3Spec x2Rank;
    x2Rank.x2Shape = {64, 64, 1};
    expectFailure(x2Rank);

    MatMulV3Spec x1Dtype;
    x1Dtype.x1Dtype = ge::DT_BF16;
    expectFailure(x1Dtype);

    MatMulV3Spec x2Dtype;
    x2Dtype.x2Dtype = ge::DT_BF16;
    expectFailure(x2Dtype);

    MatMulV3Spec yDtype;
    yDtype.yDtype = ge::DT_FLOAT;
    expectFailure(yDtype);

    MatMulV3Spec x1Format;
    x1Format.x1Format = ge::FORMAT_FRACTAL_NZ;
    expectFailure(x1Format);

    MatMulV3Spec x2Format;
    x2Format.x2Format = ge::FORMAT_FRACTAL_NZ;
    expectFailure(x2Format);

    MatMulV3Spec yFormat;
    yFormat.yFormat = ge::FORMAT_FRACTAL_NZ;
    expectFailure(yFormat);

    MatMulV3Spec kMismatch;
    kMismatch.x2Shape = {32, 64};
    expectFailure(kMismatch);

    MatMulV3Spec zeroM;
    zeroM.m = 0;
    expectFailure(zeroM);

    MatMulV3Spec zeroN;
    zeroN.n = 0;
    expectFailure(zeroN);

    MatMulV3Spec zeroK;
    zeroK.k = 0;
    expectFailure(zeroK);

    MatMulV3Spec biasDtype;
    biasDtype.hasBias = true;
    biasDtype.biasDtype = ge::DT_FLOAT;
    expectFailure(biasDtype);

    MatMulV3Spec biasFormat;
    biasFormat.hasBias = true;
    biasFormat.biasFormat = ge::FORMAT_FRACTAL_NZ;
    expectFailure(biasFormat);

    MatMulV3Spec biasRank;
    biasRank.hasBias = true;
    biasRank.biasShape = {1, 64};
    expectFailure(biasRank);

    MatMulV3Spec biasSize;
    biasSize.hasBias = true;
    biasSize.biasShape = {32};
    expectFailure(biasSize);

    MatMulV3Spec rawCapacity;
    rawCapacity.rawCapacity = 128U;
    expectFailure(rawCapacity);
}

} // namespace
