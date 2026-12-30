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
 * \file test_quant_batch_matmul_v4_kirin_tiling.cpp
 * \brief QuantBatchMatmulV4 KirinX90/Kirin9030 (arch31) S8S4 tiling UT.
 *
 * The platform version map is pinned to Kirin so that both the tiling parse and the arch31 dispatch are
 * exercised regardless of the SoC used to build this UT binary. The arch31 tiling packet is decoded by
 * raw offsets to avoid including op_host headers in the root test.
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
                      "Intrinsic_data_move_out2l1_nd2nz": false, "Intrinsic_mmad": true,
                      "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 1048576,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 1, "cube_core_cnt": 1, "vector_core_cnt": 1,
                      "core_type_list": "CubeCore,VectorCore"}
})";

constexpr const char* KIRIN_9030_HARDWARE_INFO = R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l12bt": false, "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false, "Intrinsic_mmad": true,
                      "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 32768, "L0B_SIZE": 32768, "L0C_SIZE": 65536,
                      "CORE_NUM": 1, "cube_core_cnt": 1, "vector_core_cnt": 1,
                      "core_type_list": "CubeCore,VectorCore"}
})";

constexpr size_t kArch31TilingDataBytes = 40U;
constexpr int64_t kKirinX90L1Size = 1048576;
constexpr int64_t kKirin9030L1Size = 524288;

const std::array<std::pair<const char*, const char*>, 2> KIRIN_PLATFORMS = {
    {{"KirinX90", "3003"}, {"Kirin9030", "3113"}}};

struct KirinPlatformConfig {
    std::map<string, string> socInfos;
    std::map<string, string> aicoreSpec;
    std::map<string, string> intrinsics;
    std::map<string, string> version;
};

struct QBMMV4Spec {
    const char* soc = "KirinX90";
    const char* arch = "3003";
    int64_t m = 64;
    int64_t k = 512;
    int64_t n = 128;
    int64_t groupSize = 128;
    bool hasBias = false;
    bool provideCompileInfo = true;

    std::vector<int64_t> x1Shape;
    std::vector<int64_t> x2Shape;
    std::vector<int64_t> x1ScaleShape;
    std::vector<int64_t> x2ScaleShape;
    std::vector<int64_t> biasShape;
    std::vector<int64_t> yShape;

    ge::DataType x1Dtype = ge::DT_INT8;
    ge::DataType x2Dtype = ge::DT_INT4;
    ge::DataType x1ScaleDtype = ge::DT_FLOAT;
    ge::DataType x2ScaleDtype = ge::DT_UINT64;
    ge::DataType yDtype = ge::DT_FLOAT16;
    ge::DataType biasDtype = ge::DT_FLOAT16;

    ge::Format x1Format = ge::FORMAT_ND;
    ge::Format x2Format = ge::FORMAT_FRACTAL_Z;
    ge::Format x1ScaleFormat = ge::FORMAT_ND;
    ge::Format x2ScaleFormat = ge::FORMAT_ND;
    ge::Format yFormat = ge::FORMAT_ND;
    ge::Format biasFormat = ge::FORMAT_ND;
    size_t rawCapacity = 4096U;
};

struct QBMMV4TilingResult {
    ge::graphStatus parseStatus = ge::GRAPH_FAILED;
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    bool workspaceNull = false;
    size_t workspaceSize = 0;
    size_t dataSize = 0;
    std::array<uint8_t, 256> raw{};

    int32_t ReadInt32(size_t index) const
    {
        int32_t value = 0;
        const size_t offset = index * sizeof(int32_t);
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

void AssignStorageShape(gert::StorageShape& shape, const std::vector<int64_t>& dims)
{
    AppendShape(shape.MutableOriginShape(), dims);
    AppendShape(shape.MutableStorageShape(), dims);
}

const char* HardwareInfoForSoc(const char* soc)
{
    return std::string(soc) == "Kirin9030" ? KIRIN_9030_HARDWARE_INFO : KIRIN_X90_HARDWARE_INFO;
}

void InitKirinPlatform(const char* soc, const char* arch, fe::PlatFormInfos& platform, KirinPlatformConfig& config)
{
    platform.Init();
    GetPlatFormInfos(HardwareInfoForSoc(soc), config.socInfos, config.aicoreSpec, config.intrinsics);
    config.version = {{"Short_SoC_version", soc}, {"NpuArch", arch}};
    platform.SetPlatformRes("SoCInfo", config.socInfos);
    platform.SetPlatformRes("AICoreSpec", config.aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", config.intrinsics);
    platform.SetPlatformRes("version", config.version);
}

void ApplyPlatformConfig(fe::PlatFormInfos* platformInfo, KirinPlatformConfig& config)
{
    if (platformInfo == nullptr) {
        return;
    }
    platformInfo->SetPlatformRes("SoCInfo", config.socInfos);
    platformInfo->SetPlatformRes("AICoreSpec", config.aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");
    platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", config.intrinsics);
    platformInfo->SetPlatformRes("version", config.version);
}

QBMMV4TilingResult RunQBMMV4Tiling(const QBMMV4Spec& spec)
{
    QBMMV4TilingResult result;
    const std::string opType = "QuantBatchMatmulV4";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return result;
    }

    const int64_t groupNum = (spec.k + spec.groupSize - 1) / (spec.groupSize > 0 ? spec.groupSize : 1);
    const std::vector<int64_t> x1Dims = spec.x1Shape.empty() ? std::vector<int64_t>{spec.m, spec.k} : spec.x1Shape;
    const std::vector<int64_t> x2Dims = spec.x2Shape.empty() ? std::vector<int64_t>{spec.k / 64, spec.n / 16, 16, 64} :
                                                               spec.x2Shape;
    const std::vector<int64_t> x1ScaleDims = spec.x1ScaleShape.empty() ? std::vector<int64_t>{spec.m} :
                                                                         spec.x1ScaleShape;
    const std::vector<int64_t> x2ScaleDims = spec.x2ScaleShape.empty() ? std::vector<int64_t>{groupNum, spec.n} :
                                                                         spec.x2ScaleShape;
    const std::vector<int64_t> biasDims = spec.biasShape.empty() ? std::vector<int64_t>{spec.n} : spec.biasShape;
    const std::vector<int64_t> yDims = spec.yShape.empty() ? std::vector<int64_t>{spec.m, spec.n} : spec.yShape;

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape biasShape;
    gert::StorageShape x1ScaleShape;
    gert::StorageShape x2ScaleShape;
    gert::StorageShape yShape;
    AssignStorageShape(x1Shape, x1Dims);
    AssignStorageShape(x2Shape, x2Dims);
    AssignStorageShape(biasShape, biasDims);
    AssignStorageShape(x1ScaleShape, x1ScaleDims);
    AssignStorageShape(x2ScaleShape, x2ScaleDims);
    AssignStorageShape(yShape, yDims);

    fe::PlatFormInfos platform;
    KirinPlatformConfig config;
    InitKirinPlatform(spec.soc, spec.arch, platform, config);

    const char* hardwareInfo = HardwareInfoForSoc(spec.soc);
    std::array<uint64_t, 64> compileInfo{};
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({reinterpret_cast<void*>(const_cast<char*>(hardwareInfo)),
                                     reinterpret_cast<void*>(&platform)})
                            .Outputs({compileInfo.data()})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr) {
        return result;
    }
    ApplyPlatformConfig(parseContext->GetPlatformInfo(), config);
    result.parseStatus = opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>());

    auto rawTilingData = gert::TilingData::CreateCap(spec.rawCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (rawTilingData == nullptr || workspace == nullptr) {
        return result;
    }

    const std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(spec.groupSize)},
        {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(spec.groupSize)}};

    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(10, 1)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, spec.hasBias ? &biasShape : nullptr, &x1ScaleShape, &x2ScaleShape, nullptr,
                      nullptr, nullptr, nullptr, nullptr})
        .OutputShapes({&yShape})
        .NodeAttrs(attrs)
        .NodeInputTd(0, spec.x1Dtype, spec.x1Format, spec.x1Format)
        .NodeInputTd(1, spec.x2Dtype, spec.x2Format, spec.x2Format)
        .NodeInputTd(2, spec.biasDtype, spec.biasFormat, spec.biasFormat)
        .NodeInputTd(3, spec.x1ScaleDtype, spec.x1ScaleFormat, spec.x1ScaleFormat)
        .NodeInputTd(4, spec.x2ScaleDtype, spec.x2ScaleFormat, spec.x2ScaleFormat)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, spec.yDtype, spec.yFormat, spec.yFormat)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(rawTilingData.get())
        .Workspace(workspace);
    faker.CompileInfo(compileInfo.data());
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    if (!spec.provideCompileInfo) {
        // The SDK context builder requires non-null compile info metadata; clear the runtime slot to
        // exercise the platform-based dispatch fallback.
        const auto* nodeInfo = context->GetComputeNodeInfo();
        if (nodeInfo == nullptr) {
            return result;
        }
        const size_t compileInfoIndex = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum();
        holder.GetContext<gert::KernelContext>()->MutableInput(compileInfoIndex)->Set(nullptr, nullptr);
    }
    ApplyPlatformConfig(context->GetPlatformInfo(), config);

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

void ExpectArch31Tiling(const QBMMV4TilingResult& result, uint32_t expectedKey, int32_t expectedM, int32_t expectedN,
                        int32_t expectedK, int32_t expectedGroupSize, int32_t expectedTileM, int32_t expectedTileN,
                        int32_t expectedHasBias, int32_t expectedL1Size, int32_t expectedKChunk)
{
    ASSERT_EQ(result.parseStatus, ge::GRAPH_SUCCESS);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, expectedKey);
    EXPECT_EQ(result.blockDim, 1U);
    EXPECT_FALSE(result.workspaceNull);
    EXPECT_EQ(result.workspaceSize, 0U);
    ASSERT_EQ(result.dataSize, kArch31TilingDataBytes);
    EXPECT_EQ(result.ReadInt32(0), expectedM);
    EXPECT_EQ(result.ReadInt32(1), expectedN);
    EXPECT_EQ(result.ReadInt32(2), expectedK);
    EXPECT_EQ(result.ReadInt32(3), expectedGroupSize);
    EXPECT_EQ(result.ReadInt32(4), expectedTileM);
    EXPECT_EQ(result.ReadInt32(5), expectedTileN);
    EXPECT_EQ(result.ReadInt32(6), 1);
    EXPECT_EQ(result.ReadInt32(7), expectedHasBias);
    EXPECT_EQ(result.ReadInt32(8), expectedL1Size);
    EXPECT_EQ(result.ReadInt32(9), expectedKChunk);
}

TEST(QuantBatchMatmulV4KirinTiling, M1PathSelectsKChunkByPlatformL0B)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 1;
        spec.k = 512;
        spec.n = 128;
        spec.groupSize = 128;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 1U, 1, 128, 512, 128, 1, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size,
                           isX90 ? 512 : 256);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, M1PathWithGroupSize256)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 1;
        spec.k = 256;
        spec.n = 256;
        spec.groupSize = 256;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 1U, 1, 256, 256, 256, 1, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size, 256);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, M64PathSelectsKChunkByPlatformL0B)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 64;
        spec.k = 512;
        spec.n = 128;
        spec.groupSize = 128;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 2U, 64, 128, 512, 128, 64, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size,
                           isX90 ? 512 : 256);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, M64PathWithBiasAndNarrowN)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 64;
        spec.k = 128;
        spec.n = 16;
        spec.groupSize = 128;
        spec.hasBias = true;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 2U, 64, 16, 128, 128, 64, 16, 1, isX90 ? kKirinX90L1Size : kKirin9030L1Size, 128);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, M64PathAcceptsRank3X1AndY)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 64;
        spec.k = 512;
        spec.n = 128;
        spec.groupSize = 128;
        spec.x1Shape = {1, 64, 512};
        spec.yShape = {1, 64, 128};
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 2U, 64, 128, 512, 128, 64, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size,
                           isX90 ? 512 : 256);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, GeneralPathSelectsFullTileWhenMNot64)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 96;
        spec.k = 128;
        spec.n = 512;
        spec.groupSize = 128;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 0U, 96, 512, 128, 128, 64, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size, 0);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, GeneralPathSelectsMatchingMWhenLessThan64)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.m = 32;
        spec.k = 128;
        spec.n = 256;
        spec.groupSize = 256;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 0U, 32, 256, 128, 256, 32, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size, 0);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, DispatchesWithNullCompileInfo)
{
    for (const auto& platform : KIRIN_PLATFORMS) {
        SCOPED_TRACE(platform.first);
        QBMMV4Spec spec;
        spec.soc = platform.first;
        spec.arch = platform.second;
        spec.provideCompileInfo = false;
        const bool isX90 = std::string(platform.first) == "KirinX90";
        const auto result = RunQBMMV4Tiling(spec);
        ExpectArch31Tiling(result, 2U, 64, 128, 512, 128, 64, 128, 0, isX90 ? kKirinX90L1Size : kKirin9030L1Size,
                           isX90 ? 512 : 256);
    }
}

TEST(QuantBatchMatmulV4KirinTiling, RejectsUnsupportedInputsAndAttributes)
{
    auto expectFailure = [](const QBMMV4Spec& spec, int expectedLine) {
        const auto result = RunQBMMV4Tiling(spec);
        EXPECT_EQ(result.parseStatus, ge::GRAPH_SUCCESS) << "line " << expectedLine;
        EXPECT_EQ(result.status, ge::GRAPH_FAILED) << "line " << expectedLine;
    };

    {
        QBMMV4Spec spec;
        spec.x1Format = ge::FORMAT_FRACTAL_NZ;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1Dtype = ge::DT_FLOAT16;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Format = ge::FORMAT_ND;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1ScaleDtype = ge::DT_FLOAT16;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1ScaleFormat = ge::FORMAT_FRACTAL_NZ;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2ScaleDtype = ge::DT_FLOAT;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2ScaleFormat = ge::FORMAT_FRACTAL_NZ;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.yDtype = ge::DT_FLOAT;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.yFormat = ge::FORMAT_FRACTAL_NZ;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.hasBias = true;
        spec.biasDtype = ge::DT_FLOAT;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.hasBias = true;
        spec.biasFormat = ge::FORMAT_FRACTAL_NZ;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.groupSize = 64;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1Shape = {1, 1, 64, 512};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1Shape = {2, 64, 512};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Shape = {8, 8, 16};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Shape = {8, 8, 8, 64};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Shape = {8, 8, 16, 32};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Shape = {4, 8, 16, 64};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.m = 0;
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2Shape = {8, 0, 16, 64};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.k = 0;
        spec.x1Shape = {64, 0};
        spec.x2Shape = {0, 8, 16, 64};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x1ScaleShape = {65};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2ScaleShape = {5, 128};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.x2ScaleShape = {4 * 128};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.hasBias = true;
        spec.biasShape = {127};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.yShape = {65, 128};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.yShape = {2, 64, 128};
        expectFailure(spec, __LINE__);
    }
    {
        QBMMV4Spec spec;
        spec.rawCapacity = 16U;
        expectFailure(spec, __LINE__);
    }
}

} // namespace
