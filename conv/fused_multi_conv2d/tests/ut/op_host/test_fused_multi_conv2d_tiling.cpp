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
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_info.h"
#include "test_cube_util.h"
#include "../../../op_host/fused_multi_conv2d_attrs.h"
#include "../../../op_kernel/arch35/fused_multi_conv2d_geometry.h"
#include "../../../op_kernel/fused_multi_conv2d_tiling_key.h"
#include "../../../../../common/src/op_host/bank_mgr/configuration.h"

namespace {
struct alignas(8) TilingBlob {
#define DECLARE_FIELD(member, name) uint32_t name;
    FC2D_FLAT_FIELDS(DECLARE_FIELD)
#undef DECLARE_FIELD
    uint32_t blockDim;                 // 实际参与计算的核数
    uint32_t fixedShift1, fixedShift2; // 每层定点定标参数
    uint32_t hasBias1, hasBias2;       // 每层偏置使能
    uint32_t relu1, relu2;             // 每层 ReLU 使能
    uint32_t offsetX1, offsetX2;       // 每层输入量化零点
};
static_assert(sizeof(TilingBlob) == 408);

struct TilingInvocation {
    ge::DataType xType = ge::DT_FLOAT16;               // 输入数据类型
    ge::DataType weightType = ge::DT_FLOAT16;          // 权重数据类型
    ge::DataType yType = ge::DT_FLOAT16;               // 输出数据类型
    std::vector<int64_t> strides{1, 1, 1, 1};          // 两层 H/W 步长
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0, 0, 0}; // 两层四边补边
    std::vector<int64_t> shifts{0, 0};                 // 两层定点定标参数
    std::vector<int64_t> offsetX{0, 0};                // 两层输入量化零点（offset_x）
    std::vector<int64_t> groups{1, 1};                 // 两层分组数
    int64_t inputHeight = 20;                          // 输入高度
    int64_t inputWidth = 30;                           // 输入宽度
    int64_t kernelHeight1 = 1;                         // 第一层卷积核高度
    int64_t kernelWidth1 = 3;                          // 第一层卷积核宽度
    int64_t kernelHeight2 = 3;                         // 第二层卷积核高度
    int64_t kernelWidth2 = 1;                          // 第二层卷积核宽度
    int64_t inputChannels = 32;                        // 输入通道数
    int64_t intermediateChannels = 32;                 // 第一层输出通道数
    int64_t filterOutputChannels = 2;                  // 第二层卷积核输出通道数
    int64_t outputChannels = 2;                        // 最终输出通道数
    bool cubeVectorFuse = true;                        // Cube/Vector 融合能力
    // 知识库查询不再依赖平台版本串,由 NPU 架构键(融合能力)决定。
};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED; // tiling 返回状态
    uint32_t blockDim = 0;                     // 实际核数
    size_t dataSize = 0;                       // 序列化数据字节数
    uint64_t tilingKey = 0;                    // 执行策略编号
    TilingBlob data{};                         // 序列化的 tiling 数据
};

// 创建存储形状；storage 为物理维度，origin 为逻辑维度，省略时沿用 storage。
gert::StorageShape MakeShape(const std::vector<int64_t>& storage, const std::vector<int64_t>& origin = {})
{
    gert::StorageShape shape;
    for (int64_t dim : storage) {
        shape.MutableStorageShape().AppendDim(dim);
    }
    for (int64_t dim : origin.empty() ? storage : origin) {
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// 构造节点属性；invocation 提供本次测试的类型、几何和定标配置。
std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeTilingAttributes(const TilingInvocation& invocation)
{
    using Ops::NN::AnyValue;
    return {{"bias_mask", AnyValue::CreateFrom<std::vector<bool>>({true, false})},
            {"dtype", AnyValue::CreateFrom<int64_t>(invocation.yType)},
            {"strides", AnyValue::CreateFrom<std::vector<int64_t>>(invocation.strides)},
            {"pads", AnyValue::CreateFrom<std::vector<int64_t>>(invocation.pads)},
            {"dilations", AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1, 1, 1, 1})},
            {"groups", AnyValue::CreateFrom<std::vector<int64_t>>(invocation.groups)},
            {"data_format", AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
            {"offset_x", AnyValue::CreateFrom<std::vector<int64_t>>(invocation.offsetX)},
            {"round_mode", AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
            {"pad_mode", AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
            {"enable_hf32", AnyValue::CreateFrom<std::vector<bool>>({false, false})},
            {"enable_relu", AnyValue::CreateFrom<std::vector<int64_t>>({1, 0})},
            {"ascendc_op_para_size", AnyValue::CreateFrom<int64_t>(2 * 1024 * 1024)},
            {FusedMultiConv2dAttrs::FIXED_SHIFT_ATTR, AnyValue::CreateFrom<std::vector<int64_t>>(invocation.shifts)}};
}

// 执行一次 host tiling 并读取结果；invocation 为测试输入及平台配置，l1Size 可覆盖 L1 预算。
TilingResult RunTiling(const TilingInvocation& invocation, int64_t l1Size = 1048576)
{
    const bool weightIsFp16 = invocation.weightType == ge::DT_FLOAT16;
    const int64_t weightChannelBlock = weightIsFp16 ? 16 : 32;
    auto inputShape = MakeShape({1, invocation.inputChannels, invocation.inputHeight, invocation.inputWidth});
    auto firstFilterShape = MakeShape(
        {invocation.inputChannels / weightChannelBlock * invocation.kernelHeight1 * invocation.kernelWidth1,
         invocation.intermediateChannels / 16, 16, weightChannelBlock},
        {invocation.intermediateChannels, invocation.inputChannels, invocation.kernelHeight1, invocation.kernelWidth1});
    auto secondFilterShape = MakeShape(
        {invocation.intermediateChannels / weightChannelBlock * invocation.kernelHeight2 * invocation.kernelWidth2,
         (invocation.filterOutputChannels + 15) / 16, 16, weightChannelBlock},
        {invocation.filterOutputChannels, invocation.intermediateChannels, invocation.kernelHeight2,
         invocation.kernelWidth2});
    auto firstAuxiliaryShape = MakeShape({invocation.intermediateChannels});
    auto secondAuxiliaryShape = MakeShape({invocation.filterOutputChannels});
    const int64_t intermediateHeight = (invocation.inputHeight + invocation.pads[0] + invocation.pads[1] -
                                        invocation.kernelHeight1) /
                                           invocation.strides[0] +
                                       1;
    const int64_t intermediateWidth = (invocation.inputWidth + invocation.pads[2] + invocation.pads[3] -
                                       invocation.kernelWidth1) /
                                          invocation.strides[1] +
                                      1;
    const int64_t outputHeight = (intermediateHeight + invocation.pads[4] + invocation.pads[5] -
                                  invocation.kernelHeight2) /
                                     invocation.strides[2] +
                                 1;
    const int64_t outputWidth = (intermediateWidth + invocation.pads[6] + invocation.pads[7] -
                                 invocation.kernelWidth2) /
                                    invocation.strides[3] +
                                1;
    auto outputShape = MakeShape({1, invocation.outputChannels, outputHeight, outputWidth});
    const auto attributes = MakeTilingAttributes(invocation);
    const std::string compileInfoText = R"({"hardware_info": {
        "BT_SIZE": 4096, "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": )" +
                                        std::to_string(l1Size) + R"(,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096, "L0C_SIZE": 262144,
        "CORE_NUM": 8, "cube_core_cnt": 8, "vector_core_cnt": 8,
        "core_type_list": "CubeCore,VectorCore"}})";
    std::map<std::string, std::string> socInfo, coreSpec, intrinsics;
    GetPlatFormInfos(compileInfoText.c_str(), socInfo, coreSpec, intrinsics);
    socInfo["cube_vector_combine"] = invocation.cubeVectorFuse ? "fuse" : "split";
    fe::PlatFormInfos platform;
    platform.Init();
    int compileInfo = 0;
    auto tilingBuffer = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    gert::TilingContextFaker faker;
    faker.SetOpType("FusedMultiConv2d")
        .NodeIoNum(5, 1)
        .IrInstanceNum({1, 2, 2, 2, 2})
        .InputShapes({&inputShape, &firstFilterShape, &secondFilterShape, &firstAuxiliaryShape, &secondAuxiliaryShape,
                      &firstAuxiliaryShape, &secondAuxiliaryShape, &firstAuxiliaryShape, &secondAuxiliaryShape})
        .OutputShapes({&outputShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeAttrs(attributes)
        .NodeInputTd(0, invocation.xType, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeInputTd(1, invocation.weightType, ge::FORMAT_NCHW, ge::FORMAT_FRACTAL_Z)
        .NodeInputTd(2, weightIsFp16 ? ge::DT_FLOAT16 : ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, invocation.yType, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .TilingData(tilingBuffer.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfo);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", coreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<std::string, std::string> versionInfo = {{"SoC_version", "MC62CM12AA"},
                                                      {"Short_SoC_version", "MC62CM12AA"}};
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfo);
    const auto* opImplementation = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMultiConv2d");
    EXPECT_NE(opImplementation, nullptr);
    TilingResult result;
    if (opImplementation == nullptr || opImplementation->tiling == nullptr) {
        return result;
    }
    result.status = opImplementation->tiling(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.blockDim = context->GetBlockDim();
        result.dataSize = context->GetRawTilingData()->GetDataSize();
        result.tilingKey = context->GetTilingKey();
        EXPECT_EQ(result.dataSize, sizeof(TilingBlob));
        if (result.dataSize == sizeof(TilingBlob)) {
            std::memcpy(&result.data, context->GetRawTilingData()->GetData(), sizeof(TilingBlob));
        }
        // 合法 overlap 键包含 ring 位与 mid halo 复用位（2304/2816/3328/3840）。
        EXPECT_LE(result.tilingKey, FusedMultiConv2dTilingKey::OVERLAP_MAX | FusedMultiConv2dTilingKey::OVERLAP_REUSE);
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 16U * 1024 * 1024);
    }
    return result;
}
} // namespace

class FusedMultiConv2dTiling : public ::testing::Test {
public:
    static void SetUpTestSuite();
    static void TearDownTestSuite();
};

// 验证四种数据通路的 tiling 字段与固定 ABI。
TEST_F(FusedMultiConv2dTiling, FourDataTypePaths)
{
    for (const auto& types : std::vector<std::vector<ge::DataType>>{{ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
                                                                    {ge::DT_INT8, ge::DT_INT8, ge::DT_INT8},
                                                                    {ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16},
                                                                    {ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16}}) {
        TilingInvocation invocation;
        invocation.xType = types[0];
        invocation.weightType = types[1];
        invocation.yType = types[2];
        const auto result = RunTiling(invocation);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_GE(result.blockDim, 1U);
        EXPECT_LE(result.blockDim, 8U);
        EXPECT_EQ(result.data.blockDim, result.blockDim);
        EXPECT_NE(result.tilingKey, FusedMultiConv2dTilingKey::GENERAL);
        EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(result.data));
        EXPECT_EQ(result.data.elemBytes, types[0] == ge::DT_FLOAT16 ? 2U : 1U);
        EXPECT_EQ(result.data.weightElemBytes, types[1] == ge::DT_FLOAT16 ? 2U : 1U);
        EXPECT_EQ(result.data.midElemBytes, types[1] == ge::DT_FLOAT16 ? 2U : 1U);
        EXPECT_EQ(result.data.kh1, 1U);
        EXPECT_EQ(result.data.kw1, 3U);
        EXPECT_EQ(result.data.kh2, 3U);
        EXPECT_EQ(result.data.kw2, 1U);
        EXPECT_EQ(result.data.cout2, 2U);
        EXPECT_EQ(result.data.ho2, 18U);
        EXPECT_EQ(result.data.wo2, 28U);
        EXPECT_EQ(result.data.fixedShift1, 0U);
        EXPECT_EQ(result.data.fixedShift2, 0U);
        EXPECT_EQ(result.data.hasBias1, 1U);
        EXPECT_EQ(result.data.hasBias2, 0U);
        EXPECT_EQ(result.data.relu1, 1U);
        EXPECT_EQ(result.data.relu2, 0U);
    }
}

// 验证十六种专用策略互不重叠，未满足前提的场景回退到通用路径。
TEST_F(FusedMultiConv2dTiling, ExecutionProfileKeys)
{
    using namespace FusedMultiConv2dTilingKey;
    FusedMultiConv2dShape::FlatGeom geometry{};
    geometry.nwseg = 1;
    for (uint32_t profileMask = 0; profileMask < PROFILE_COUNT; ++profileMask) {
        geometry.l0bPP1 = (profileMask & FIRST_SEGMENTED) != 0;
        geometry.l0bPP2 = (profileMask & SECOND_SEGMENTED) != 0;
        geometry.l0bChunks1 = geometry.l0bPP1 ? 3 : 1;
        geometry.l0bChunks2 = geometry.l0bPP2 ? 2 : 1;
        geometry.l0cStride = (profileMask & FIRST_L0C_PP) != 0 ? 1024 : 0;
        geometry.l0cStride2 = (profileMask & SECOND_L0C_PP) != 0 ? 2048 : 0;
        geometry.w1Stage = (profileMask & WEIGHT1_STAGED) != 0;
        geometry.w2Stage = (profileMask & WEIGHT2_STAGED) != 0;
        geometry.tilesPerChunk1 = 1;
        geometry.tilesPerChunk2 = 1;
        // 共载位由几何状态派生（两层分段双全载即置位），与掩码中的共载位冗余。
        const uint32_t coLoad = ((profileMask & FIRST_SEGMENTED) != 0 && (profileMask & SECOND_SEGMENTED) != 0 &&
                                 (profileMask & WEIGHT1_STAGED) == 0 && (profileMask & WEIGHT2_STAGED) == 0) ?
                                    CO_LOAD :
                                    0U;
        EXPECT_EQ(SelectKey(geometry), 1U + (profileMask & ~CO_LOAD) + coLoad);
    }
    geometry.nwseg = 2;
    EXPECT_EQ(SelectKey(geometry), GENERAL);
    geometry.nwseg = 1;
    geometry.l0bPP1 = 0;
    EXPECT_EQ(SelectKey(geometry), GENERAL);
    geometry.l0bPP1 = 1;
    geometry.l0bPP2 = 0;
    EXPECT_EQ(SelectKey(geometry), GENERAL);
    geometry.l0bPP2 = 1;
    geometry.l0bChunks1 = 1;
    EXPECT_EQ(SelectKey(geometry), GENERAL);
}

// 验证每层私有定标参数及其取值范围。
TEST_F(FusedMultiConv2dTiling, PrivateFixedShift)
{
    TilingInvocation invocation;
    invocation.shifts = {42, 37};
    auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.fixedShift1, 42U);
    EXPECT_EQ(result.data.fixedShift2, 37U);
    for (const auto& shifts : std::vector<std::vector<int64_t>>{{0}, {-1, 0}, {0, 59}}) {
        invocation.shifts = shifts;
        EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
    }
}

// 验证不等步长、非对称补边与分组配置被拒绝。
TEST_F(FusedMultiConv2dTiling, InvalidGeometryAndGroups)
{
    TilingInvocation invocation;
    invocation.strides = {1, 2, 1, 1};
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
    invocation.strides = {1, 1, 1, 1};
    invocation.pads = {1, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
    invocation.pads.assign(8, 0);
    invocation.groups = {1, 2};
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
}

// 验证输出不匹配和不支持的平台能力被拒绝。
TEST_F(FusedMultiConv2dTiling, InvalidOutputAndPlatform)
{
    TilingInvocation invocation;
    invocation.outputChannels = 16;
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
    invocation.outputChannels = 2;
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_SUCCESS);
    invocation.cubeVectorFuse = false;
    EXPECT_EQ(RunTiling(invocation).status, ge::GRAPH_FAILED);
}

// 验证 K 分块兼顾 L0B ping/pong，并保留可整套常驻的权重。
TEST_F(FusedMultiConv2dTiling, KTileAndL0bReuse)
{
    TilingInvocation invocation;
    invocation.xType = ge::DT_INT8;
    invocation.weightType = ge::DT_INT8;
    invocation.yType = ge::DT_INT8;
    invocation.inputChannels = 512;
    invocation.intermediateChannels = 512;
    auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);

    EXPECT_EQ(result.data.tileK1, 64U);
    EXPECT_EQ(result.data.mMax1, 112U); // overlap 布局选 hb=2，band 位置上限 112
    EXPECT_EQ(result.data.l0bPP1, 1U);

    invocation.xType = ge::DT_FLOAT16;
    invocation.yType = ge::DT_FLOAT16;
    invocation.inputChannels = 64;
    invocation.intermediateChannels = 256;
    result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);

    EXPECT_EQ(result.data.tileK1, 96U);
    EXPECT_EQ(result.data.l0bChunks1, 1U);
    EXPECT_EQ(result.data.l0bPP1, 0U);
}

// 验证宽图分块减少 K 指令发射，并保持每块操作数和累加器容量合法。
TEST_F(FusedMultiConv2dTiling, ComputeTileDispatchAndCapacity)
{
    using namespace FusedMultiConv2dShape;
    TilingInvocation invocation;
    invocation.weightType = ge::DT_INT8;
    invocation.inputChannels = 64;
    invocation.intermediateChannels = 96;
    invocation.inputWidth = 112;
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);

    FlatGeom geometry{};
#define COPY_FIELD(member, name) geometry.member = result.data.name;
    FC2D_FLAT_FIELDS(COPY_FIELD)
#undef COPY_FIELD
    const int minimumK = MaxI(geometry.c0, geometry.weightC0);
    const int baselineMMax = L0A_SLOT_BYTES / (minimumK * geometry.elemBytes) / MMAD_M0 * MMAD_M0;
    ASSERT_LE(baselineMMax * Align(geometry.cout1, MMAD_M0), 256 * 1024 / 4);
    int baselineDispatches = 0, selectedDispatches = 0;
    for (int bandIndex = 0; bandIndex < geometry.nchunk; ++bandIndex) {
        for (int segmentIndex = 0; segmentIndex < geometry.nwseg; ++segmentIndex) {
            BandLite band;
            MakeBandLite(geometry, bandIndex, segmentIndex, band);
            baselineDispatches += MakeTileSpec(band.conv1MPerBand, baselineMMax, 1).n * geometry.k1 / minimumK;
            selectedDispatches += band.conv1Tile.n * geometry.k1 / geometry.tileK1;
            for (int tileIndex = 0; tileIndex < band.conv1Tile.n; ++tileIndex) {
                const int alignedRows = Align(TileRows(band.conv1Tile, tileIndex), MMAD_M0);
                EXPECT_LE(alignedRows * geometry.tileK1 * geometry.elemBytes, L0A_SLOT_BYTES);
                EXPECT_LE(alignedRows * Align(geometry.cout1, MMAD_M0), 256 * 1024 / 4);
            }
        }
    }
    EXPECT_LE(selectedDispatches, baselineDispatches);
}

// 验证两层独立选择 L0C 双槽，容量不足时保留单槽。
TEST_F(FusedMultiConv2dTiling, IndependentAccumulatorSlots)
{
    using namespace FusedMultiConv2dShape;
    TilingInvocation invocation;
    invocation.xType = ge::DT_INT8;
    invocation.weightType = ge::DT_INT8;
    invocation.yType = ge::DT_INT8;
    invocation.inputChannels = 512;
    invocation.intermediateChannels = 512;
    constexpr uint32_t accumulatorCapacity = 256 * 1024 / sizeof(int32_t);
    for (int64_t outputChannels : {2, 512}) {
        invocation.filterOutputChannels = outputChannels;
        invocation.outputChannels = outputChannels;
        const auto result = RunTiling(invocation);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        const auto& data = result.data;

        const uint32_t firstElements = Align(data.mMax1, MMAD_M0) * Align(data.cout1, MMAD_M0);
        const uint32_t secondElements = Align(data.mMax2, MMAD_M0) * Align(data.cout2, MMAD_M0);
        EXPECT_EQ(data.l0cStride, 0U);
        EXPECT_EQ(data.midBufferCount, 2U); // 两档均走 overlap 布局
        if (outputChannels == 2) {
            EXPECT_EQ(data.l0cStride2, secondElements);
        } else {
            // mMax2 收缩后双槽可容纳，第二层保留独立双槽。
            EXPECT_EQ(data.l0cStride2, secondElements);
            EXPECT_LE(2 * secondElements, accumulatorCapacity);
        }
        EXPECT_GE(data.l0cElems, data.l0cStride + firstElements);
        EXPECT_GE(data.l0cElems, data.l0cStride2 + secondElements);
        EXPECT_LE(data.l0cElems, accumulatorCapacity);
    }
}

// 验证跨行带的共用 L0C 双槽保持发射次数，并保留私有定标参数。
TEST_F(FusedMultiConv2dTiling, SharedAccumulatorSlotsAcrossBands)
{
    using namespace FusedMultiConv2dShape;
    TilingInvocation invocation;
    invocation.weightType = ge::DT_INT8;
    invocation.inputChannels = 64;
    invocation.intermediateChannels = 96;
    invocation.filterOutputChannels = invocation.outputChannels = 96;
    invocation.inputHeight = 448;
    invocation.inputWidth = 224;
    invocation.kernelHeight1 = invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = invocation.kernelWidth2 = 3;
    invocation.strides = {2, 2, 1, 1};
    invocation.pads.assign(8, 1);
    invocation.shifts = {13, 0};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;

    EXPECT_GT(data.chunksPerCore, 1U);
    // conv1 stride=2 现参与 mid halo 复用：slide-safe 的 band 高只有 hb=1/2（Kh2=3 时
    // midRows%advance==0 ⇔ (Kh2-1)%hb==0），故重排为 hb=2 并把 mid 环撑到 9 槽走干净滑动；
    // conv1 增量按 mid 行推进、与 stride1 无关。原无复用调优档为 hb=4/key=256，此档需上板验证。
    EXPECT_EQ(data.hb, 2U);
    EXPECT_EQ(data.nwseg, 1U);
    EXPECT_EQ(data.tileK1, 32U);
    EXPECT_EQ(data.tileK2, 96U);
    EXPECT_EQ(data.mMax1, 448U);
    EXPECT_EQ(data.mMax2, 224U);
    EXPECT_EQ(data.midBufferCount, 9U); // 复用：按剩余 L1 撑大 mid 环减少组边界整窗重算
    EXPECT_EQ(data.l0cStride, 0U);
    EXPECT_EQ(data.l0cStride2, 21504U);
    EXPECT_EQ(data.l0cElems, 43008U);
    EXPECT_LE(data.l0cElems, 256U * 1024 / sizeof(int32_t));
    EXPECT_EQ(result.tilingKey, 2304U); // OVERLAP_BASE(256) | OVERLAP_REUSE(2048)
    EXPECT_EQ(data.fixedShift1, 13U);
    EXPECT_EQ(data.fixedShift2, 0U);
    const int intermediatePositions = data.midRows * data.wo1;
    const int previousDispatches = MakeTileSpec(intermediatePositions, 512, 1).n * data.k1 / 32;
    const int selectedDispatches = MakeTileSpec(intermediatePositions, data.mMax1, 1).n * data.k1 / data.tileK1;
    EXPECT_EQ(selectedDispatches, previousDispatches);
}

// resident-both：两层整套权重（对齐后和 <= L0B 64KB）时，overlap 路径选两层各 1 段、不 ping/pong，
// L0B 视图 = conv1+conv2 两套拼接，供 kernel 一次装入后按 tileK×alignedCout 偏移直接 MMAD。
TEST_F(FusedMultiConv2dTiling, ResidentBothWeightsInL0b)
{
    using namespace FusedMultiConv2dShape;
    TilingInvocation invocation;
    invocation.weightType = ge::DT_INT8;
    invocation.inputChannels = 64;
    invocation.intermediateChannels = 32;
    invocation.filterOutputChannels = invocation.outputChannels = 32;
    invocation.inputHeight = 448;
    invocation.inputWidth = 224;
    invocation.kernelHeight1 = invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = invocation.kernelWidth2 = 3;
    invocation.strides = {2, 2, 1, 1};
    invocation.pads.assign(8, 1);
    invocation.shifts = {13, 0};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;
    // 整套两层权重元素数（int8，weightBytes=1）：Align(cout,16)*cin*kh*kw。
    const uint32_t w1 = (uint32_t)data.alignedCout1 * 64U * 3U * 3U;
    const uint32_t w2 = (uint32_t)data.alignedCout2 * 32U * 3U * 3U;
    ASSERT_LE((long long)w1 + (long long)w2, 64LL * 1024);                     // 前提：两层整套和放得进 L0B
    EXPECT_NE(result.tilingKey & FusedMultiConv2dTilingKey::OVERLAP_BASE, 0U); // 走 overlap 系
    // resident-both 不能把该形状原本会走的 mid halo 复用（REUSE）挤掉：整权常驻 L0B 与 mid 环复用
    // 必须并存（key 应保留 OVERLAP_REUSE，而非退化到 256 的非复用全窗 Run 路径）。
    EXPECT_NE(result.tilingKey & FusedMultiConv2dTilingKey::OVERLAP_REUSE, 0U);
    EXPECT_EQ(data.l0bChunks1, 1U);
    EXPECT_EQ(data.l0bChunks2, 1U);
    EXPECT_EQ(data.l0bPP1, 0U);
    EXPECT_EQ(data.l0bPP2, 0U);
    EXPECT_EQ(data.l0bElems, w1 + w2);
}

// ---------------------------------------------------------------------------
// 知识库命中测试环境:在任何用例(以及知识库配置首次初始化)之前,设置 TUNE_BANK_PATH
// 并落一个调优条目。条目形状 ho2=23(hin=25)为本用例独有;tileK2=32 为调优标记
// (在线计算该形状会得到 tileK2=96/tilesPerChunk2=1),用于证明结果来自知识库。
// ---------------------------------------------------------------------------
struct KnowledgeBankFixture {
    static void SetUp()
    {
        const char* previous = ::getenv("TUNE_BANK_PATH");
        hadTuneBankPath_ = (previous != nullptr);
        if (hadTuneBankPath_) {
            previousTuneBankPath_ = previous;
        }
        char dirTemplate[] = "/tmp/fmc2d_kb_ut_XXXXXX";
        const char* createdDir = ::mkdtemp(dirTemplate);
        root_ = (createdDir != nullptr) ? createdDir : "/tmp/fmc2d_kb_ut_fallback";
        const std::string socDir = root_ + "/MC62CM12AA";
        const std::string bankDir = socDir + "/unified_bank";
        ::mkdir(root_.c_str(), 0755);
        ::mkdir(socDir.c_str(), 0755);
        ::mkdir(bankDir.c_str(), 0755);
        const std::string bankFile = bankDir + "/MC62CM12AA_8_AiCore_FusedMultiConv2d_runtime_kb.json";
        std::ofstream out(bankFile.c_str(), std::ios::trunc);
        // FMC2D_KB_SAMPLE 指向外部条目文件时优先采用(单行 JSON,可用 tiling_sim 工具生成),
        // 用于验证外部生成条目的端到端命中;缺省落内置条目。
        const char* sample = ::getenv("FMC2D_KB_SAMPLE");
        if (sample != nullptr && ::access(sample, R_OK) == 0) {
            std::ifstream in(sample, std::ios::in);
            out << in.rdbuf();
        } else {
            out << KB_ENTRY_LINE << "\n";
            out << KB_REUSE_ENTRY_LINE << "\n";
            out << KB_REUSE_FP16_ENTRY_LINE << "\n";
        }
        out.close();
        ::setenv("TUNE_BANK_PATH", root_.c_str(), 1);
        RuntimeKb::Configuration::Instance().Finalize();
    }

    static void TearDown()
    {
        if (hadTuneBankPath_) {
            ::setenv("TUNE_BANK_PATH", previousTuneBankPath_.c_str(), 1);
        } else {
            ::unsetenv("TUNE_BANK_PATH");
        }
        RuntimeKb::Configuration::Instance().Finalize();
        const std::string socDir = root_ + "/MC62CM12AA";
        const std::string bankDir = socDir + "/unified_bank";
        const std::string bankFile = bankDir + "/MC62CM12AA_8_AiCore_FusedMultiConv2d_runtime_kb.json";
        std::remove(bankFile.c_str());
        ::rmdir(bankDir.c_str());
        ::rmdir(socDir.c_str());
        ::rmdir(root_.c_str());
    }

    static const char* KB_ENTRY_LINE;
    static const char* KB_REUSE_ENTRY_LINE;
    static const char* KB_REUSE_FP16_ENTRY_LINE;
    static std::string root_;
    static bool hadTuneBankPath_;
    static std::string previousTuneBankPath_;
};

std::string KnowledgeBankFixture::root_;
bool KnowledgeBankFixture::hadTuneBankPath_ = false;
std::string KnowledgeBankFixture::previousTuneBankPath_;

void FusedMultiConv2dTiling::SetUpTestSuite() { KnowledgeBankFixture::SetUp(); }

void FusedMultiConv2dTiling::TearDownTestSuite() { KnowledgeBankFixture::TearDown(); }

const char* KnowledgeBankFixture::KB_ENTRY_LINE =
    R"({"id":1,"info_dict":{"xDtype":1,"fDtype":1,"yDtype":1,"xN":1,"xC":32,"xH":25,"xW":30,"cout1":32,"cout2":2,"kh1":1,"kw1":3,"kh2":3,"kw2":1,"strideH1":1,"strideW1":1,"strideH2":1,"strideW2":1,"padTop1":0,"padBottom1":0,"padLeft1":0,"padRight1":0,"padTop2":0,"padBottom2":0,"padLeft2":0,"padRight2":0,"groups1":1,"groups2":1,"biasFlag1":true,"biasFlag2":false,"reluFlag1":true,"reluFlag2":false},"knowledge":{"batch":1,"cin":32,"hin":25,"win":30,"cout1":32,"cout2":2,"kh1":1,"kw1":3,"kh2":3,"kw2":1,"stride1":1,"stride2":1,"padH1":0,"padW1":0,"padH2":0,"padW2":0,"elemBytes":2,"weightElemBytes":2,"midElemBytes":2,"biasElemBytes":2,"c0":16,"weightC0":16,"midC0":16,"ho1":25,"wo1":28,"ho2":23,"wo2":28,"k1":96,"k2":96,"hb":1,"nchunk":23,"wseg":28,"nwseg":1,"chunkTotal":23,"chunksPerCore":3,"midRows":3,"mMax1":80,"mMax2":16,"tileK1":96,"tileK2":32,"l0bChunks1":1,"l0bChunkK1":96,"tilesPerChunk1":1,"l0bChunks2":1,"l0bChunkK2":96,"tilesPerChunk2":3,"l0bPP1":0,"l0bPP2":0,"l0bSlot1Elems":0,"l0bSlot2Elems":0,"l0bElems":4608,"l0cElems":5120,"l0cStride":2560,"l0cStride2":256,"w1Stage":0,"w2Stage":0,"fmAddr":0,"fmElems":2688,"midAddr":5632,"midElems":2688,"w1Addr":11264,"w1Elems":3072,"w2Addr":17408,"w2Elems":1536,"b1Addr":20480,"b2Addr":20992,"dq2Addr":21504,"q1Addr":21504,"q2Addr":21504,"xPlane":24000,"yPlane":1288,"yPlaneM":644,"alignedCout1":32,"alignedCout2":16,"w1SegElems":3072,"w2SegElems":1536,"conv2TileN":2,"conv2TileBase":14,"conv2TileExtra":0,"rowsPerRun":1,"mRun":28,"nRun":1,"fmBufferCount":1,"midBufferCount":1,"blockDim":8},"op":"FusedMultiConv2d","version":0})";

const char* KnowledgeBankFixture::KB_REUSE_ENTRY_LINE =
    R"({"id":6,"info_dict":{"xDtype":2,"fDtype":2,"yDtype":2,"xN":1,"xC":96,"xH":64,"xW":32,"cout1":64,"cout2":64,"kh1":3,"kw1":3,"kh2":3,"kw2":3,"strideH1":1,"strideW1":1,"strideH2":1,"strideW2":1,"padTop1":1,"padBottom1":1,"padLeft1":1,"padRight1":1,"padTop2":1,"padBottom2":1,"padLeft2":1,"padRight2":1,"groups1":1,"groups2":1,"biasFlag1":true,"biasFlag2":false,"reluFlag1":true,"reluFlag2":false},"knowledge":{"batch":1,"cin":96,"hin":64,"win":32,"cout1":64,"cout2":64,"kh1":3,"kw1":3,"kh2":3,"kw2":3,"stride1":1,"stride2":1,"padH1":1,"padW1":1,"padH2":1,"padW2":1,"elemBytes":1,"weightElemBytes":1,"midElemBytes":1,"biasElemBytes":4,"c0":32,"weightC0":32,"midC0":32,"ho1":64,"wo1":32,"ho2":64,"wo2":32,"k1":864,"k2":576,"hb":4,"nchunk":16,"wseg":32,"nwseg":1,"chunkTotal":16,"chunksPerCore":4,"midRows":6,"mMax1":192,"mMax2":128,"tileK1":96,"tileK2":192,"l0bChunks1":3,"l0bChunkK1":288,"tilesPerChunk1":3,"l0bChunks2":3,"l0bChunkK2":192,"tilesPerChunk2":1,"l0bPP1":1,"l0bPP2":1,"l0bSlot1Elems":18432,"l0bSlot2Elems":12288,"l0bElems":36864,"l0cElems":24576,"l0cStride":12288,"l0cStride2":12288,"w1Stage":0,"w2Stage":0,"fmAddr":0,"fmElems":24576,"midAddr":49152,"midElems":12288,"w1Addr":98304,"w1Elems":55296,"w2Addr":153600,"w2Elems":36864,"b1Addr":190464,"b2Addr":190976,"dq2Addr":191488,"q1Addr":191488,"q2Addr":192000,"xPlane":196608,"yPlane":131072,"yPlaneM":2048,"alignedCout1":64,"alignedCout2":64,"w1SegElems":18432,"w2SegElems":12288,"conv2TileN":1,"conv2TileBase":128,"conv2TileExtra":0,"rowsPerRun":4,"fmBufferCount":2,"midBufferCount":4,"mRun":128,"nRun":1,"conv1MPerBandInt":192,"conv1TileNInt":1,"conv1TileBaseInt":192,"conv1TileExtraInt":0,"incConv1M":128,"incConv1TileN":1,"incConv1TileBase":128,"incConv1TileExtra":0,"blockDim":4},"op":"FusedMultiConv2d","version":0})";

const char* KnowledgeBankFixture::KB_REUSE_FP16_ENTRY_LINE =
    R"({"id":22,"info_dict":{"xDtype":1,"fDtype":1,"yDtype":1,"xN":1,"xC":32,"xH":576,"xW":224,"cout1":64,"cout2":128,"kh1":3,"kw1":3,"kh2":3,"kw2":3,"strideH1":2,"strideW1":2,"strideH2":2,"strideW2":2,"padTop1":1,"padBottom1":1,"padLeft1":1,"padRight1":1,"padTop2":1,"padBottom2":1,"padLeft2":1,"padRight2":1,"groups1":1,"groups2":1,"biasFlag1":true,"biasFlag2":false,"reluFlag1":true,"reluFlag2":false},"knowledge":{"batch":1,"cin":32,"hin":576,"win":224,"cout1":64,"cout2":128,"kh1":3,"kw1":3,"kh2":3,"kw2":3,"stride1":2,"stride2":2,"padH1":1,"padW1":1,"padH2":1,"padW2":1,"elemBytes":2,"weightElemBytes":2,"midElemBytes":2,"biasElemBytes":2,"c0":16,"weightC0":16,"midC0":16,"ho1":288,"wo1":112,"ho2":144,"wo2":56,"k1":288,"k2":576,"hb":4,"nchunk":36,"wseg":56,"nwseg":1,"chunkTotal":36,"chunksPerCore":9,"midRows":9,"mMax1":1008,"mMax2":224,"tileK1":16,"tileK2":64,"l0bChunks1":2,"l0bChunkK1":144,"tilesPerChunk1":9,"l0bChunks2":9,"l0bChunkK2":64,"tilesPerChunk2":1,"l0bPP1":1,"l0bPP2":1,"l0bSlot1Elems":9216,"l0bSlot2Elems":8192,"l0bElems":18432,"l0cElems":64512,"l0cStride":0,"l0cStride2":28672,"w1Stage":0,"w2Stage":1,"fmAddr":0,"fmElems":136192,"midAddr":544768,"midElems":64512,"w1Addr":931840,"w1Elems":18432,"w2Addr":968704,"w2Elems":16384,"b1Addr":1001472,"b2Addr":1001984,"dq2Addr":1002496,"q1Addr":1002496,"q2Addr":1002496,"xPlane":4128768,"yPlane":1032192,"yPlaneM":8064,"alignedCout1":64,"alignedCout2":128,"w1SegElems":9216,"w2SegElems":8192,"conv2TileN":1,"conv2TileBase":224,"conv2TileExtra":0,"rowsPerRun":4,"fmBufferCount":2,"midBufferCount":3,"mRun":224,"nRun":1,"conv1MPerBandInt":1008,"conv1TileNInt":1,"conv1TileBaseInt":1008,"conv1TileExtraInt":0,"incConv1M":896,"incConv1TileN":1,"incConv1TileBase":896,"incConv1TileExtra":0,"blockDim":4},"op":"FusedMultiConv2d","version":0})";

// 验证知识库命中:ho2=23 形状的调优条目被直接下发,跳过在线分块搜索;
// 其余形状(见 FourDataTypePaths 等)未命中时回退在线路径,行为不变。
TEST_F(FusedMultiConv2dTiling, KnowledgeBankHit)
{
    TilingInvocation invocation;
    invocation.inputHeight = 25; // ho1=25 → ho2=23,与预置条目匹配
    invocation.offsetX = {0, 0};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;
    EXPECT_EQ(data.offsetX1, 0U);
    EXPECT_EQ(data.offsetX2, 0U);
    // 调优标记:在线计算得到 tileK2=96/tilesPerChunk2=1/mMax2=28,命中条目为 32/3/16。
    EXPECT_EQ(data.tileK2, 32U);
    EXPECT_EQ(data.tilesPerChunk2, 3U);
    EXPECT_EQ(data.mMax2, 16U);
    // 任务划分与条目一致。
    EXPECT_EQ(data.hb, 1U);
    EXPECT_EQ(data.nchunk, 23U);
    EXPECT_EQ(data.nwseg, 1U);
    EXPECT_EQ(data.chunkTotal, 23U);
    EXPECT_EQ(data.chunksPerCore, 3U);
    EXPECT_EQ(data.blockDim, 8U);
    EXPECT_EQ(result.blockDim, 8U);
    // 执行策略按命中字段重新编码,与序列化内容自洽。
    EXPECT_EQ(result.tilingKey, 13U);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(data));
    EXPECT_EQ(data.blockDim, result.blockDim);
}

// 验证知识库未命中时回退在线路径:同架构键但无对应条目的形状仍按在线结果下发。
TEST_F(FusedMultiConv2dTiling, KnowledgeBankMissFallsBackOnline)
{
    TilingInvocation invocation;
    invocation.offsetX = {0, 0};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.offsetX1, 0U);
    EXPECT_EQ(result.data.offsetX2, 0U);
    EXPECT_EQ(result.data.ho2, 18U);
    EXPECT_EQ(result.data.tileK2, 96U); // 在线选择,非调优标记值
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(result.data));
}

// 验证 midBufferCount>2 的知识库条目命中后保留槽数并落到 REUSE 模板，同时校验 offset_x 下发。
TEST_F(FusedMultiConv2dTiling, KnowledgeBankReuseHit)
{
    TilingInvocation invocation;
    invocation.xType = ge::DT_INT8;
    invocation.weightType = ge::DT_INT8;
    invocation.yType = ge::DT_INT8;
    invocation.inputChannels = 96;
    invocation.intermediateChannels = 64;
    invocation.filterOutputChannels = 64;
    invocation.outputChannels = 64;
    invocation.inputHeight = 64;
    invocation.inputWidth = 32;
    invocation.kernelHeight1 = 3;
    invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = 3;
    invocation.kernelWidth2 = 3;
    invocation.pads.assign(8, 1);
    invocation.offsetX = {5, 7};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;
    EXPECT_EQ(data.midBufferCount, 4U);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::OVERLAP_REUSE_KEY);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(data));
    EXPECT_EQ(data.offsetX1, 5U);
    EXPECT_EQ(data.offsetX2, 7U);
}

// 验证 3 槽 midBufferCount 的知识库条目命中后保留槽数并落到 W2 ring 的 REUSE 模板。
TEST_F(FusedMultiConv2dTiling, KnowledgeBankReuseFp16Hit)
{
    TilingInvocation invocation;
    invocation.inputChannels = 32;
    invocation.intermediateChannels = 64;
    invocation.filterOutputChannels = 128;
    invocation.outputChannels = 128;
    invocation.inputHeight = 576;
    invocation.inputWidth = 224;
    invocation.kernelHeight1 = 3;
    invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = 3;
    invocation.kernelWidth2 = 3;
    invocation.strides = {2, 2, 2, 2};
    invocation.pads.assign(8, 1);
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;
    EXPECT_EQ(data.midBufferCount, 3U);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::OVERLAP_REUSE_W2_KEY);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(data));
}

// offset_x 仅对 int8 输入层有效：fp16 层非零拒绝，A16W8 仅第二层允许非零。
TEST_F(FusedMultiConv2dTiling, OffsetXValidation)
{
    TilingInvocation fp16;
    fp16.offsetX = {5, 0};
    EXPECT_EQ(RunTiling(fp16).status, ge::GRAPH_FAILED);
    fp16.offsetX = {0, 7};
    EXPECT_EQ(RunTiling(fp16).status, ge::GRAPH_FAILED);
    fp16.offsetX = {128, 0};
    EXPECT_EQ(RunTiling(fp16).status, ge::GRAPH_FAILED);
    fp16.offsetX = {-129, 0};
    EXPECT_EQ(RunTiling(fp16).status, ge::GRAPH_FAILED);
    fp16.offsetX = {0, 0};
    EXPECT_EQ(RunTiling(fp16).status, ge::GRAPH_SUCCESS);

    TilingInvocation int8;
    int8.xType = ge::DT_INT8;
    int8.weightType = ge::DT_INT8;
    int8.yType = ge::DT_INT8;
    int8.offsetX = {5, 7};
    const auto int8Result = RunTiling(int8);
    ASSERT_EQ(int8Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(int8Result.data.offsetX1, 5U);
    EXPECT_EQ(int8Result.data.offsetX2, 7U);

    TilingInvocation a16w8;
    a16w8.xType = ge::DT_FLOAT16;
    a16w8.weightType = ge::DT_INT8;
    a16w8.yType = ge::DT_FLOAT16;
    a16w8.offsetX = {0, 7};
    const auto a16w8Result = RunTiling(a16w8);
    ASSERT_EQ(a16w8Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(a16w8Result.data.offsetX1, 0U);
    EXPECT_EQ(a16w8Result.data.offsetX2, 7U);
    a16w8.offsetX = {5, 0};
    EXPECT_EQ(RunTiling(a16w8).status, ge::GRAPH_FAILED);
}

// 算力受限（CUBE-bound）的 1x1->3x3 形状：代价模型应折算 conv1 冗余 halo，使搜索选到
// slide-safe 的 hb 从而真正启用 mid halo 复用（tilingKey 带 OVERLAP_REUSE 位）。
TEST_F(FusedMultiConv2dTiling, CubeBoundPrefersHaloReuse)
{
    TilingInvocation invocation;
    invocation.inputChannels = 128;
    invocation.intermediateChannels = 256;
    invocation.filterOutputChannels = 128;
    invocation.outputChannels = 128;
    invocation.inputHeight = 64;
    invocation.inputWidth = 96;
    invocation.kernelHeight1 = 1;
    invocation.kernelWidth1 = 1;
    invocation.kernelHeight2 = 3;
    invocation.kernelWidth2 = 3;
    invocation.pads = {0, 0, 0, 0, 1, 1, 1, 1};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& data = result.data;
    // 复用必须真开：overlap 复用位 + band 重叠双缓冲。
    EXPECT_NE(result.tilingKey & FusedMultiConv2dTilingKey::OVERLAP_REUSE, 0U);
    EXPECT_GE(data.midBufferCount, 2U);
    // 复用要求滑动窗 slide-safe（stride2=1）：midRows 能被 hb 整除，否则退化回整窗重算。
    ASSERT_GT(data.hb, 0U);
    EXPECT_EQ(data.midRows % data.hb, 0U);
}

// 验证 slide-safe 复用几何在 L1 有余量时把空间换成更大的 mid 环（更多槽 → 组内整窗重算清零）；
// 预算吃紧时维持双槽不强行加槽。
TEST_F(FusedMultiConv2dTiling, DeepMidRingForSlideSafe)
{
    TilingInvocation invocation;
    invocation.inputChannels = 128;
    invocation.intermediateChannels = 128;
    invocation.filterOutputChannels = 128;
    invocation.outputChannels = 128;
    invocation.inputHeight = 176;
    invocation.inputWidth = 80;
    invocation.kernelHeight1 = 3;
    invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = 3;
    invocation.kernelWidth2 = 3;
    invocation.pads = {1, 1, 1, 1, 1, 1, 1, 1};

    // 2.5MB：slide-safe（midRows%hb==0）且有大量剩余 L1，应加大 mid 环。
    const auto big = RunTiling(invocation, 2560 * 1024);
    ASSERT_EQ(big.status, ge::GRAPH_SUCCESS);
    const auto& d = big.data;
    ASSERT_EQ(d.hb, 2U);
    ASSERT_EQ(d.midRows % d.hb, 0U); // slide-safe
    EXPECT_GT(d.midBufferCount, 2U);
    // 组内整窗重算清零：capRows 覆盖单核处理的连续 band 数（advance=stride2*hb=hb）。
    const uint32_t capRows = d.midRows * d.midBufferCount;
    EXPECT_GE(capRows, (d.chunksPerCore - 1) * d.hb + d.midRows);

    // 1MB：预算吃紧，退回双槽，行为不变。
    const auto tight = RunTiling(invocation);
    ASSERT_EQ(tight.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(tight.data.midBufferCount, 2U);
}

// 验证 conv2 stride2>1 时 mid halo 复用在 hb>=2 也启用：宽度安全改为 conv1 横向 1:1（win==wo1），
// conv2 的横向下采样交给 LOAD3D(stride2)，mid 行宽 wSub 与 conv1 输出宽一致。
// stride2==1 的旧条件（fm/mid/输出三层行宽一致）保持不变。
TEST_F(FusedMultiConv2dTiling, Stride2HaloReuseHband)
{
    using namespace FusedMultiConv2dTilingKey;
    TilingInvocation invocation;
    invocation.inputHeight = 224;
    invocation.inputWidth = 112;
    invocation.kernelHeight1 = 3;
    invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = 3;
    invocation.kernelWidth2 = 3;
    invocation.strides = {1, 1, 2, 2};
    invocation.pads = {1, 1, 1, 1, 1, 1, 1, 1};
    invocation.inputChannels = 64;
    invocation.intermediateChannels = 96;
    invocation.filterOutputChannels = 64;
    invocation.outputChannels = 64;
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.data.stride2, 2U);
    EXPECT_EQ(result.data.win, result.data.wo1); // conv1 横向 1:1
    EXPECT_GE(result.data.hb, 2U);
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(result.data));
    EXPECT_NE(result.tilingKey & OVERLAP_REUSE, 0U);
    EXPECT_GE(result.data.midBufferCount, 3U);
}

// 验证 conv2 1x1 + stride=2 + pad=0 时折叠为 conv1 stride×2、conv2 stride=1：
// conv2 只采样 conv1 偶数行/列，折叠后输出尺寸与数值等价且 mid/conv1 计算量减半。
TEST_F(FusedMultiConv2dTiling, FoldConv2Stride2UnitKernel)
{
    TilingInvocation invocation;
    invocation.inputChannels = 32;
    invocation.intermediateChannels = 64;
    invocation.filterOutputChannels = 64;
    invocation.outputChannels = 64;
    invocation.inputHeight = 256;
    invocation.inputWidth = 384;
    invocation.kernelHeight1 = 3;
    invocation.kernelWidth1 = 3;
    invocation.kernelHeight2 = 1;
    invocation.kernelWidth2 = 1;
    invocation.strides = {2, 2, 2, 2};
    invocation.pads = {1, 1, 1, 1, 0, 0, 0, 0};
    const auto result = RunTiling(invocation);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    const auto& d = result.data;
    EXPECT_EQ(d.stride1, 4U);
    EXPECT_EQ(d.stride2, 1U);
    EXPECT_EQ(d.kh2, 1U);
    EXPECT_EQ(d.kw2, 1U);
    EXPECT_EQ(d.ho1, 64U);
    EXPECT_EQ(d.wo1, 96U);
    EXPECT_EQ(d.ho2, 64U);
    EXPECT_EQ(d.wo2, 96U);
    EXPECT_EQ(d.midRows, d.hb); // stride2=1, kh2=1 → 每 band mid 行数=hb
    EXPECT_EQ(result.tilingKey, FusedMultiConv2dTilingKey::SelectKey(d));

    // 第二层有补边时不折叠（奇偶行/列与残留 pad 语义不同）。
    TilingInvocation padded = invocation;
    padded.pads = {1, 1, 1, 1, 1, 1, 1, 1};
    const auto paddedResult = RunTiling(padded);
    ASSERT_EQ(paddedResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(paddedResult.data.stride1, 2U);
    EXPECT_EQ(paddedResult.data.stride2, 2U);

    // 第二层非 1x1 不折叠。
    TilingInvocation k3 = invocation;
    k3.kernelHeight2 = 3;
    k3.kernelWidth2 = 3;
    const auto k3Result = RunTiling(k3);
    ASSERT_EQ(k3Result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(k3Result.data.stride1, 2U);
    EXPECT_EQ(k3Result.data.stride2, 2U);
}
