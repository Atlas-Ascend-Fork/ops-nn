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
 * \file test_repeat_interleave_tiling.cpp
 * \brief the ut of repeat_interleave_tiling for ascendc
 */

#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include <optional>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/repeat_interleave_tiling_arch35.h"
#include "../../../../op_host/arch35/repeat_interleave_tiling_normal.h"

using namespace std;
class RepeatInterleaveTilingAscendC : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RepeatInterleaveTilingAscendC SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RepeatInterleaveTilingAscendC TearDown" << std::endl; }
};

template <typename T>
string ToString(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

struct OpsParamInfosRepeatInterleave {
    ge::DataType xDtype;
    ge::DataType repeatsDtype;
    ge::DataType yDtype;
    gert::StorageShape xShape;
    gert::StorageShape repeatsShape;
    gert::StorageShape yShape;
    int64_t axis;
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype,
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

static void ExecuteTestCase(const OpsParamInfosRepeatInterleave& opsParamInfos, const string& expectTilingData,
                            std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors,
                            ge::graphStatus status = ge::GRAPH_SUCCESS, uint64_t expectTilingKey = 0,
                            std::optional<uint32_t> expectScheduleMode = std::nullopt, int64_t ubSizeAscendc = 253952,
                            map<string, string> version = {}, bool assertCastUbCapacity = false)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                               std::to_string(ubSizeAscendc) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // compile info
    optiling::RepeatInterleaveCompileInfo compileInfo;

    compileInfo.coreNumAscendc = 64;
    compileInfo.ubSizeAscendc = ubSizeAscendc;

    std::string opType("RepeatInterleave");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    auto platformInfoPtr = parseContext->GetPlatformInfo();
    ASSERT_NE(platformInfoPtr, nullptr);
    ASSERT_TRUE(platformInfoPtr->Init());
    platformInfoPtr->SetPlatformRes("SoCInfo", socInfos);
    platformInfoPtr->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfoPtr->SetCoreNumByCoreType("AICore");
    platformInfoPtr->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    gert::StorageShape xShape = opsParamInfos.xShape;
    gert::StorageShape repeatsShape = opsParamInfos.repeatsShape;
    gert::StorageShape yShape = opsParamInfos.yShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RepeatInterleave")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &repeatsShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, opsParamInfos.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, opsParamInfos.repeatsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, opsParamInfos.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(opsParamInfos.axis)}})
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto infos = tilingContext->GetPlatformInfo();
    ASSERT_NE(infos, nullptr);
    infos->SetPlatformRes("SoCInfo", socInfos);
    infos->SetPlatformRes("AICoreSpec", aicoreSpec);
    infos->SetCoreNumByCoreType("AICore");
    infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (!version.empty()) {
        infos->SetPlatformRes("version", version);
    }

    // workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), status);
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    if (!expectTilingData.empty()) {
        auto rawTilingData = tilingContext->GetRawTilingData();
        auto tilingDataResult = ToString<int64_t>(rawTilingData->GetData(), rawTilingData->GetDataSize());
        EXPECT_EQ(tilingDataResult, expectTilingData);
    }
    if (expectTilingKey != 0) {
        EXPECT_EQ(tilingContext->GetTilingKey(), expectTilingKey);
    }
    if (expectTilingKey >= 701U && expectTilingKey <= 723U) {
        ASSERT_NE(tilingContext->GetWorkspaceSizes(1), nullptr);
        EXPECT_EQ(tilingContext->GetWorkspaceSizes(1)[0], 0U);
    }
    if (assertCastUbCapacity) {
        ASSERT_EQ(tilingContext->GetTilingKey(), 4101U);
        auto rawTilingData = tilingContext->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        const auto* tilingData = reinterpret_cast<const optiling::RepeatInterleaveCumSumTilingData*>(
            rawTilingData->GetData());
        const int64_t ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(tilingContext));
        const int64_t availableUb = ubSizeAscendc - 128 * 1024;
        const auto alignBytes = [ubBlock](int64_t bytes) { return ((bytes + ubBlock - 1) / ubBlock) * ubBlock; };
        const int64_t selected = tilingData->cumSumNormalUbFactors_;
        const int64_t required = 2 * alignBytes(selected * sizeof(int32_t)) +
                                 2 * alignBytes(selected * sizeof(int64_t)) + 4 * ubBlock;
        EXPECT_LE(required, availableUb);
    }
    if (expectScheduleMode.has_value()) {
        EXPECT_EQ(tilingContext->GetScheduleMode(), expectScheduleMode.value());
    }
}

template <typename RepeatType>
static void ExpectTensorRepeatBoundary(int64_t repeatCount, ge::DataType repeatType)
{
    const int64_t outputAxisSize = repeatCount + 1;
    const OpsParamInfosRepeatInterleave params{ge::DT_INT32,
                                               repeatType,
                                               ge::DT_INT32,
                                               {{repeatCount}, {repeatCount}},
                                               {{repeatCount}, {repeatCount}},
                                               {{outputAxisSize}, {outputAxisSize}},
                                               0};
    std::vector<RepeatType> repeats(repeatCount, static_cast<RepeatType>(1));
    repeats[0] = static_cast<RepeatType>(2);
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, repeatType, repeats.data(), repeatCount, constTensors);
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, 4000U);
}

struct RepeatInterleaveSimtTilingMirror {
    int64_t cumSumCoreNum;
    int64_t cumSumNormalCoreRepeatsCount;
    int64_t cumSumNormalCoreLoops;
    int64_t cumSumTailCoreLoops;
    int64_t cumSumNormalUbFactors;
    int64_t cumSumNormalCoreTailUbFactors;
    int64_t cumSumTailCoreTailUbFactors;
    int64_t mergedDims[3];
    int64_t usedCoreNum;
    int64_t rank;
    int64_t axis;
    int64_t repeatAxisSize;
    int64_t totalRepeatSum;
    int64_t totalOutSize;
    int64_t isRepeatScalar;
    int64_t srcRowTabOffset;
    int64_t outStrides[4];
    int64_t xStrides[4];
};

struct SimtMergeExpect {
    int64_t rank;
    int64_t axis;
    std::vector<int64_t> xStrides;
    std::vector<int64_t> outStrides;
    int64_t repeatAxisSize;
    int64_t totalRepeatSum;
    int64_t totalOutSize;
    int64_t isRepeatScalar;
    int64_t repeatsCount;
};

static gert::Shape MakeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    for (const auto dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

static void ExecuteSimtViewTestCase(const std::vector<int64_t>& viewDims, const std::vector<int64_t>& storageDims,
                                    const std::vector<int64_t>& xStrides, const std::vector<int64_t>& repeatDims,
                                    const std::vector<int64_t>& yDims, int64_t axis, const SimtMergeExpect& expect,
                                    uint64_t expectedKey = 303U, int64_t ubSizeAscendc = 253952,
                                    ge::DataType repeatsDtype = ge::DT_INT32)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                               std::to_string(ubSizeAscendc) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::RepeatInterleaveCompileInfo compileInfo;
    compileInfo.coreNumAscendc = 64;
    compileInfo.ubSizeAscendc = ubSizeAscendc;

    std::string opType("RepeatInterleave");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape xStorageShape;
    xStorageShape.MutableShape() = MakeShape(viewDims);
    xStorageShape.MutableStorageShape() = MakeShape(storageDims);
    gert::TensorV2 xTensor(xStorageShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                           gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr, nullptr);
    gert::Stride stride;
    stride.SetDimNum(xStrides.size());
    for (size_t i = 0; i < xStrides.size(); ++i) {
        stride.SetStride(i, xStrides[i]);
    }
    xTensor.MutableStride() = stride;

    gert::StorageShape repeatsStorageShape;
    repeatsStorageShape.MutableShape() = MakeShape(repeatDims);
    repeatsStorageShape.MutableStorageShape() = MakeShape(repeatDims);
    gert::TensorV2 repeatsTensor(repeatsStorageShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, repeatsDtype, nullptr, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&xTensor, &repeatsTensor};

    gert::StorageShape yShape;
    yShape.MutableShape() = MakeShape(yDims);
    yShape.MutableStorageShape() = MakeShape(yDims);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .IrInstanceNum({1, 1}, {1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto infos = tilingContext->GetPlatformInfo();
    ASSERT_NE(infos, nullptr);
    infos->SetPlatformRes("SoCInfo", socInfos);
    infos->SetPlatformRes("AICoreSpec", aicoreSpec);
    infos->SetCoreNumByCoreType("AICore");
    infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), expectedKey);
    auto rawTilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);

    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(RepeatInterleaveSimtTilingMirror));
    auto tilingData = reinterpret_cast<const RepeatInterleaveSimtTilingMirror*>(rawTilingData->GetData());

    const bool gmPrefix = expectedKey == 301U || expectedKey == 302U;
    const bool outputTable = expect.isRepeatScalar == 0 && expect.totalOutSize > 0;
    EXPECT_EQ(tilingContext->GetScheduleMode(),
              gmPrefix || outputTable ? optiling::SCHEDULE_MODE_BATCH : optiling::SCHEDULE_MODE_NORMAL);
    EXPECT_EQ(tilingData->rank, expect.rank);
    EXPECT_EQ(tilingData->axis, expect.axis);
    EXPECT_EQ(tilingData->repeatAxisSize, expect.repeatAxisSize);
    EXPECT_EQ(tilingData->totalRepeatSum, expect.totalRepeatSum);
    EXPECT_EQ(tilingData->totalOutSize, expect.totalOutSize);
    EXPECT_EQ(tilingData->isRepeatScalar, expect.isRepeatScalar);
    if (expect.isRepeatScalar != 0) {
        EXPECT_EQ(tilingData->totalRepeatSum / tilingData->repeatAxisSize, expect.repeatsCount);
    }
    EXPECT_EQ(tilingData->mergedDims[1], expect.repeatAxisSize);
    for (size_t i = 0; i < expect.xStrides.size(); ++i) {
        EXPECT_EQ(tilingData->xStrides[i], expect.xStrides[i]);
        EXPECT_EQ(tilingData->outStrides[i], expect.outStrides[i]);
    }
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_AxisLast_Rank4To2)
{
    SimtMergeExpect expect{2, 1, {5, 1, 0, 0}, {10, 1, 0, 0}, 5, 10, 240, 1, 2};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 5}, {60, 20, 5, 1}, {1}, {2, 3, 4, 10}, 3, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_AxisFirst_Rank4To2)
{
    SimtMergeExpect expect{2, 0, {60, 1, 0, 0}, {60, 1, 0, 0}, 2, 4, 240, 1, 2};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 5}, {60, 20, 5, 1}, {1}, {4, 3, 4, 5}, 0, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_AxisMiddle_Rank4To3)
{
    SimtMergeExpect expect{3, 1, {60, 20, 1, 0}, {120, 20, 1, 0}, 3, 6, 240, 1, 2};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 5}, {60, 20, 5, 1}, {1}, {2, 6, 4, 5}, 1, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_SizeOneDims)
{
    SimtMergeExpect expect{2, 0, {4, 1, 0, 0}, {4, 1, 0, 0}, 3, 6, 24, 1, 2};
    ExecuteSimtViewTestCase({1, 3, 1, 4}, {1, 3, 1, 4}, {4, 4, 4, 1}, {1}, {1, 6, 1, 4}, 1, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_DropOneThenMerge)
{
    SimtMergeExpect expect{2, 1, {4, 1, 0, 0}, {8, 1, 0, 0}, 4, 8, 48, 1, 2};
    ExecuteSimtViewTestCase({2, 1, 3, 4}, {2, 1, 3, 4}, {12, 12, 4, 1}, {1}, {2, 1, 3, 8}, 3, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_AxisMiddle_LeadingMerge)
{
    SimtMergeExpect expect{3, 1, {20, 5, 1, 0}, {40, 5, 1, 0}, 4, 8, 240, 1, 2};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 5}, {60, 20, 5, 1}, {1}, {2, 3, 8, 5}, 2, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_Unmergeable_Rank4)
{
    SimtMergeExpect expect{4, 2, {100, 20, 5, 1}, {120, 40, 5, 1}, 4, 8, 240, 1, 2};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 8}, {100, 20, 5, 1}, {1}, {2, 3, 8, 5}, 2, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtMerge_TensorRepeats)
{
    SimtMergeExpect expect{3, 1, {60, 20, 1, 0}, {120, 20, 1, 0}, 3, 6, 240, 0, -1};
    ExecuteSimtViewTestCase({2, 3, 4, 5}, {2, 3, 4, 5}, {60, 20, 5, 1}, {3}, {2, 6, 4, 5}, 1, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtRoute_PerfBoundary_Ub)
{
    const int64_t m = 2047;
    SimtMergeExpect expect{1, 0, {1}, {1}, m, m, m, 0, -1};
    ExecuteSimtViewTestCase({m}, {m}, {1}, {m}, {m}, 0, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtRoute_PerfBoundary_Gm)
{
    const int64_t m = 2048;
    SimtMergeExpect expect{1, 0, {1}, {1}, m, m, m, 0, -1};
    ExecuteSimtViewTestCase({m}, {m}, {1}, {m}, {m}, 0, expect, 301U);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSplitRepeatSum_PrefixBoundary_AtCumsumThreshold)
{
    ExpectTensorRepeatBoundary<int32_t>(4095, ge::DT_INT32); // 16380 B, single-core prefix sum
    ExpectTensorRepeatBoundary<int32_t>(4096, ge::DT_INT32); // 16384 B, multi-core prefix sum
    ExpectTensorRepeatBoundary<int64_t>(2047, ge::DT_INT64); // 16376 B, single-core prefix sum
    ExpectTensorRepeatBoundary<int64_t>(2048, ge::DT_INT64); // 16384 B, multi-core prefix sum
}

TEST_F(RepeatInterleaveTilingAscendC, SimtRoute_UbCapacity_Ub)
{
    const int64_t m = 400;
    SimtMergeExpect expect{1, 0, {1}, {1}, m, m, m, 0, -1};
    ExecuteSimtViewTestCase({m}, {m}, {1}, {m}, {m}, 0, expect, 303U, 128 * 1024 + 4096);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtRoute_UbCapacity_Gm)
{
    const int64_t m = 512;
    SimtMergeExpect expect{1, 0, {1}, {1}, m, m, m, 0, -1};
    ExecuteSimtViewTestCase({m}, {m}, {1}, {m}, {m}, 0, expect, 301U, 128 * 1024 + 4096);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_UbTensor_Int64)
{
    SimtMergeExpect expect{1, 0, {1}, {1}, 64, 192, 192, 0, -1};
    ExecuteSimtViewTestCase({64}, {64}, {1}, {64}, {192}, 0, expect, 304U, 253952, ge::DT_INT64);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_GmTensor_Int64)
{
    SimtMergeExpect expect{1, 0, {1}, {1}, 1024, 3072, 3072, 0, -1};
    ExecuteSimtViewTestCase({1024}, {1024}, {1}, {1024}, {3072}, 0, expect, 302U, 253952, ge::DT_INT64);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_Scalar_Int64Address)
{
    const int64_t m = static_cast<int64_t>(INT32_MAX) + 1;
    SimtMergeExpect expect{1, 0, {2}, {1}, m, m, m, 1, 1};
    ExecuteSimtViewTestCase({m}, {m * 2}, {2}, {1}, {m}, 0, expect, 304U);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_UbTensor_EmptyOutput)
{
    SimtMergeExpect expect{1, 0, {1}, {1}, 8, 0, 0, 0, -1};
    ExecuteSimtViewTestCase({8}, {8}, {1}, {8}, {0}, 0, expect);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_StridedDefaultAxis_ZeroScalarRepeat)
{
    SimtMergeExpect expect{2, 1, {4, 1}, {0, 1}, 3, 0, 0, 1, 0};
    ExecuteSimtViewTestCase({2, 3}, {2, 4}, {4, 1}, {}, {0}, 1000, expect, 303U);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtSchedule_StridedDefaultAxis_ZeroSingletonRepeat)
{
    SimtMergeExpect expect{2, 1, {4, 1}, {0, 1}, 3, 0, 0, 1, 0};
    ExecuteSimtViewTestCase({2, 3}, {2, 4}, {4, 1}, {1}, {0}, 1000, expect, 303U);
}

struct RepeatInterleaveNcTilingMirror {
    int64_t axisLen;
    int64_t axisStride;
    int64_t outerDimNum;
    int64_t outerDimSize[3];
    int64_t outerDimStride[3];
    int64_t totalOutAxis;
    int64_t tailDimNum;
    int64_t tailDimSize[3];
    int64_t tailDimStride[3];
    int64_t dmaLevel;
    int64_t alignUnitSize;
    int64_t copyBlockSize;
    int64_t repeatCapacity;
    int64_t usedCoreNum;
    int64_t rowsPerCore;
    int64_t colTileElemCount;
    int64_t repeatScalarValue;
};

struct NcTilingExpect {
    int64_t axisLen;
    int64_t axisStride;
    int64_t outerDimNum;
    int64_t totalOutAxis;
    int64_t tailDimNum;
    std::vector<int64_t> tailDimSize;
    std::vector<int64_t> tailDimStride;
};

static void ExecuteNcViewTestCase(const std::vector<int64_t>& viewDims, const std::vector<int64_t>& storageDims,
                                  const std::vector<int64_t>& xStrides, const std::vector<int64_t>& repeatDims,
                                  const std::vector<int64_t>& yDims, int64_t axis, const NcTilingExpect& expect,
                                  const std::string& npuArch, ge::DataType xDtype = ge::DT_FLOAT16,
                                  uint64_t expectedKey = 103U, ge::DataType repeatDtype = ge::DT_INT32,
                                  int64_t expectedRepeatScalar = -1, size_t expectedUserWorkspace = 0)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::RepeatInterleaveCompileInfo compileInfo;
    compileInfo.coreNumAscendc = 64;
    compileInfo.ubSizeAscendc = 253952;

    std::string opType("RepeatInterleave");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape xStorageShape;
    xStorageShape.MutableShape() = MakeShape(viewDims);
    xStorageShape.MutableStorageShape() = MakeShape(storageDims);
    gert::TensorV2 xTensor(xStorageShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                           gert::TensorPlacement::kOnHost, xDtype, nullptr, nullptr);
    gert::Stride stride;
    stride.SetDimNum(xStrides.size());
    for (size_t i = 0; i < xStrides.size(); ++i) {
        stride.SetStride(i, xStrides[i]);
    }
    xTensor.MutableStride() = stride;

    gert::StorageShape repeatsStorageShape;
    repeatsStorageShape.MutableShape() = MakeShape(repeatDims);
    repeatsStorageShape.MutableStorageShape() = MakeShape(repeatDims);
    gert::TensorV2 repeatsTensor(repeatsStorageShape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                 gert::TensorPlacement::kOnHost, repeatDtype, nullptr, nullptr);
    std::vector<gert::TensorV2*> inputTensors = {&xTensor, &repeatsTensor};

    gert::StorageShape yShape;
    yShape.MutableShape() = MakeShape(yDims);
    yShape.MutableStorageShape() = MakeShape(yDims);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .IrInstanceNum({1, 1}, {1})
                      .InputTensors(inputTensors)
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, repeatDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto infos = tilingContext->GetPlatformInfo();
    ASSERT_NE(infos, nullptr);
    infos->SetPlatformRes("SoCInfo", socInfos);
    infos->SetPlatformRes("AICoreSpec", aicoreSpec);
    infos->SetCoreNumByCoreType("AICore");
    infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> socVersionInfos = {{"NpuArch", npuArch}};
    if (npuArch == "3510") {
        socVersionInfos["Short_SoC_version"] = "Ascend950";
    }
    infos->SetPlatformRes("version", socVersionInfos);

    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), expectedKey);
    if (expectedKey != 103U && expectedKey != 104U && expectedKey != 105U) {
        return;
    }
    auto rawTilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(RepeatInterleaveNcTilingMirror));
    auto tilingData = reinterpret_cast<const RepeatInterleaveNcTilingMirror*>(rawTilingData->GetData());

    const bool gmPrefix = expectedKey == 103U && expectedRepeatScalar == -1;
    EXPECT_EQ(tilingContext->GetScheduleMode(),
              gmPrefix ? optiling::SCHEDULE_MODE_BATCH : optiling::SCHEDULE_MODE_NORMAL);
    EXPECT_EQ(tilingData->axisLen, expect.axisLen);
    EXPECT_EQ(tilingData->axisStride, expect.axisStride);
    EXPECT_EQ(tilingData->outerDimNum, expect.outerDimNum);
    EXPECT_EQ(tilingData->totalOutAxis, expect.totalOutAxis);
    EXPECT_EQ(tilingData->tailDimNum, expect.tailDimNum);
    for (size_t i = 0; i < expect.tailDimSize.size(); ++i) {
        EXPECT_EQ(tilingData->tailDimSize[i], expect.tailDimSize[i]);
        EXPECT_EQ(tilingData->tailDimStride[i], expect.tailDimStride[i]);
    }
    EXPECT_EQ(tilingData->repeatScalarValue, expectedRepeatScalar);
    EXPECT_GT(tilingData->usedCoreNum, 0);
    EXPECT_GT(tilingData->copyBlockSize, 0);
    if (expectedUserWorkspace != 0) {
        ASSERT_NE(tilingContext->GetWorkspaceSizes(1), nullptr);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(infos);
        EXPECT_EQ(tilingContext->GetWorkspaceSizes(1)[0],
                  ascendcPlatform.GetLibApiWorkSpaceSize() + expectedUserWorkspace);
    }
    if (expectedKey == 105U) {
        constexpr int64_t vfLen = 256 / static_cast<int64_t>(sizeof(int32_t));
        EXPECT_EQ(tilingData->repeatCapacity, (expect.axisLen + vfLen - 1) / vfLen * vfLen);
    }
}

TEST_F(RepeatInterleaveTilingAscendC, FastScalarDispatch950)
{
    struct Case {
        int64_t rows;
        int64_t width;
        int64_t copies;
        uint64_t key;
    };
    const Case cases[] = {
        {33, 21, 3, 701},  {1, 8192, 3, 702},  {73, 9047, 3, 703},  {129, 1, 2, 704},    {23456, 128, 3, 705},
        {1024, 1, 4, 706}, {16, 128, 2, 707},  {16, 128, 3, 708},   {32, 128, 4, 709},   {33, 16, 2, 710},
        {1, 128, 3, 711},  {1, 2048, 4, 712},  {1, 2048, 8, 713},   {1, 2048, 6, 714},   {8, 256, 4, 715},
        {4, 512, 4, 716},  {16, 8192, 4, 717}, {128, 1, 4, 719},    {512, 4, 2, 720},    {8, 65536, 4, 721},
        {129, 1, 3, 722},  {32, 128, 2, 723},  {524289, 1, 3, 704}, {524289, 1, 4, 704},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(testing::Message() << "tiling key=" << item.key);
        const int64_t outRows = item.rows * item.copies;
        OpsParamInfosRepeatInterleave params;
        params.xDtype = ge::DT_BF16;
        params.repeatsDtype = ge::DT_INT64;
        params.yDtype = ge::DT_BF16;
        params.xShape = {{item.rows, item.width}, {item.rows, item.width}};
        params.repeatsShape = {{1}, {1}};
        params.yShape = {{outRows, item.width}, {outRows, item.width}};
        params.axis = 0;
        std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
        int64_t copies = item.copies;
        SetConstInput(1, ge::DT_INT64, &copies, 1, constTensors);
        ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, item.key, optiling::SCHEDULE_MODE_NORMAL, 253952,
                        {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}});
    }
}

TEST_F(RepeatInterleaveTilingAscendC, FastScalarFallback)
{
    const OpsParamInfosRepeatInterleave params{
        ge::DT_BF16, ge::DT_INT64, ge::DT_BF16, {{16, 128}, {16, 128}}, {{1}, {1}}, {{48, 128}, {48, 128}}, 0};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    int64_t copies = 3;
    SetConstInput(1, ge::DT_INT64, &copies, 1, constTensors);
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, 101U, optiling::SCHEDULE_MODE_NORMAL, 160 * 1024,
                    {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}});
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, 101U, optiling::SCHEDULE_MODE_NORMAL, 253952,
                    {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}});
}

TEST_F(RepeatInterleaveTilingAscendC, FastTransposeAndSimtFallback950)
{
    for (int64_t time : {127, 128, 129}) {
        const uint64_t expectedKey = time < 128 ? 303U : 718U;
        ExecuteNcViewTestCase({1, time, 3, 128}, {3, 128, time}, {time, 1, 128 * time, time}, {1}, {1, time, 9, 128}, 2,
                              {}, "3510", ge::DT_BF16, expectedKey, ge::DT_INT64);
    }
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Schedule_ScalarRepeats)
{
    NcTilingExpect expect{64, 16, 0, 192, 1, {8, 0, 0}, {1, 0, 0}};
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64}) {
        ExecuteNcViewTestCase({64, 8}, {128, 8}, {16, 1}, {1}, {192, 8}, 0, expect, "3510", ge::DT_FLOAT16, 103U, dtype,
                              3);
    }
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Workspace_SparseRepeatsUsesAxisLength)
{
    NcTilingExpect expect{2048, 512, 0, 1, 1, {256, 0, 0}, {2, 0, 0}};
    // Key 103 is the arch35/regbase NC path. DAV_2201 selects the legacy SIMT path instead.
    ExecuteNcViewTestCase({2048, 256}, {2048, 512}, {512, 2}, {2048}, {1, 256}, 0, expect, "3510", ge::DT_FLOAT16, 103U,
                          ge::DT_INT32, -1, 2049U * sizeof(int64_t));
}

TEST_F(RepeatInterleaveTilingAscendC, SimtCastUbCapacity_253952)
{
    const int64_t repeatCount = 589824;
    const int32_t repeatValue = 4096;
    OpsParamInfosRepeatInterleave params{ge::DT_INT8,
                                         ge::DT_INT32,
                                         ge::DT_INT8,
                                         {{768, 768}, {768, 768}},
                                         {{repeatCount}, {repeatCount}},
                                         {{2415919104}, {2415919104}},
                                         1000};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    std::vector<int32_t> repeats(repeatCount, repeatValue);
    SetConstInput<int32_t>(1, ge::DT_INT32, repeats.data(), repeatCount, constTensors);
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, 4101U, optiling::SCHEDULE_MODE_BATCH, 253952, {},
                    true);
}

TEST_F(RepeatInterleaveTilingAscendC, SimtCastUbCapacity_380928)
{
    const int64_t repeatCount = 589824;
    const int32_t repeatValue = 4096;
    OpsParamInfosRepeatInterleave params{ge::DT_INT8,
                                         ge::DT_INT32,
                                         ge::DT_INT8,
                                         {{768, 768}, {768, 768}},
                                         {{repeatCount}, {repeatCount}},
                                         {{2415919104}, {2415919104}},
                                         1000};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    std::vector<int32_t> repeats(repeatCount, repeatValue);
    SetConstInput<int32_t>(1, ge::DT_INT32, repeats.data(), repeatCount, constTensors);
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, 4101U, optiling::SCHEDULE_MODE_BATCH, 380928, {},
                    true);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_SliceView_NonTailAxis_950)
{
    NcTilingExpect expect{4, 16, 0, 16, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({4, 8}, {8, 8}, {16, 1}, {4}, {16, 8}, 0, expect, "3510", ge::DT_FLOAT16, 104U);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisStridedView)
{
    const SimtMergeExpect scalar{2, 1, {16, 1}, {16, 1}, 8, 16, 64, 1, 2};
    ExecuteSimtViewTestCase({4, 8}, {8, 8}, {16, 1}, {1}, {64}, 1000, scalar);
    const SimtMergeExpect vectorRepeat{1, 0, {2}, {1}, 32, 64, 64, 0, -1};
    ExecuteSimtViewTestCase({4, 8}, {8, 8}, {16, 2}, {32}, {64}, 1000, vectorRepeat);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Yield_TailAxis_ToSimt)
{
    NcTilingExpect expect{};
    ExecuteNcViewTestCase({4, 8}, {8, 8}, {16, 1}, {8}, {4, 32}, 1, expect, "3510", ge::DT_FLOAT16, 303U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_Bool_View)
{
    NcTilingExpect expect{4, 16, 0, 16, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({4, 8}, {8, 8}, {16, 1}, {4}, {16, 8}, 0, expect, "3510", ge::DT_BOOL, 104U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_LargeRepeats_Gm)
{
    NcTilingExpect expect{2049, 12, 0, 8196, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({2049, 8}, {2049, 12}, {12, 1}, {2049}, {8196, 8}, 0, expect, "3510", ge::DT_FLOAT16, 103U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_TinyRepeats_Scan)
{
    NcTilingExpect expect{64, 16, 0, 256, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({64, 8}, {128, 8}, {16, 1}, {64}, {256, 8}, 0, expect, "3510", ge::DT_FLOAT16, 104U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_MidRepeats_UbTable_LowerBound)
{
    NcTilingExpect expect{128, 16, 0, 512, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({128, 8}, {256, 8}, {16, 1}, {128}, {512, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_UbTable_NonLaneMultiple_K300)
{
    NcTilingExpect expect{300, 16, 0, 900, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({300, 8}, {600, 8}, {16, 1}, {300}, {900, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_UbTable_NonLaneMultiple_K641)
{
    NcTilingExpect expect{641, 16, 0, 1923, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({641, 8}, {1282, 8}, {16, 1}, {641}, {1923, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_UbTable_NonLaneMultiple_K641_Int64Repeats)
{
    NcTilingExpect expect{641, 16, 0, 1923, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({641, 8}, {1282, 8}, {16, 1}, {641}, {1923, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U,
                          ge::DT_INT64);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_UbTable_NonLaneMultiple_K872)
{
    NcTilingExpect expect{872, 16, 0, 2616, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({872, 8}, {1744, 8}, {16, 1}, {872}, {2616, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_MidRepeats_UbTable_UpperBound)
{
    NcTilingExpect expect{2047, 16, 0, 8188, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({2047, 8}, {2047, 16}, {16, 1}, {2047}, {8188, 8}, 0, expect, "3510", ge::DT_FLOAT16, 105U);
}

TEST_F(RepeatInterleaveTilingAscendC, Nc_Claim_LargeRepeats_Gm_LowerBound)
{
    NcTilingExpect expect{2048, 16, 0, 8192, 1, {8, 0, 0}, {1, 0, 0}};
    ExecuteNcViewTestCase({2048, 8}, {2048, 16}, {16, 1}, {2048}, {8192, 8}, 0, expect, "3510", ge::DT_FLOAT16, 103U);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_0_test0)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{4, 3, 4}, {4, 3, 4}};
    opsParamInfos.axis = 0;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 2 1 1 0 0 0 0 10560 2 4 2 1 12 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test1)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 3, 4}, {64, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{64, 30, 4}, {64, 30, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 3 3 0 0 0 0 10560 10 30 192 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test2)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 3, 256}, {2, 3, 256}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 30, 256}, {2, 30, 256}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "1 1 1 1 1 1 1 1 10 60 1 0 49 0 1 0 0 0 1 30 2 3 256 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 600);
}
TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test3)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 3, 4}, {64, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{64, 15, 4}, {64, 15, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {5};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 3 3 0 0 0 0 10560 5 15 192 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_2_test4)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 3, 4}, {64, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{64, 3, 20}, {64, 3, 20}};
    opsParamInfos.axis = 2;
    int32_t repeatsValue[1] = {5};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 12 12 0 0 0 0 10560 5 20 768 1 1 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}
TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_None_test5)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 3, 4}, {64, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{64, 3, 20}, {64, 3, 20}};
    opsParamInfos.axis = 1000;
    int32_t repeatsValue[1] = {5};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 12 12 0 0 0 0 10560 5 20 768 1 1 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_None_test6)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 3, 4}, {64, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{3840}, {3840}};
    opsParamInfos.axis = 1000;
    int32_t repeatsValue[1] = {5};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 12 12 0 0 0 0 10560 5 3840 768 1 1 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisZeroDimRepeats)
{
    const OpsParamInfosRepeatInterleave params{ge::DT_INT32, ge::DT_INT32,     ge::DT_INT32, {{4, 6}, {4, 6}},
                                               {{}, {}},     {{1200}, {1200}}, 1000};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    ExecuteTestCase(params, "64 24 1 1 0 0 0 0 10560 50 1200 24 1 1 ", constTensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisZeroScalar)
{
    const OpsParamInfosRepeatInterleave params{ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, {{2, 3}, {2, 3}},
                                               {{}, {}},     {{0}, {0}},   1000};
    int32_t repeats[] = {0};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, ge::DT_INT32, repeats, 1, constTensors);
    ExecuteTestCase(params, "64 6 1 1 0 0 0 0 10560 0 0 6 1 1 ", constTensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisZeroSingleton)
{
    const OpsParamInfosRepeatInterleave params{ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, {{2, 3}, {2, 3}},
                                               {{1}, {1}},   {{0}, {0}},   1000};
    int64_t repeats[] = {0};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, ge::DT_INT64, repeats, 1, constTensors);
    ExecuteTestCase(params, "64 6 1 1 0 0 0 0 7936 0 0 6 1 1 ", constTensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisScalarMultipleUbTilesPerCore)
{
    // Each core processes 16384 inputs with room for only 10560 at a time.
    const OpsParamInfosRepeatInterleave params{
        ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, {{1024, 1024}, {1024, 1024}}, {{}, {}}, {{3145728}, {3145728}}, 1000};
    int32_t repeats[] = {3};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, ge::DT_INT32, repeats, 1, constTensors);
    ExecuteTestCase(params, "64 64 16384 16384 0 0 0 0 10560 3 3145728 1048576 1 1 ", constTensors, ge::GRAPH_SUCCESS,
                    101);
}

TEST_F(RepeatInterleaveTilingAscendC, DefaultAxisVectorMatchesFlattenedInput)
{
    const OpsParamInfosRepeatInterleave params{ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, {{2, 3}, {2, 3}},
                                               {{6}, {6}},   {{8}, {8}},   1000};
    int32_t repeats[] = {1, 0, 4, 2, 0, 1};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, ge::DT_INT32, repeats, 6, constTensors);
    ExecuteTestCase(params, "64 1 1 1 0 0 0 0 10560 -1 8 1 6 1 ", constTensors, ge::GRAPH_SUCCESS, 102);
}

TEST_F(RepeatInterleaveTilingAscendC, TensorRepeatsAcrossWholeAndSplitCp)
{
    int32_t repeats[] = {1, 1, 1, 1, 0, 0};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, ge::DT_INT32, repeats, 6, constTensors);
    const OpsParamInfosRepeatInterleave whole{ge::DT_FLOAT,
                                              ge::DT_INT32,
                                              ge::DT_FLOAT,
                                              {{64, 6, 513}, {64, 6, 513}},
                                              {{6}, {6}},
                                              {{64, 4, 513}, {64, 4, 513}},
                                              1};
    ExecuteTestCase(whole, "64 64 1 1 0 0 0 0 10560 -1 4 64 6 513 ", constTensors, ge::GRAPH_SUCCESS, 102);
    const OpsParamInfosRepeatInterleave split{ge::DT_FLOAT,
                                              ge::DT_INT32,
                                              ge::DT_FLOAT,
                                              {{1, 6, 65536}, {1, 6, 65536}},
                                              {{6}, {6}},
                                              {{1, 4, 65536}, {1, 4, 65536}},
                                              1};
    ExecuteTestCase(split, "64 64 1 1 1 1024 1024 64 10560 -1 4 1 6 65536 ", constTensors, ge::GRAPH_SUCCESS, 102);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test7)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{96, 3, 4}, {96, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{96, 12, 4}, {96, 12, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {4};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 58 5 3 0 0 0 0 10560 4 12 288 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test8)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{35, 3, 4}, {35, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{35, 12, 4}, {35, 12, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {4};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 53 2 1 0 0 0 0 10560 4 12 105 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test9)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{16, 3, 4}, {16, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{16, 12, 4}, {16, 12, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {4};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 48 1 1 0 0 0 0 10560 4 12 48 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_0_test10)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{440}, {440}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{880}, {880}};
    opsParamInfos.axis = 0;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 63 7 6 0 0 0 0 10560 2 880 440 1 1 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}
TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_0_test11)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 3, 1024}, {2, 3, 1024}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{4, 3, 1024}, {4, 3, 1024}};
    opsParamInfos.axis = 0;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "1 1 1 1 1 1 1 1 2 4 1 0 4 0 1 0 0 0 1 4 1 2 3072 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 600);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test12)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{1, 1, 8192}, {1, 1, 8192}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{1, 3, 8192}, {1, 3, 8192}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {3};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "1 1 1 1 1 1 1 1 3 12 2048 0 1 0 1 0 0 1 4 3 1 1 8192 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 600);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_Axis_1_test13)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT64;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 1, 1024}, {2, 1, 1024}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 2, 1024}, {2, 2, 1024}};
    opsParamInfos.axis = 1;
    int64_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int64_t>(1, ge::DT_INT64, repeatsValue, 1, const_tensors);

    string expectTilingData = "1 1 1 1 1 1 1 1 2 4 1 0 12 0 1 0 0 0 1 2 2 1 1024 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 611);
}

TEST_F(RepeatInterleaveTilingAscendC, ScalarGatherAndNormWorkload)
{
    struct Case {
        ge::DataType dtype;
        int64_t batch;
        int64_t axisDim;
        int64_t cp;
        int64_t repeat;
        uint64_t expectedKey;
    };
    const Case cases[] = {
        // 单核工作量超过门限时，仍优先匹配 Gather。
        {ge::DT_FLOAT16, 1, 65536, 64, 2, 101},
        {ge::DT_FLOAT16, 1, 65536, 64, 3, 611},
        {ge::DT_FLOAT16, 1, 65536, 65, 1, 611},
        {ge::DT_UINT8, 1, 65536, 128, 1, 101},
        {ge::DT_UINT8, 1, 65536, 128, 2, 611},
        {ge::DT_FLOAT, 1, 65536, 32, 2, 101},
        // 小 CP 无法 Gather，单核输出行数在 1024 的两侧。
        {ge::DT_FLOAT16, 1, 1, 1, 1024, 101},
        {ge::DT_FLOAT16, 1, 1, 1, 1025, 611},
        // 每行 128 B，单核输出恰好 64 KiB 或多一行。
        {ge::DT_FLOAT16, 1, 1, 64, 512, 101},
        {ge::DT_FLOAT16, 1, 1, 64, 513, 611},
        // 64 核按输入行切分，最忙核从 2 行增加到 3 行。
        {ge::DT_FLOAT16, 1, 128, 64, 256, 101},
        {ge::DT_FLOAT16, 1, 129, 64, 256, 611},
        {ge::DT_FLOAT16, 1, 57, 63, 7, 101},
        {ge::DT_FLOAT16, 1, 16, 63, 4096, 611},
        {ge::DT_FLOAT16, 1, 1, 65, 512, 611},
        {ge::DT_FLOAT16, 3, 65, 65, 83, 101},
        {ge::DT_FLOAT16, 3, 23, 65, 257, 611},
        {ge::DT_FLOAT16, 1, 17, 64, 4095, 611},
        {ge::DT_FLOAT16, 1, 1, 128, 1, 101},
        {ge::DT_FLOAT16, 1, 1, 129, 1, 611},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(testing::Message() << "batch=" << item.batch << ", axisDim=" << item.axisDim << ", cp=" << item.cp
                                        << ", repeat=" << item.repeat);
        const int64_t outAxis = item.axisDim * item.repeat;
        OpsParamInfosRepeatInterleave params;
        params.xDtype = item.dtype;
        params.repeatsDtype = ge::DT_INT64;
        params.yDtype = item.dtype;
        params.xShape = {{item.batch, item.axisDim, item.cp}, {item.batch, item.axisDim, item.cp}};
        params.repeatsShape = {{1}, {1}};
        params.yShape = {{item.batch, outAxis, item.cp}, {item.batch, outAxis, item.cp}};
        params.axis = 1;
        int64_t repeat = item.repeat;
        std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
        SetConstInput(1, ge::DT_INT64, &repeat, 1, constTensors);
        for (int64_t ubSize : {253952, 380928}) {
            SCOPED_TRACE(testing::Message() << "ubSize=" << ubSize);
            ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, item.expectedKey, std::nullopt, ubSize);
        }
    }
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_ZeroDim_Scalar_Axis_1_test14)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{}, {}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 6 1 1 0 0 0 0 10560 2 6 6 1 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_LargeCP_Float32_Axis_1_test15)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{1, 1, 4000000}, {1, 1, 4000000}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{1, 2, 4000000}, {1, 2, 4000000}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 1 1 1 62500 62500 64 10560 2 2 1 1 4000000 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Scalar_LargeCP_Int64_Axis_1_test16)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{1, 1, 4000000}, {1, 1, 4000000}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{1, 2, 4000000}, {1, 2, 4000000}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "64 64 1 1 1 62500 62500 64 6336 2 2 1 1 4000000 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 101);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_0_test20)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{10, 3, 4}, {10, 3, 4}};
    opsParamInfos.repeatsShape = {{10}, {10}};
    opsParamInfos.yShape = {{55, 3, 4}, {55, 3, 4}};
    opsParamInfos.axis = 0;
    const int64_t dataSize = 10;
    int32_t repeatsValue[dataSize] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "64 1 1 1 0 0 0 0 10560 -1 55 1 10 12 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_1_test21)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{64, 10, 4}, {64, 10, 4}};
    opsParamInfos.repeatsShape = {{10}, {10}};
    opsParamInfos.yShape = {{64, 55, 4}, {64, 55, 4}};
    opsParamInfos.axis = 1;
    const int64_t dataSize = 10;
    int32_t repeatsValue[dataSize] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "1 10 10 1 1 10 10 10 1 1 4 10 1 55 64 64 0 0 0 64 10 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_1_test22)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{32, 10, 4}, {32, 10, 4}};
    opsParamInfos.repeatsShape = {{10}, {10}};
    opsParamInfos.yShape = {{32, 55, 4}, {32, 55, 4}};
    opsParamInfos.axis = 1;
    const int64_t dataSize = 10;
    int32_t repeatsValue[dataSize] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "1 10 10 1 1 10 10 10 1 1 4 10 1 55 32 32 0 0 0 32 10 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_1_test23)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 10, 4}, {2, 10, 4}};
    opsParamInfos.repeatsShape = {{10}, {10}};
    opsParamInfos.yShape = {{2, 55, 4}, {2, 55, 4}};
    opsParamInfos.axis = 1;
    const int64_t dataSize = 10;
    int32_t repeatsValue[dataSize] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "64 2 1 1 0 0 0 0 10560 -1 55 2 10 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_1_test24)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 10, 4}, {2, 10, 4}};
    opsParamInfos.repeatsShape = {{10}, {10}};
    opsParamInfos.yShape = {{2, 55, 4}, {2, 55, 4}};
    opsParamInfos.axis = 1;
    const int64_t dataSize = 10;
    int32_t repeatsValue[dataSize] = {10, 9, 3, 4, 5, 6, 7, 8, 2, 1};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "64 2 1 1 0 0 0 0 10560 -1 55 2 10 4 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 102);
}

TEST_F(RepeatInterleaveTilingAscendC, Repeats_Tensor_Axis_1_test25)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 70, 256}, {2, 70, 256}};
    opsParamInfos.repeatsShape = {{70}, {70}};
    opsParamInfos.yShape = {{2, 1380, 256}, {2, 1380, 256}};
    opsParamInfos.axis = 1;
    const int64_t dataSize = 70;
    int32_t repeatsValue[dataSize] = {110, 120, 130, 100, 90, 150, 160, 80, 200, 120, 2, 2, 2, 2, 2, 2, 2, 2,
                                      2,   2,   2,   2,   2,  2,   2,   2,  2,   2,   2, 2, 2, 2, 2, 2, 2, 2,
                                      2,   2,   2,   2,   2,  2,   2,   2,  2,   2,   2, 2, 2, 2, 2, 2, 2, 2,
                                      2,   2,   2,   2,   2,  2,   2,   2,  2,   2,   2, 2, 2, 2, 2, 2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, dataSize, const_tensors);

    string expectTilingData = "1 70 70 1 1 70 70 70 -1 64 43 8 49 0 1 0 0 0 1 1380 2 70 256 ";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_SUCCESS, 3000);
}

template <typename RepeatType>
static void ExpectTensorRepeatSchedule(int64_t batch, int64_t repeatCount, int64_t cp, ge::DataType repeatType,
                                       uint64_t expectedKey, uint32_t expectedScheduleMode)
{
    const int64_t outputAxisSize = repeatCount * 2;
    const OpsParamInfosRepeatInterleave params{ge::DT_FLOAT,
                                               repeatType,
                                               ge::DT_FLOAT,
                                               {{batch, repeatCount, cp}, {batch, repeatCount, cp}},
                                               {{repeatCount}, {repeatCount}},
                                               {{batch, outputAxisSize, cp}, {batch, outputAxisSize, cp}},
                                               1};
    std::vector<RepeatType> repeats(repeatCount, 2);
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(1, repeatType, repeats.data(), repeatCount, constTensors);
    ExecuteTestCase(params, "", constTensors, ge::GRAPH_SUCCESS, expectedKey, expectedScheduleMode);
}

TEST_F(RepeatInterleaveTilingAscendC, SplitShapeInt32SchedulesBatchAt16KiB)
{
    ExpectTensorRepeatSchedule<int32_t>(2, 4095, 32, ge::DT_INT32, 201, 0);
    ExpectTensorRepeatSchedule<int32_t>(2, 4096, 32, ge::DT_INT32, 201, 1);
}

TEST_F(RepeatInterleaveTilingAscendC, SplitShapeInt64SchedulesBatchAt16KiB)
{
    ExpectTensorRepeatSchedule<int64_t>(2, 2047, 32, ge::DT_INT64, 202, 0);
    ExpectTensorRepeatSchedule<int64_t>(2, 2048, 32, ge::DT_INT64, 202, 1);
}

TEST_F(RepeatInterleaveTilingAscendC, SplitBatchSchedulesNormalForUbAndBatchForGm)
{
    ExpectTensorRepeatSchedule<int32_t>(64, 64, 4, ge::DT_INT32, 15000, 0);
    ExpectTensorRepeatSchedule<int32_t>(64, 2048, 4, ge::DT_INT32, 5000, 1);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_unsupported_dtype)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_DOUBLE;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_DOUBLE;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_dtype_mismatch_x_y)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_invalid_axis)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 5;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_axis_dim_zero)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 0, 4}, {2, 0, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 0, 4}, {2, 0, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_zero_dim_before_axis)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{0, 2, 4}, {0, 2, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{0, 4, 4}, {0, 4, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_zero_dim_after_axis)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{1, 2, 0}, {1, 2, 0}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{1, 4, 0}, {1, 4, 0}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_zero_dim_before_axis_tensor_repeats)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{0, 2, 4}, {0, 2, 4}};
    opsParamInfos.repeatsShape = {{2}, {2}};
    opsParamInfos.yShape = {{0, 4, 4}, {0, 4, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[2] = {2, 2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 2, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_repeats_dim_gt_1)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{3, 3}, {3, 3}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 9, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_repeats_shape_mismatch)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{5}, {5}};
    opsParamInfos.yShape = {{2, 6, 4}, {2, 6, 4}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[5] = {1, 2, 3, 4, 5};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 5, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_dim_num_mismatch)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{24}, {24}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_merge_dim_mismatch)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{2, 6, 5}, {2, 6, 5}};
    opsParamInfos.axis = 1;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string expectTilingData = "";
    ExecuteTestCase(opsParamInfos, expectTilingData, const_tensors, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_core_num_le_zero)
{
    OpsParamInfosRepeatInterleave opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.repeatsDtype = ge::DT_INT32;
    opsParamInfos.yDtype = opsParamInfos.xDtype;
    opsParamInfos.xShape = {{2, 3, 4}, {2, 3, 4}};
    opsParamInfos.repeatsShape = {{1}, {1}};
    opsParamInfos.yShape = {{4, 3, 4}, {4, 3, 4}};
    opsParamInfos.axis = 0;
    int32_t repeatsValue[1] = {2};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput<int32_t>(1, ge::DT_INT32, repeatsValue, 1, const_tensors);

    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::RepeatInterleaveCompileInfo compileInfo;
    compileInfo.coreNumAscendc = 0;
    compileInfo.ubSizeAscendc = 253952;

    std::string opType("RepeatInterleave");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    auto platformInfoPtr = parseContext->GetPlatformInfo();
    ASSERT_NE(platformInfoPtr, nullptr);
    ASSERT_TRUE(platformInfoPtr->Init());
    platformInfoPtr->SetPlatformRes("SoCInfo", socInfos);
    platformInfoPtr->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfoPtr->SetCoreNumByCoreType("AICore");
    platformInfoPtr->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleaveTilingAscendC, tiling_failed_ub_size_le_zero)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::RepeatInterleaveCompileInfo compileInfo;
    compileInfo.coreNumAscendc = 64;
    compileInfo.ubSizeAscendc = 0;

    std::string opType("RepeatInterleave");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    auto platformInfoPtr = parseContext->GetPlatformInfo();
    ASSERT_NE(platformInfoPtr, nullptr);
    ASSERT_TRUE(platformInfoPtr->Init());
    platformInfoPtr->SetPlatformRes("SoCInfo", socInfos);
    platformInfoPtr->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfoPtr->SetCoreNumByCoreType("AICore");
    platformInfoPtr->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
}
