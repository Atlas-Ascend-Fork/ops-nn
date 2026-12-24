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
 * \file test_batch_norm_tiling.cpp
 * \brief
 */

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/kernel_context.h"
#include "tiling_context_faker.h"
#include "exe_graph/runtime/tiling_data.h"
#include "exe_graph/runtime/continuous_vector.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../../op_host/arch35/batch_norm_tiling.h"
using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
constexpr int64_t DOUBLE_BUFFER_NUM = 2;
constexpr int64_t FLOAT16_BYTES_NUM = 2;
constexpr int64_t FLOAT32_BYTES_NUM = 4;
constexpr int64_t X_Y_QUEUE_NUM = 2;
constexpr int64_t SMALL_TENSOR_QUEUE_NUM = 6;

struct BatchNormInferLastChannelTilingDataForUt {
    int64_t totalTiles;
    int64_t tilesPerCore;
    int64_t usedCoreNums;
    int64_t totalALen;
    int64_t aOuter;
    int64_t bOuter;
    int64_t tileBlockALen;
    int64_t tileBlockATail;
    int64_t tileBlockAPaddingNum;
    int64_t tileBlockBLen;
    int64_t tileBlockBTail;
    float epsilon;
};

struct BatchNormInferTilingDataForUt {
    int64_t totalTiles;
    int64_t tilesPerCore;
    int64_t usedCoreNums;
    int64_t totalB0Len;
    int64_t totalALen;
    int64_t totalB1Len;
    int64_t b0Outer;
    int64_t aOuter;
    int64_t b1Outer;
    int64_t tileBlockB0Len;
    int64_t tileBlockB0Tail;
    int64_t tileBlockALen;
    int64_t tileBlockATail;
    int64_t tileBlockB1Len;
    int64_t tileBlockB1Tail;
    int64_t tileBlockAPaddingNum;
    float epsilon;
};

int64_t AlignUpForUt(int64_t value, int64_t align) { return ((value + align - 1) / align) * align; }

static void RunBatchNormInferTilingForTest(gert::StorageShape& xShape, ge::Format format, int64_t channel,
                                           uint64_t expectedTilingKey,
                                           BatchNormInferTilingDataForUt* inferTilingData = nullptr,
                                           BatchNormInferLastChannelTilingDataForUt* lastChannelTilingData = nullptr,
                                           const string& npuArch = "3510", int64_t ubSize = 245760)
{
    gert::StorageShape scaleShape = {{channel}, {channel}};
    gert::StorageShape reserveSpace3Shape = {{1}, {1}};

    // GetPlatFormInfos 会用 compile info 的 socVersion 查 g_socToNpuArchMap 重写 NpuArch（见 test_cube_util.cpp），
    // 960 系列必须写入对应的 Ascend960DT/Ascend960PR，tiling 侧才能取到 DAV_9201/DAV_9202。
    const char* socName = npuArch == "9201" ? "Ascend960DT" : (npuArch == "9202" ? "Ascend960PR" : "Ascend950");
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                               std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": ")" +
                               socName + "\"}\n                          }";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"NpuArch", npuArch}, {"Short_SoC_version", socName}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    // 钉住 faker 平台注入：socVersion 查表结果必须与请求架构一致，防止静默回落 3510。
    ASSERT_EQ(socVersion.at("NpuArch"), npuArch);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::BatchNormCompileInfo compileInfo;

    std::string opType("BatchNorm");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .SetOpType(opType)
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &scaleShape, &scaleShape, &scaleShape, &scaleShape})
                      .OutputShapes({&xShape, &scaleShape, &scaleShape, &scaleShape, &scaleShape, &reserveSpace3Shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, format, format)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, format, format)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NCHW")},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tilingContext->GetTilingKey(), expectedTilingKey);
    if (inferTilingData != nullptr) {
        auto rawTilingData = tilingContext->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        ASSERT_EQ(rawTilingData->GetDataSize(), sizeof(BatchNormInferTilingDataForUt));
        *inferTilingData = *reinterpret_cast<const BatchNormInferTilingDataForUt*>(rawTilingData->GetData());
    }
    if (lastChannelTilingData != nullptr) {
        auto rawTilingData = tilingContext->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        ASSERT_EQ(rawTilingData->GetDataSize(), sizeof(BatchNormInferLastChannelTilingDataForUt));
        *lastChannelTilingData = *reinterpret_cast<const BatchNormInferLastChannelTilingDataForUt*>(
            rawTilingData->GetData());
    }
}
// training 场景（is_training = true）的 tiling 入口，用于校验模板选择。
// tilingDataOut 非空时把 raw tiling data 原样带出，供逐字节比对。
// ubSize 可配，便于构造 UB 不足的降级场景；expectTilingFailure 为 true 时只断言 tiling 失败。
static void RunBatchNormTrainingTilingForTest(gert::StorageShape& xShape, ge::Format format, int64_t channel,
                                              uint64_t expectedTilingKey, std::string* tilingDataOut = nullptr,
                                              int64_t ubSize = 245760, bool expectTilingFailure = false)
{
    gert::StorageShape scaleShape = {{channel}, {channel}};
    gert::StorageShape reserveSpace3Shape = {{1}, {1}};

    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                               std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::BatchNormCompileInfo compileInfo;

    std::string opType("BatchNorm");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .SetOpType(opType)
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &scaleShape, &scaleShape, &scaleShape, &scaleShape})
                      .OutputShapes({&xShape, &scaleShape, &scaleShape, &scaleShape, &scaleShape, &reserveSpace3Shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, format, format)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, format, format)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NCHW")},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (expectTilingFailure) {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tilingContext->GetTilingKey(), expectedTilingKey);
    if (tilingDataOut != nullptr) {
        auto rawTilingData = tilingContext->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        tilingDataOut->assign(reinterpret_cast<const char*>(rawTilingData->GetData()), rawTilingData->GetDataSize());
    }
}
} // namespace

class BatchNormTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BatchNormTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BatchNormTiling TearDown" << std::endl; }
};

TEST_F(BatchNormTilingTest, batch_norm_tiling_ra_full_reduce_arch35_test_0)
{
    gert::StorageShape x_shape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape scale_shape = {{5}, {5}};
    gert::StorageShape reserve_space_3_shape = {{1}, {1}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::BatchNormCompileInfo compile_info;

    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .SetOpType(op_type)
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape})
                      .OutputShapes(
                          {&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape, &reserve_space_3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NHWC")}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 400000);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_nchw_float32_core8_arch35_test_0)
{
    gert::StorageShape x_shape = {{1, 2048, 7, 7}, {1, 2048, 7, 7}};
    gert::StorageShape scale_shape = {{2048}, {2048}};
    gert::StorageShape reserve_space_3_shape = {{1}, {1}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 8, "socVersion": "Ascend950"}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::BatchNormCompileInfo compile_info;

    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .SetOpType(op_type)
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    ASSERT_EQ(compile_info.coreNum, 8);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape})
                      .OutputShapes(
                          {&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape, &reserve_space_3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NCHW")},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 910000);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    ASSERT_GE(tilingData->GetDataSize(), sizeof(BatchNormInferTilingDataForUt));
    const auto* inferTilingData = reinterpret_cast<const BatchNormInferTilingDataForUt*>(tilingData->GetData());
    int64_t usedUbSize = DOUBLE_BUFFER_NUM *
                         (X_Y_QUEUE_NUM * inferTilingData->tileBlockB0Len * inferTilingData->tileBlockALen *
                              inferTilingData->tileBlockB1Len * FLOAT32_BYTES_NUM +
                          SMALL_TENSOR_QUEUE_NUM * inferTilingData->tileBlockALen * FLOAT32_BYTES_NUM);
    ASSERT_LE(usedUbSize, compile_info.ubSize);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_ncdhw_small_ab1_b0_boundary)
{
    BatchNormInferTilingDataForUt tilingData{};
    constexpr int64_t coreNum = 64;
    constexpr int64_t minSmallAB1B0Len = coreNum * 2;

    gert::StorageShape b0BelowShape = {{minSmallAB1B0Len - 1, 3, 1, 1, 2}, {minSmallAB1B0Len - 1, 3, 1, 1, 2}};
    RunBatchNormInferTilingForTest(b0BelowShape, ge::FORMAT_NCDHW, 3, 910000, &tilingData);
    EXPECT_EQ(tilingData.totalB0Len, minSmallAB1B0Len - 1);
    EXPECT_EQ(tilingData.totalALen, 3);
    EXPECT_EQ(tilingData.totalB1Len, 2);

    gert::StorageShape b0BoundaryShape = {{minSmallAB1B0Len, 3, 1, 1, 2}, {minSmallAB1B0Len, 3, 1, 1, 2}};
    RunBatchNormInferTilingForTest(b0BoundaryShape, ge::FORMAT_NCDHW, 3, 910000, &tilingData);
    EXPECT_EQ(tilingData.totalB0Len, minSmallAB1B0Len);
    EXPECT_EQ(tilingData.totalALen, 3);
    EXPECT_EQ(tilingData.totalB1Len, 2);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_nd_small_ab1)
{
    gert::StorageShape targetShape = {{65536, 1, 16}, {65536, 1, 16}};
    RunBatchNormInferTilingForTest(targetShape, ge::FORMAT_ND, 1, 911000);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_nchw_fp16_vector32_aligned_ub_arch35_test_0)
{
    gert::StorageShape x_shape = {{1, 512, 7, 7}, {1, 512, 7, 7}};
    gert::StorageShape scale_shape = {{512}, {512}};
    gert::StorageShape reserve_space_3_shape = {{1}, {1}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 131072, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 1, "socVersion": "Ascend950"}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::BatchNormCompileInfo compile_info;

    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .SetOpType(op_type)
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    compile_info.vectorLength = 32;
    ASSERT_EQ(compile_info.coreNum, 1);
    ASSERT_EQ(compile_info.ubSize, 131072);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape})
                      .OutputShapes(
                          {&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape, &reserve_space_3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NCHW")},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 910000);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    ASSERT_GE(tilingData->GetDataSize(), sizeof(BatchNormInferTilingDataForUt));
    const auto* inferTilingData = reinterpret_cast<const BatchNormInferTilingDataForUt*>(tilingData->GetData());
    ASSERT_EQ(inferTilingData->tileBlockALen, 233);
    ASSERT_EQ(inferTilingData->tileBlockB0Len, 1);
    ASSERT_EQ(inferTilingData->tileBlockB1Len, 64);

    int64_t xyBufferSize = inferTilingData->tileBlockB0Len * inferTilingData->tileBlockALen *
                           inferTilingData->tileBlockB1Len * FLOAT16_BYTES_NUM;
    int64_t paramBufferSize = inferTilingData->tileBlockALen * FLOAT32_BYTES_NUM;
    int64_t alignedUsedUbSize = DOUBLE_BUFFER_NUM *
                                (X_Y_QUEUE_NUM * AlignUpForUt(xyBufferSize, compile_info.blockSize) +
                                 SMALL_TENSOR_QUEUE_NUM * AlignUpForUt(paramBufferSize, compile_info.blockSize));
    ASSERT_EQ(alignedUsedUbSize, 130816);
    ASSERT_LE(alignedUsedUbSize, compile_info.ubSize);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_last_channel_small_a_b_boundary)
{
    gert::StorageShape belowShape = {{65535, 8, 1, 1}, {65535, 8, 1, 1}};
    RunBatchNormInferTilingForTest(belowShape, ge::FORMAT_NCHW, 8, 900000);

    gert::StorageShape boundaryShape = {{65536, 8, 1, 1}, {65536, 8, 1, 1}};
    RunBatchNormInferTilingForTest(boundaryShape, ge::FORMAT_NCHW, 8, 900000);

    gert::StorageShape targetShape = {{65537, 8, 1, 1}, {65537, 8, 1, 1}};
    RunBatchNormInferTilingForTest(targetShape, ge::FORMAT_NCHW, 8, 902000);
}

TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_nhwc_continuous_a)
{
    gert::StorageShape aOuterOneShape = {{8192, 1, 8, 33}, {8192, 1, 8, 33}};
    RunBatchNormInferTilingForTest(aOuterOneShape, ge::FORMAT_NHWC, 33, 900000);

    gert::StorageShape targetShapeA84 = {{256, 42, 42, 84}, {256, 42, 42, 84}};
    RunBatchNormInferTilingForTest(targetShapeA84, ge::FORMAT_NHWC, 84, 901000);

    gert::StorageShape targetShapeA168 = {{256, 42, 42, 168}, {256, 42, 42, 168}};
    RunBatchNormInferTilingForTest(targetShapeA168, ge::FORMAT_NHWC, 168, 901000);

    gert::StorageShape targetShapeA336 = {{256, 42, 42, 336}, {256, 42, 42, 336}};
    RunBatchNormInferTilingForTest(targetShapeA336, ge::FORMAT_NHWC, 336, 901000);

    BatchNormInferLastChannelTilingDataForUt tilingData{};
    gert::StorageShape unalignedAShape = {{8193, 1, 8, 65}, {8193, 1, 8, 65}};
    RunBatchNormInferTilingForTest(unalignedAShape, ge::FORMAT_NHWC, 65, 901000, nullptr, &tilingData);
    constexpr int64_t ubSize = 245760;
    constexpr int64_t vlFp32 = 64;
    constexpr int64_t paramNum = 6;
    int64_t paramAlignLen = (tilingData.tileBlockALen + vlFp32 - 1) / vlFp32 * vlFp32;
    int64_t paramBytes = DOUBLE_BUFFER_NUM * paramNum * FLOAT32_BYTES_NUM * paramAlignLen;
    int64_t paramCacheBytes = paramNum * FLOAT32_BYTES_NUM * paramAlignLen;
    int64_t xYBytes = tilingData.tileBlockBLen * tilingData.tileBlockALen * X_Y_QUEUE_NUM * DOUBLE_BUFFER_NUM *
                      FLOAT32_BYTES_NUM;
    EXPECT_LE(paramBytes + paramCacheBytes + xYBytes, ubSize);

    gert::StorageShape smallAShape = {{8192, 1, 8, 8}, {8192, 1, 8, 8}};
    RunBatchNormInferTilingForTest(smallAShape, ge::FORMAT_NHWC, 8, 900000);

    gert::StorageShape aOuterExceedShape = {{256, 16, 16, 512}, {256, 16, 16, 512}};
    RunBatchNormInferTilingForTest(aOuterExceedShape, ge::FORMAT_NHWC, 512, 900000);

    gert::StorageShape beyondContinuousAShape = {{256, 16, 16, 513}, {256, 16, 16, 513}};
    RunBatchNormInferTilingForTest(beyondContinuousAShape, ge::FORMAT_NHWC, 513, 900000);
}

// 960 系列（DAV_9201/DAV_9202）UB 增大到 384KB 后，基础路径 aInner 可能把整个 A 吞进单个 tile，
// totalTiles==1 退化为单核执行；修复仅对 960 生效：数据量达门限时退回单 VL 切 A 恢复并行度，
// 950（DAV_3510）同 UB 下保持单 tile 原行为（版本隔离对照）。
TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_last_channel_960_single_tile_core_split)
{
    constexpr int64_t ubSize960 = 393216; // 384KB，960 系列 UB 规格
    gert::StorageShape rnnShape = {{128, 1, 1, 128}, {128, 1, 1, 128}};

    // 960DT（DAV_9201）：单 tile 回退，aOuter=2 恢复双核
    BatchNormInferLastChannelTilingDataForUt tilingDt{};
    RunBatchNormInferTilingForTest(rnnShape, ge::FORMAT_NHWC, 128, 900000, nullptr, &tilingDt, "9201", ubSize960);
    EXPECT_EQ(tilingDt.totalTiles, 2);
    EXPECT_EQ(tilingDt.aOuter, 2);
    EXPECT_EQ(tilingDt.tileBlockALen, 64);
    EXPECT_EQ(tilingDt.tileBlockATail, 64);
    EXPECT_EQ(tilingDt.tileBlockAPaddingNum, 0);
    EXPECT_EQ(tilingDt.usedCoreNums, 2);

    // 960PR（DAV_9202）：与 960DT 行为一致
    BatchNormInferLastChannelTilingDataForUt tilingPr{};
    RunBatchNormInferTilingForTest(rnnShape, ge::FORMAT_NHWC, 128, 900000, nullptr, &tilingPr, "9202", ubSize960);
    EXPECT_EQ(tilingPr.totalTiles, 2);
    EXPECT_EQ(tilingPr.aOuter, 2);
    EXPECT_EQ(tilingPr.tileBlockALen, 64);
    EXPECT_EQ(tilingPr.usedCoreNums, 2);

    // 950（DAV_3510）同 UB：不回退，保持单 tile，验证修改只影响 960
    BatchNormInferLastChannelTilingDataForUt tilingA5{};
    RunBatchNormInferTilingForTest(rnnShape, ge::FORMAT_NHWC, 128, 900000, nullptr, &tilingA5, "3510", ubSize960);
    EXPECT_EQ(tilingA5.totalTiles, 1);
    EXPECT_EQ(tilingA5.aOuter, 1);
    EXPECT_EQ(tilingA5.tileBlockALen, 128);
    EXPECT_EQ(tilingA5.usedCoreNums, 1);
}

// 单 tile 回退的门限与触发条件：数据量 32KB 边界两侧行为不同；天然多 tile 的用例不受影响。
TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_last_channel_960_fallback_guard_conditions)
{
    constexpr int64_t ubSize960 = 393216;

    // totalBytes = 63*128*4 = 32256 < 32KB：低于门限，不回退
    gert::StorageShape belowShape = {{63, 1, 1, 128}, {63, 1, 1, 128}};
    BatchNormInferLastChannelTilingDataForUt tilingBelow{};
    RunBatchNormInferTilingForTest(belowShape, ge::FORMAT_NHWC, 128, 900000, nullptr, &tilingBelow, "9201", ubSize960);
    EXPECT_EQ(tilingBelow.totalTiles, 1);
    EXPECT_EQ(tilingBelow.aOuter, 1);
    EXPECT_EQ(tilingBelow.tileBlockALen, 128);
    EXPECT_EQ(tilingBelow.usedCoreNums, 1);

    // totalBytes = 64*128*4 = 32768：门限边界，回退
    gert::StorageShape boundaryShape = {{64, 1, 1, 128}, {64, 1, 1, 128}};
    BatchNormInferLastChannelTilingDataForUt tilingBoundary{};
    RunBatchNormInferTilingForTest(boundaryShape, ge::FORMAT_NHWC, 128, 900000, nullptr, &tilingBoundary, "9201",
                                   ubSize960);
    EXPECT_EQ(tilingBoundary.totalTiles, 2);
    EXPECT_EQ(tilingBoundary.aOuter, 2);
    EXPECT_EQ(tilingBoundary.tileBlockALen, 64);

    // aFactorMax < aInnerMax 的天然多 tile 用例（aInner=5, aOuter=4）：不触发回退，tiling 不变
    gert::StorageShape multiTileShape = {{64, 1, 1, 1024}, {64, 1, 1, 1024}};
    BatchNormInferLastChannelTilingDataForUt tilingMulti{};
    RunBatchNormInferTilingForTest(multiTileShape, ge::FORMAT_NHWC, 1024, 900000, nullptr, &tilingMulti, "9201",
                                   ubSize960);
    EXPECT_EQ(tilingMulti.totalTiles, 4);
    EXPECT_EQ(tilingMulti.aOuter, 4);
    EXPECT_EQ(tilingMulti.tileBlockALen, 320);
    EXPECT_EQ(tilingMulti.tileBlockATail, 64);
    EXPECT_EQ(tilingMulti.tileBlockAPaddingNum, 256);
}

// 小 C 紧凑行拷贝（仅 960 fp32）：行宽取真实 C 替代 VL 对齐宽度，32MB 门限（换算为 B0 下界）控制触发；
// 950 同 shape 保持原 VL 对齐 tiling（版本隔离），C 非 8 倍数与小数据量均不触发。
TEST_F(BatchNormTilingTest, batch_norm_tiling_infer_last_channel_960_compact_small_c)
{
    constexpr int64_t ubSize960 = 393216;

    // 960DT：C=24、totalBytes 约 43.5MB，紧凑切分行宽=24
    gert::StorageShape compactShape = {{453825, 1, 1, 24}, {453825, 1, 1, 24}};
    BatchNormInferLastChannelTilingDataForUt tilingDt{};
    RunBatchNormInferTilingForTest(compactShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingDt, "9201", ubSize960);
    EXPECT_EQ(tilingDt.tileBlockALen, 24);
    EXPECT_EQ(tilingDt.tileBlockATail, 24);
    EXPECT_EQ(tilingDt.tileBlockAPaddingNum, 0);
    EXPECT_EQ(tilingDt.aOuter, 1);
    EXPECT_EQ(tilingDt.tileBlockBLen, 887);
    EXPECT_EQ(tilingDt.tileBlockBTail, 568);
    EXPECT_EQ(tilingDt.bOuter, 512);
    EXPECT_EQ(tilingDt.totalTiles, 512);
    EXPECT_EQ(tilingDt.usedCoreNums, 64);

    // 960PR：与 960DT 行为一致
    BatchNormInferLastChannelTilingDataForUt tilingPr{};
    RunBatchNormInferTilingForTest(compactShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingPr, "9202", ubSize960);
    EXPECT_EQ(tilingPr.tileBlockALen, 24);
    EXPECT_EQ(tilingPr.totalTiles, 512);
    EXPECT_EQ(tilingPr.usedCoreNums, 64);

    // 950 同 UB：不紧凑，保持 VL 对齐行宽（版本隔离）
    BatchNormInferLastChannelTilingDataForUt tilingA5{};
    RunBatchNormInferTilingForTest(compactShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingA5, "3510", ubSize960);
    EXPECT_EQ(tilingA5.tileBlockALen, 64);
    EXPECT_EQ(tilingA5.tileBlockATail, 24);
    EXPECT_EQ(tilingA5.tileBlockAPaddingNum, 40);
    EXPECT_EQ(tilingA5.totalTiles, 1192);
    EXPECT_EQ(tilingA5.usedCoreNums, 63);

    // 32MB 门限精确边界（24*4B 行宽，B0 下界 349526）：下侧不触发
    gert::StorageShape belowShape = {{349525, 1, 1, 24}, {349525, 1, 1, 24}};
    BatchNormInferLastChannelTilingDataForUt tilingBelow{};
    RunBatchNormInferTilingForTest(belowShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingBelow, "9201", ubSize960);
    EXPECT_EQ(tilingBelow.tileBlockALen, 64);
    EXPECT_EQ(tilingBelow.tileBlockAPaddingNum, 40);
    EXPECT_EQ(tilingBelow.totalTiles, 918);

    // 边界上侧触发
    gert::StorageShape boundaryShape = {{349526, 1, 1, 24}, {349526, 1, 1, 24}};
    BatchNormInferLastChannelTilingDataForUt tilingBoundary{};
    RunBatchNormInferTilingForTest(boundaryShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingBoundary, "9201",
                                   ubSize960);
    EXPECT_EQ(tilingBoundary.tileBlockALen, 24);
    EXPECT_EQ(tilingBoundary.tileBlockAPaddingNum, 0);
    EXPECT_EQ(tilingBoundary.bOuter, 384);
    EXPECT_EQ(tilingBoundary.totalTiles, 384);

    // 精算预算的 cap 绑定带：均衡值 1000 超过精算上限 996，bInner 收在 cap 且 tile 数按核数对齐
    gert::StorageShape capBindShape = {{960000, 1, 1, 24}, {960000, 1, 1, 24}};
    BatchNormInferLastChannelTilingDataForUt tilingCap{};
    RunBatchNormInferTilingForTest(capBindShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingCap, "9201", ubSize960);
    EXPECT_EQ(tilingCap.tileBlockALen, 24);
    EXPECT_EQ(tilingCap.tileBlockBLen, 938);
    EXPECT_EQ(tilingCap.tileBlockBTail, 426);
    EXPECT_EQ(tilingCap.bOuter, 1024);
    EXPECT_EQ(tilingCap.totalTiles, 1024);
    EXPECT_EQ(tilingCap.usedCoreNums, 64);

    // 小数据量（9.6MB < 32MB）不触发
    gert::StorageShape smallBytesShape = {{100000, 1, 1, 24}, {100000, 1, 1, 24}};
    BatchNormInferLastChannelTilingDataForUt tilingSmall{};
    RunBatchNormInferTilingForTest(smallBytesShape, ge::FORMAT_NHWC, 24, 900000, nullptr, &tilingSmall, "9201",
                                   ubSize960);
    EXPECT_EQ(tilingSmall.tileBlockALen, 64);
    EXPECT_EQ(tilingSmall.totalTiles, 263);

    // C 非 8 倍数（行字节不满足 32B 对齐）不触发
    gert::StorageShape nonAlignShape = {{453825, 1, 1, 42}, {453825, 1, 1, 42}};
    BatchNormInferLastChannelTilingDataForUt tilingNonAlign{};
    RunBatchNormInferTilingForTest(nonAlignShape, ge::FORMAT_NHWC, 42, 900000, nullptr, &tilingNonAlign, "9201",
                                   ubSize960);
    EXPECT_EQ(tilingNonAlign.tileBlockALen, 64);
    EXPECT_EQ(tilingNonAlign.tileBlockATail, 42);
    EXPECT_EQ(tilingNonAlign.tileBlockAPaddingNum, 22);
    EXPECT_EQ(tilingNonAlign.totalTiles, 1192);
}

// ND 且 r0 > 1（x 折算成 r1=dim0, a=dim1, r0=其余）时应由 FullReduce(200000) 承接。
// 历史上 FullReduce / RARBlockSplitR 的 IsCapable 只收 NCHW/NCDHW，这类 shape 会落到
// 兜底的 Welford(300000)，而 Welford 不支持 r1*r0 <= vlFp32 的归约长度。
TEST_F(BatchNormTilingTest, batch_norm_tiling_nd_r0_gt_one_full_reduce_arch35)
{
    // r1*r0 = 32 < vlFp32(64)
    gert::StorageShape ndSmallShape = {{8, 512, 4}, {8, 512, 4}};
    RunBatchNormTrainingTilingForTest(ndSmallShape, ge::FORMAT_ND, 512, 200000);

    // r1*r0 = 64 == vlFp32
    gert::StorageShape ndVlShape = {{8, 512, 8}, {8, 512, 8}};
    RunBatchNormTrainingTilingForTest(ndVlShape, ge::FORMAT_ND, 512, 200000);

    // r1*r0 = 40，非 2 的幂
    gert::StorageShape ndNonPow2Shape = {{8, 512, 5}, {8, 512, 5}};
    RunBatchNormTrainingTilingForTest(ndNonPow2Shape, ge::FORMAT_ND, 512, 200000);

    // 4D ND
    gert::StorageShape nd4dShape = {{8, 512, 4, 1}, {8, 512, 4, 1}};
    RunBatchNormTrainingTilingForTest(nd4dShape, ge::FORMAT_ND, 512, 200000);
}

// 同 dims 的 ND 与 NCHW 折算出的 (r1, a, r0) 相同，模板与 tiling data 必须完全一致。
// kernel 侧只消费 tiling data，不感知 format，这条用例把该等价性钉住。
TEST_F(BatchNormTilingTest, batch_norm_tiling_nd_nchw_equivalence_arch35)
{
    gert::StorageShape ndShape = {{8, 512, 4}, {8, 512, 4}};
    gert::StorageShape nchwShape = {{8, 512, 4}, {8, 512, 4}};
    std::string ndTilingData;
    std::string nchwTilingData;
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 512, 200000, &ndTilingData);
    RunBatchNormTrainingTilingForTest(nchwShape, ge::FORMAT_NCHW, 512, 200000, &nchwTilingData);
    ASSERT_EQ(ndTilingData, nchwTilingData);

    gert::StorageShape ndBigShape = {{2048, 32, 16}, {2048, 32, 16}};
    gert::StorageShape nchwBigShape = {{2048, 32, 16}, {2048, 32, 16}};
    std::string ndBigTilingData;
    std::string nchwBigTilingData;
    RunBatchNormTrainingTilingForTest(ndBigShape, ge::FORMAT_ND, 32, 300000, &ndBigTilingData);
    RunBatchNormTrainingTilingForTest(nchwBigShape, ge::FORMAT_NCHW, 32, 300000, &nchwBigTilingData);
    ASSERT_EQ(ndBigTilingData, nchwBigTilingData);
}

// r1*r0 足够大、FullReduce 的 UB 判据过不去时，仍应落到 Welford(300000)，
// 确认 Welford 的 IsCapable 守卫没有把它本该承接的场景一起挡掉。
TEST_F(BatchNormTilingTest, batch_norm_tiling_large_reduce_still_welford_arch35)
{
    gert::StorageShape ndShape = {{2048, 32, 16}, {2048, 32, 16}};
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 32, 300000);

    gert::StorageShape nchwShape = {{2048, 32, 16}, {2048, 32, 16}};
    RunBatchNormTrainingTilingForTest(nchwShape, ge::FORMAT_NCHW, 32, 300000);
}

// a 小到满足 RARBlockSplitR 的 a * 2 < blockDim、且 r1 * r0 大到 FullReduce 的 UB 判据过不去时，
// 应落到 RARBlockSplitR(250000)。该模板只消费基类折算出的 (r1, a, r0)，
// 因此 ND 与同 dims 的 NCHW 必须落到同一模板。
TEST_F(BatchNormTilingTest, batch_norm_tiling_nd_rar_block_split_r_arch35)
{
    gert::StorageShape ndShape = {{4096, 16, 8}, {4096, 16, 8}};
    gert::StorageShape nchwShape = {{4096, 16, 4, 2}, {4096, 16, 4, 2}};
    std::string ndTilingData;
    std::string nchwTilingData;
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 16, 250000, &ndTilingData);
    RunBatchNormTrainingTilingForTest(nchwShape, ge::FORMAT_NCHW, 16, 250000, &nchwTilingData);
    ASSERT_EQ(ndTilingData, nchwTilingData);
}

// UB 不足时 Welford 的固定开销会超过总 UB。ubRemain 若按无符号数相减会下溢成巨大值，
// 进而算出无意义的切分参数却报 tiling 成功；这里断言其明确失败。
// r1 * r0 = 2048 远大于一个 VL，FullReduce 的 UB 判据在该 UB 下过不去，
// RARBlockSplitR 也因 a * 2 >= blockDim 拒收，故会落到 Welford。
TEST_F(BatchNormTilingTest, batch_norm_tiling_welford_ub_not_enough_arch35)
{
    gert::StorageShape ndShape = {{256, 512, 8}, {256, 512, 8}};
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 512, 0, nullptr, 1024, true);
}

// ubRemain 为正、但不足一个对齐单位的窗口：a = 512 时固定开销为
// smallUbSize(2304) + binaryAddBufSize(32) + blockSize * BLOCK_RESERVE_NUMBER(224) = 2560，
// UB = 2624 使 ubRemain = 64 > 0，但 ubSize = 64 / 24 = 2、ubSizeAlign 被向下对齐抹成 0。
// 只校验 ubRemain > 0 覆盖不到这一档，故校验放在对齐之后。
TEST_F(BatchNormTilingTest, batch_norm_tiling_welford_ub_align_to_zero_arch35)
{
    gert::StorageShape ndShape = {{256, 512, 8}, {256, 512, 8}};
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 512, 0, nullptr, 2624, true);
}

// ubSizeAlign 为正、但 parallelN 不足一个 VL 的窗口。同样的固定开销 2560，UB = 2752 使
// ubRemain = 192、ubSize = 192 / 24 = 8、ubSizeAlign = 8 通过了非零校验；随后 r0 = 8 >= 8
// 走第一分支，parallelN = 8 <= vlFp32(64)，binaryAddQuotient 退化成半个 VL、binaryAddLastNum
// 为 0，归约结果恒为 0。IsCapable 里按 r1 * r0(2048) 判的守卫对这一档无效——parallelN 恒
// 小于等于 r1 * r0，前者大于 vlFp32 推不出后者也大于——故守卫必须落在 parallelN 上。
TEST_F(BatchNormTilingTest, batch_norm_tiling_welford_parallel_n_below_vl_arch35)
{
    gert::StorageShape ndShape = {{256, 512, 8}, {256, 512, 8}};
    RunBatchNormTrainingTilingForTest(ndShape, ge::FORMAT_ND, 512, 0, nullptr, 2752, true);
}

namespace {
class InferProbe : public optiling::BatchNormTilingInferBase {
public:
    explicit InferProbe(gert::TilingContext* c) : BatchNormTilingInferBase(c) {}
    using BatchNormTilingInferBase::GetShapeAttrsInfo;
};
class TrainProbe : public optiling::BatchNormRegbaseTilingBase {
public:
    explicit TrainProbe(gert::TilingContext* c) : BatchNormRegbaseTilingBase(c) {}
    using BatchNormRegbaseTilingBase::GetShapeAttrsInfo;
};
struct MetadataCase {
    bool training;
    int missing;
};
class BatchNormMetadataError : public testing::TestWithParam<MetadataCase> {};
TEST_P(BatchNormMetadataError, ReportsOneFormalErrorThroughCaller)
{
    const auto p = GetParam();
    const bool training = p.training;
    gert::StorageShape x = {{2, 4, 2}, {2, 4, 2}};
    gert::StorageShape a = {{4}, {4}};
    gert::StorageShape reserve = {{1}, {1}};
    auto f = gert::TilingContextFaker();
    f.SetOpType("BatchNorm").NodeIoNum(5, 6).IrInstanceNum({1, 1, 1, 1U, 1U}, {1, 1, 1, 1, 1, 1});
    for (int i = 0; i < 5; ++i)
        f.NodeInputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    for (int i = 0; i < 6; ++i)
        f.NodeOutputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    std::vector<gert::StorageShape*> in = {&x, &a, &a, &a, &a};
    f.InputShapes(in)
        .OutputShapes(std::vector<gert::StorageShape*>{&x, &a, &a, &a, &a, &reserve})
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                    {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                    {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(training)}});
    static fe::PlatFormInfos platform;
    platform.Init();
    static optiling::BatchNormCompileInfo compileInfo{};
    static auto data = gert::TilingData::CreateCap(10240);
    static auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    f.CompileInfo(&compileInfo)
        .PlatformInfo(&platform)
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto h = f.Build();
    auto* c = h.GetContext<gert::TilingContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_NE(c->GetOptionalInputDesc(p.missing), nullptr);
    ASSERT_NE(c->GetOptionalInputShape(p.missing), nullptr);
    auto* chain = reinterpret_cast<gert::KernelContext*>(c)->MutableInput(p.missing);
    ASSERT_NE(chain, nullptr);
    void*& slot = chain->GetValue<void*>();
    void* saved = slot;
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    // Internal context fault injection; restore ownership before checking the result.
    slot = nullptr;
    const auto status = p.training ? TrainProbe(c).GetShapeAttrsInfo() : InferProbe(c).GetShapeAttrsInfo();
    slot = saved;
    const auto errors = manager.GetRawErrorMessages();
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    const auto& fields = errors[0].args_map;
    ASSERT_EQ(fields.count("opName"), 1U);
    EXPECT_EQ(fields.at("opName"), c->GetNodeName());
    ASSERT_EQ(fields.count("reason"), 1U);
    EXPECT_NE(fields.at("reason").find("shape metadata is missing"), std::string::npos);
    EXPECT_NE(fields.at("reason").find(p.missing == 3 ? "mean" : "variance"), std::string::npos);
}
TEST_P(BatchNormMetadataError, MissingOptionalDescriptorRejectedOnlyInInference)
{
    const auto p = GetParam();
    const bool training = p.training;
    gert::StorageShape x = {{2, 4, 2}, {2, 4, 2}};
    gert::StorageShape a = {{4}, {4}};
    gert::StorageShape reserve = {{1}, {1}};
    auto f = gert::TilingContextFaker();
    f.SetOpType("BatchNorm").NodeIoNum(3, 6).IrInstanceNum({1, 1, 1, 0U, 0U}, {1, 1, 1, 1, 1, 1});
    for (int i = 0; i < 3; ++i)
        f.NodeInputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    for (int i = 0; i < 6; ++i)
        f.NodeOutputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    std::vector<gert::StorageShape*> in = {&x, &a, &a};
    f.InputShapes(in)
        .OutputShapes(std::vector<gert::StorageShape*>{&x, &a, &a, &a, &a, &reserve})
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                    {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                    {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(training)}});
    static fe::PlatFormInfos platform;
    platform.Init();
    static optiling::BatchNormCompileInfo compileInfo{};
    static auto data = gert::TilingData::CreateCap(10240);
    static auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    f.CompileInfo(&compileInfo)
        .PlatformInfo(&platform)
        .TilingData(data.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto h = f.Build();
    auto* c = h.GetContext<gert::TilingContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->GetOptionalInputDesc(3), nullptr);
    ASSERT_EQ(c->GetOptionalInputDesc(4), nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    const auto status = p.training ? TrainProbe(c).GetShapeAttrsInfo() : InferProbe(c).GetShapeAttrsInfo();
    const auto errors = manager.GetRawErrorMessages();
    if (training) {
        EXPECT_EQ(status, ge::GRAPH_SUCCESS);
        EXPECT_TRUE(errors.empty());
    } else {
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_NE(errors[0].error_id, "EZ9999");
    }
}
INSTANTIATE_TEST_SUITE_P(TrainingAndInference, BatchNormMetadataError,
                         testing::Values(MetadataCase{true, 3}, MetadataCase{true, 4}, MetadataCase{false, 3},
                                         MetadataCase{false, 4}));
} // namespace
namespace {
static ge::graphStatus RunBatchNormBlockSplitR(gert::StorageShape& x_shape, int64_t channel, int64_t ubSize,
                                               uint64_t& tilingKey)
{
    gert::StorageShape scale_shape = {{channel}, {channel}};
    gert::StorageShape reserve_space_3_shape = {{1}, {1}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                                 std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    soc_version["NpuArch"] = "9201";

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::BatchNormCompileInfo compile_info;

    std::string op_type("BatchNorm");
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    EXPECT_NE(op_impl, nullptr);
    if (op_impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    EXPECT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape})
                      .OutputShapes(
                          {&x_shape, &scale_shape, &scale_shape, &scale_shape, &scale_shape, &reserve_space_3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NHWC")},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version);

    auto status = tiling_func(tiling_context);
    tilingKey = tiling_context->GetTilingKey();
    return status;
}
} // namespace

TEST_F(BatchNormTilingTest, batch_norm_block_split_r_error_branches)
{
    gert::StorageShape x_shape = {{1, 1, 30000, 64}, {1, 1, 30000, 64}};

    uint64_t key = 0;
    EXPECT_EQ(RunBatchNormBlockSplitR(x_shape, 64, 4096, key), ge::GRAPH_SUCCESS);
    EXPECT_NE(key, 600000);

    key = 0;
    EXPECT_EQ(RunBatchNormBlockSplitR(x_shape, 64, 20000, key), ge::GRAPH_SUCCESS);
    EXPECT_NE(key, 600000);

    key = 0;
    EXPECT_EQ(RunBatchNormBlockSplitR(x_shape, 64, 60000, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 600000);
}
