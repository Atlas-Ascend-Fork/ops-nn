/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/ctc_loss_v2_grad_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class CTCLossV2GradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CTCLossV2Grad Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CTCLossV2Grad Tiling TearDown" << std::endl; }
};

TEST_F(CTCLossV2GradTiling, test_rt2_success)
{
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compile_info_string = R"({
                                    "hardware_info": {
                                        "BT_SIZE": 0,
                                        "load3d_constraints": "1",
                                        "Intrinsic_fix_pipe_l0c2out": false,
                                        "Intrinsic_data_move_l12ub": true,
                                        "Intrinsic_data_move_l0c2ub": true,
                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                        "UB_SIZE": 245760,
                                        "L2_SIZE": 33554432,
                                        "L1_SIZE": 524288,
                                        "L0A_SIZE": 65536,
                                        "L0B_SIZE": 65536,
                                        "L0C_SIZE": 131072,
                                        "CORE_NUM": 64
                                    }
                                })";
    // 获取平台信息
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // 初始化平台信息
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // 定义编译信息结构体，字段布局与op_host/arch35/ctc_loss_v2_grad_tiling_arch35.h中CTCLossV2GradForCompileInfo保持一致
    struct CTCLossV2GradCompileInfo {
        int32_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;

    // 获取操作符实现
    std::string op_type("CTCLossV2Grad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // 模拟 tilingParseFunc
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 2)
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    std::cout << "test>> kernel_holder.GetContext" << std::endl;

    // // 定义操作符和输入性状
    gert::StorageShape gradOutShape = {{1}, {1}};
    gert::StorageShape logProbsShape = {{32, 1, 1024}, {32, 1, 1024}};
    gert::StorageShape targetsShape = {{1, 32}, {1, 32}};
    gert::StorageShape inputLengthsShape = {{1}, {1}};
    gert::StorageShape targetLengthsShape = {{1}, {1}};
    gert::StorageShape lossShape = {{1}, {1}};
    gert::StorageShape logAlphaShape = {{1, 32, 65}, {1, 32, 65}};
    gert::StorageShape gradShape = {{32, 1, 1024}, {32, 1, 1024}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrList = {};

    // 模拟 tilingFunc
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("CTCLossV2Grad")
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&gradOutShape, &logProbsShape, &targetsShape, &inputLengthsShape,
                                    &targetLengthsShape, &lossShape, &logAlphaShape})
                      .OutputShapes({&gradShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")},
                                  {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    std::cout << "test>> holder.GetContext" << std::endl;

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    std::cout << "test>> holder.GetContext end" << std::endl;

    if (tiling_func == nullptr) {
        std::cout << "test>> tiling_func is nil" << std::endl;
    } else {
        std::cout << "test>> tiling_func is valid" << std::endl;
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

        auto realTilingKey = tiling_context->GetTilingKey();
        ASSERT_EQ(realTilingKey, 0);

        std::cout << "test>> holder.GetContext end" << std::endl;
    }
}
namespace {
std::string GetCtcGradTilingSocInfo()
{
    return R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536,
        "L0C_SIZE": 131072, "CORE_NUM": 64}})";
}

// 参数化执行 tiling：ioIn/ioOut 为 faker 声明的输入/输出数，未提供描述的尾部索引取 shape 时返回空指针
ge::graphStatus RunCtcGradTilingWithShapes(size_t ioIn, size_t ioOut, const std::vector<gert::StorageShape*>& inShapes,
                                           const std::vector<gert::StorageShape*>& outShapes,
                                           const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs,
                                           std::vector<uint8_t>* rawTilingOut = nullptr)
{
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = GetCtcGradTilingSocInfo();
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct CtcGradCompileInfoStub {
        int32_t totalCoreNum = 0;
        uint64_t ubSize = 0;
    } compile_info;
    std::string op_type("CTCLossV2Grad");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    auto tiling_func = opImpl->tiling;
    auto tiling_parse_func = opImpl->tiling_parse;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 2)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>());

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::TilingContextFaker builder;
    builder.SetOpType("CTCLossV2Grad").NodeIoNum(ioIn, ioOut);
    if (!inShapes.empty()) {
        builder.InputShapes(inShapes);
    }
    if (!outShapes.empty()) {
        builder.OutputShapes(outShapes);
    }
    for (size_t idx = 0; idx < ioIn; ++idx) {
        builder.NodeInputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t idx = 0; idx < ioOut; ++idx) {
        builder.NodeOutputTd(idx, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (!attrs.empty()) {
        builder.NodeAttrs(attrs);
    }
    auto holder = builder.CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ge::graphStatus status = tiling_func(tilingContext);
    if (status == ge::GRAPH_SUCCESS && rawTilingOut != nullptr) {
        const auto* raw = tilingContext->GetRawTilingData();
        const auto* data = static_cast<const uint8_t*>(raw->GetData());
        rawTilingOut->assign(data, data + raw->GetDataSize());
    }
    return status;
}

template <typename T>
T ReadTilingField(const void* raw, size_t capacity, const char* wanted)
{
    optiling::CTCLossV2GradTilingData4AscendC schema;
    size_t offset = 0;
    for (const auto& field : schema.GetFieldInfo()) {
        const std::string dtype = field.dtype_;
        size_t bytes = 0;
        if (dtype == "int64_t" || dtype == "uint64_t") {
            bytes = 8;
        } else if (dtype == "int32_t" || dtype == "uint32_t") {
            bytes = 4;
        } else if (dtype == "int8_t" || dtype == "uint8_t" || dtype == "char") {
            bytes = 1;
        } else {
            ADD_FAILURE() << "Unexpected tiling field dtype " << dtype;
            return T{};
        }
        if (std::string(field.classType_) == "1") {
            bytes *= field.arrSize_;
        }
        if (std::string(field.name_) == wanted) {
            if (bytes != sizeof(T) || offset + bytes > capacity) {
                ADD_FAILURE() << "Invalid serialized field " << wanted;
                return T{};
            }
            T value{};
            memcpy(&value, static_cast<const uint8_t*>(raw) + offset, sizeof(value));
            return value;
        }
        offset += bytes;
    }
    ADD_FAILURE() << "Missing tiling field " << wanted;
    return T{};
}

// 评审意见（#17178）：8 个 bool Init* 的空 shape 失败路径需 UT 看护。
// 7 个输入侧分支可构造：截短声明输入数（目标索引及之后 GetInputShape 返回空指针）；
// input 0（grad_out）位于头部，用 InputShapes 空槽位构造。
// 输出侧分支（InitGrad 的 GetOutputShape）在现有 TilingContextFaker 下不可构造：
// ioOut=0 时 Build 产出空 context，ioOut=1 且不提供 OutputShapes 时读取未初始化槽位崩溃，
// OutputShapes 重载不容忍空槽位（与 InputShapes 不同）。
struct CtcGradTilingNullShapeCases {
    gert::StorageShape gradOutShape = {{1}, {1}};
    gert::StorageShape logProbsShape = {{32, 1, 1024}, {32, 1, 1024}};
    gert::StorageShape targetsShape = {{1, 32}, {1, 32}};
    gert::StorageShape inputLengthsShape = {{1}, {1}};
    gert::StorageShape targetLengthsShape = {{1}, {1}};
    gert::StorageShape lossShape = {{1}, {1}};
    gert::StorageShape logAlphaShape = {{1, 32, 65}, {1, 32, 65}};
    gert::StorageShape gradShape = {{32, 1, 1024}, {32, 1, 1024}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
        {"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")},
        {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)}};

    // ioIn=1：仅提供 input 0，InitParamLogProbs 取 input 1 的 shape 得空指针
    ge::graphStatus LogProbsNull() { return RunCtcGradTilingWithShapes(1, 1, {&gradOutShape}, {&gradShape}, attrs); }

    // InputShapes 槽位 0 传空：InitParmaGradOut 取 input 0 的 shape 得空指针
    ge::graphStatus GradOutNull()
    {
        return RunCtcGradTilingWithShapes(7, 1,
                                          {nullptr, &logProbsShape, &targetsShape, &inputLengthsShape,
                                           &targetLengthsShape, &lossShape, &logAlphaShape},
                                          {&gradShape}, attrs);
    }

    // ioIn=2/3/4/5/6：依次使 InitTargets/InputLengths/TargetLengths/NegLogLikelihood/LogAlpha 取到空指针
    ge::graphStatus TargetsNull()
    {
        return RunCtcGradTilingWithShapes(2, 1, {&gradOutShape, &logProbsShape}, {&gradShape}, attrs);
    }

    ge::graphStatus InputLengthsNull()
    {
        return RunCtcGradTilingWithShapes(3, 1, {&gradOutShape, &logProbsShape, &targetsShape}, {&gradShape}, attrs);
    }

    ge::graphStatus TargetLengthsNull()
    {
        return RunCtcGradTilingWithShapes(4, 1, {&gradOutShape, &logProbsShape, &targetsShape, &inputLengthsShape},
                                          {&gradShape}, attrs);
    }

    ge::graphStatus NegLogLikelihoodNull()
    {
        return RunCtcGradTilingWithShapes(
            5, 1, {&gradOutShape, &logProbsShape, &targetsShape, &inputLengthsShape, &targetLengthsShape}, {&gradShape},
            attrs);
    }

    ge::graphStatus LogAlphaNull()
    {
        return RunCtcGradTilingWithShapes(
            6, 1, {&gradOutShape, &logProbsShape, &targetsShape, &inputLengthsShape, &targetLengthsShape, &lossShape},
            {&gradShape}, attrs);
    }
};
} // namespace

TEST_F(CTCLossV2GradTiling, test_rt2_check_shape_info_grad_out_batch_size_mismatch_failed)
{
    CtcGradTilingNullShapeCases cases;
    gert::StorageShape badGradOutShape = {{2}, {2}};
    EXPECT_EQ(RunCtcGradTilingWithShapes(
                  7, 1,
                  {&badGradOutShape, &cases.logProbsShape, &cases.targetsShape, &cases.inputLengthsShape,
                   &cases.targetLengthsShape, &cases.lossShape, &cases.logAlphaShape},
                  {&cases.gradShape}, cases.attrs),
              ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_log_probs)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.LogProbsNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_grad_out)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.GradOutNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_targets)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.TargetsNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_input_lengths)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.InputLengthsNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_target_lengths)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.TargetLengthsNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_neg_log_likelihood)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.NegLogLikelihoodNull(), ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_input_shape_null_log_alpha)
{
    CtcGradTilingNullShapeCases cases;
    EXPECT_EQ(cases.LogAlphaNull(), ge::GRAPH_FAILED);
}

// 以下 3 个用例看护 CheckShapeInfo 中 N / T / C 三处一致性校验的失败分支。
// 入参复用 CtcGradTilingNullShapeCases 的默认形状与 attrs，每个用例只替换一个 shape，
// 各输入/输出的维度数均保持合法，8 个 Init* 全部通过，失败点唯一落在目标校验。

// N 校验失败：仅把 input_lengths 改为 {2}（inputLengthsN=2 != batchSize=1），grad_out 保持默认 {1}。
// input_lengths 仍为 1 维，InitInputLengths 通过；产品代码用下标 0（INPUT_LENGTHS_N_DIM_INDEX）读取其 N，是合法维度。
TEST_F(CTCLossV2GradTiling, test_rt2_check_shape_info_batch_size_mismatch_failed)
{
    CtcGradTilingNullShapeCases cases;
    gert::StorageShape badInputLengthsShape = {{2}, {2}};
    EXPECT_EQ(RunCtcGradTilingWithShapes(
                  7, 1,
                  {&cases.gradOutShape, &cases.logProbsShape, &cases.targetsShape, &badInputLengthsShape,
                   &cases.targetLengthsShape, &cases.lossShape, &cases.logAlphaShape},
                  {&cases.gradShape}, cases.attrs),
              ge::GRAPH_FAILED);
}

// T 校验失败：仅把输出 grad 改为 {16,1,1024}（gradT=16 != maxInputLength=32）；gradN=1 使 N 校验通过
TEST_F(CTCLossV2GradTiling, test_rt2_check_shape_info_time_length_mismatch_failed)
{
    CtcGradTilingNullShapeCases cases;
    gert::StorageShape badGradShape = {{16, 1, 1024}, {16, 1, 1024}};
    EXPECT_EQ(RunCtcGradTilingWithShapes(
                  7, 1,
                  {&cases.gradOutShape, &cases.logProbsShape, &cases.targetsShape, &cases.inputLengthsShape,
                   &cases.targetLengthsShape, &cases.lossShape, &cases.logAlphaShape},
                  {&badGradShape}, cases.attrs),
              ge::GRAPH_FAILED);
}

// C 校验失败：仅把输出 grad 改为 {32,1,512}（gradC=512 != symbolSet=1024）；gradN=1、gradT=32 使 N/T 校验通过
TEST_F(CTCLossV2GradTiling, test_rt2_check_shape_info_symbol_set_mismatch_failed)
{
    CtcGradTilingNullShapeCases cases;
    gert::StorageShape badGradShape = {{32, 1, 512}, {32, 1, 512}};
    EXPECT_EQ(RunCtcGradTilingWithShapes(
                  7, 1,
                  {&cases.gradOutShape, &cases.logProbsShape, &cases.targetsShape, &cases.inputLengthsShape,
                   &cases.targetLengthsShape, &cases.lossShape, &cases.logAlphaShape},
                  {&badGradShape}, cases.attrs),
              ge::GRAPH_FAILED);
}

TEST_F(CTCLossV2GradTiling, test_rt2_empty_batch_thread_num_not_less_than_one)
{
    CtcGradTilingNullShapeCases cases;
    gert::StorageShape gradOutShape = {{0}, {0}};
    gert::StorageShape logProbsShape = {{4, 0, 20}, {4, 0, 20}};
    gert::StorageShape targetsShape = {{0, 1}, {0, 1}};
    gert::StorageShape lengthsShape = {{0}, {0}};
    gert::StorageShape logAlphaShape = {{0, 4, 3}, {0, 4, 3}};
    gert::StorageShape gradShape = {{4, 0, 20}, {4, 0, 20}};
    std::vector<uint8_t> rawTiling;
    ASSERT_EQ(RunCtcGradTilingWithShapes(7, 1,
                                         {&gradOutShape, &logProbsShape, &targetsShape, &lengthsShape, &lengthsShape,
                                          &lengthsShape, &logAlphaShape},
                                         {&gradShape}, cases.attrs, &rawTiling),
              ge::GRAPH_SUCCESS);
    const auto* raw = rawTiling.data();
    const size_t cap = rawTiling.size();
    EXPECT_EQ(ReadTilingField<int64_t>(raw, cap, "batchSize"), 0);
    EXPECT_GE(ReadTilingField<int64_t>(raw, cap, "blockDimX"), 1);
    EXPECT_GE(ReadTilingField<int64_t>(raw, cap, "blockDimY"), 1);
    EXPECT_GE(ReadTilingField<int64_t>(raw, cap, "logBetaThreadNum"), 1);
    EXPECT_GE(ReadTilingField<int64_t>(raw, cap, "updateLcabThreadNum"), 1);
    EXPECT_GE(ReadTilingField<int64_t>(raw, cap, "calGradThreadNum"), 1);
}
