/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_batch_norm_v3_log_text_tiling.cpp
 * \brief 逐条执行 op_host 中改写过文案的 BatchNormV3 tiling 日志语句，每个用例的 covers 注释指向被覆盖的语句。
 */

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/batch_norm_v3_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

namespace {
// 执行 action，并返回期间算子上报到 ErrorManager 的原始错误项。
template <typename Action>
std::vector<ErrorManager::ErrorItem> CollectReportedErrors(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    std::vector<ErrorManager::ErrorItem> errors = manager.GetRawErrorMessages();
    (void)manager.GetRawErrorMessages();
    return errors;
}

// 把错误项的 error_message 拼成一段文本，便于做子串断言和失败时打印。
std::string JoinErrorMessages(const std::vector<ErrorManager::ErrorItem>& errors)
{
    std::string text;
    for (const auto& error : errors) {
        text += error.error_message;
        text += "\n";
    }
    return text;
}

// 取出 text 中紧跟在 prefix 之后的十进制整数；prefix 不存在或后面不是整数时返回 false。
bool FindIntAfter(const std::string& text, const char* prefix, int64_t& value)
{
    const size_t pos = text.find(prefix);
    if (pos == std::string::npos) {
        return false;
    }
    const char* begin = text.c_str() + pos + std::strlen(prefix);
    char* end = nullptr;
    value = std::strtoll(begin, &end, 10);
    return end != begin;
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// 一次 BatchNormV3 tiling 的输入：x，以及与 test_batch_norm_v3_tiling.cpp 相同的 5 个按通道数取形状的输入/输出。
struct TilingInput {
    gert::StorageShape xShape;
    ge::Format format = ge::FORMAT_ND;
    int64_t channel = 0;
    bool isTraining = true;
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType paramDtype = ge::DT_FLOAT; // weight/bias/running_mean/running_var 及两个 running 输出的 dtype
    int64_t ubSize = 245760;
    size_t tilingDataCapacity = 4096;
    int32_t badParamIndex = -1;          // 取 1~4 时，该输入的长度置为 channel - 1
    std::vector<int32_t> onlyPriorities; // 非空时只尝试这些优先级的模板
};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    uint64_t tilingKey = 0;
    std::vector<ErrorManager::ErrorItem> errors;
};

// 按 test_batch_norm_v3_tiling.cpp 的方式执行 tiling_parse 与 tiling 入口，并保留期间上报的错误项。
void RunTiling(const TilingInput& in, TilingResult& result)
{
    gert::StorageShape xShape = in.xShape;
    gert::StorageShape channelShape = MakeShape({in.channel});
    gert::StorageShape shortShape = MakeShape({in.channel - 1});
    gert::StorageShape gammaShape = in.badParamIndex == 1 ? shortShape : channelShape;
    gert::StorageShape betaShape = in.badParamIndex == 2 ? shortShape : channelShape;
    gert::StorageShape meanShape = in.badParamIndex == 3 ? shortShape : channelShape;
    gert::StorageShape varianceShape = in.badParamIndex == 4 ? shortShape : channelShape;
    gert::StorageShape yShape = in.xShape;
    gert::StorageShape outMeanShape = channelShape;
    gert::StorageShape outVarianceShape = channelShape;
    gert::StorageShape batchMeanShape = channelShape;
    gert::StorageShape batchRstdShape = channelShape;

    std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                                    std::to_string(in.ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::BatchNormV3CompileInfo compileInfo;

    std::string opType("BatchNormV3");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    char* compileInfoText = const_cast<char*>(compileInfoString.c_str());
    void* platformInfoPtr = reinterpret_cast<void*>(&platformInfo);
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({compileInfoText, platformInfoPtr})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(in.tilingDataCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &betaShape, &meanShape, &varianceShape})
                      .OutputShapes({&yShape, &outMeanShape, &outVarianceShape, &batchMeanShape, &batchRstdShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, in.xDtype, in.format, in.format)
                      .NodeInputTd(1, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, in.xDtype, in.format, in.format)
                      .NodeOutputTd(1, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, in.paramDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-05)},
                                  {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.1)},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(in.isTraining)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.errors = CollectReportedErrors([&] {
        if (in.onlyPriorities.empty()) {
            result.status = tilingFunc(tilingContext);
        } else {
            auto& registry = Ops::NN::Optiling::TilingRegistry::GetInstance();
            result.status = registry.DoTilingImpl(tilingContext, in.onlyPriorities);
        }
    });
    result.tilingKey = tilingContext->GetTilingKey();
}

// 同一输入配上正常容量的 tiling data，用来确认该 shape 落在哪个模板上。
void CheckTilingKey(const TilingInput& in, uint64_t expectedKey)
{
    TilingInput normal = in;
    normal.tilingDataCapacity = 4096;
    TilingResult result;
    RunTiling(normal, result);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS) << JoinErrorMessages(result.errors);
    EXPECT_EQ(result.tilingKey, expectedKey);
}

// 把 tiling data 的容量压到 8 字节：模板的 PostTiling 应拒绝，并在日志中给出带单位的两个字节数。
void CheckTilingDataCapacityRejection(const TilingInput& in)
{
    TilingInput tiny = in;
    tiny.tilingDataCapacity = 8;
    TilingResult result;
    RunTiling(tiny, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const std::string messages = JoinErrorMessages(result.errors);
    EXPECT_NE(messages.find("actual tiling data size "), std::string::npos) << messages;
    EXPECT_NE(messages.find(" bytes > context tiling data size 8 bytes"), std::string::npos) << messages;
}
} // namespace

// 参数向量长度为 63、与 x 的通道数 64 不一致时，CheckOneInputShape 上报 EZ0009，reason 给出期望长度与实际长度
// covers batch_norm_v3_tiling_arch35.cpp:228
class BatchNormV3LogTextParamShape : public testing::TestWithParam<int32_t> {};
TEST_P(BatchNormV3LogTextParamShape, check_one_input_shape_reports_expected_and_actual_first_dim)
{
    const int32_t index = GetParam();
    static const char* paramNames[5] = {"", "weight", "bias", "running_mean", "running_var"};
    TilingInput in;
    in.xShape = MakeShape({2, 64, 8, 8});
    in.channel = 64;
    in.badParamIndex = index;
    TilingResult result;
    RunTiling(in, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);

    // OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON 的成句只写 dlog，ErrorManager 里保存的是 EZ0009 与参数表。
    bool found = false;
    for (const auto& error : result.errors) {
        if (error.error_id != "EZ0009") {
            continue;
        }
        found = true;
        ASSERT_EQ(error.args_map.count("param_name"), 1U);
        ASSERT_EQ(error.args_map.count("reason"), 1U);
        EXPECT_EQ(error.args_map.at("param_name"), std::string(paramNames[index]));
        EXPECT_EQ(error.args_map.at("reason"),
                  std::string("the first dim of ") + paramNames[index] + " expected [64], but got [63]");
    }
    EXPECT_TRUE(found) << JoinErrorMessages(result.errors);
}
INSTANTIATE_TEST_SUITE_P(BatchNormV3LogText, BatchNormV3LogTextParamShape, testing::Values(1, 2, 3, 4));

// tiling data 容量只有 8 字节时，RA FullReduce 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_arch35.cpp:764
TEST(BatchNormV3LogTextTiling, ra_full_reduce_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({2, 8, 8, 64});
    in.format = ge::FORMAT_NHWC;
    in.channel = 64;
    CheckTilingKey(in, 400000U);
    CheckTilingDataCapacityRejection(in);
}

// 平台 UB 为 10 字节时 BlockSplitR 算出的 rUbFactor 为负数，模板记录 INFO 日志并让出，后续模板接手
// covers batch_norm_v3_tiling_block_split_r_arch35.cpp:284
TEST(BatchNormV3LogTextTiling, block_split_r_declines_when_r_ub_factor_is_negative)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 30000, 64});
    in.format = ge::FORMAT_NHWC;
    in.channel = 64;
    in.xDtype = ge::DT_FLOAT16;
    in.paramDtype = ge::DT_FLOAT16;
    in.ubSize = 10;
    TilingResult result;
    RunTiling(in, result);
    // 该 shape 下 BlockSplitR 适用（正常 UB 时 tiling key 为 600000），让出后链路继续走到 RA Welford(15000)。
    const std::string messages = JoinErrorMessages(result.errors);
    EXPECT_NE(messages.find("ubSizeCanUse is "), std::string::npos) << messages;
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// 平台 UB 为 67936 字节时 BlockSplitR 的 ubSizeCanUse 为 640 字节，rUbFactor 对齐后为 0，模板记录 INFO 日志并让出
// covers batch_norm_v3_tiling_block_split_r_arch35.cpp:266
TEST(BatchNormV3LogTextTiling, block_split_r_declines_when_r_ub_factor_is_zero)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 30000, 64});
    in.format = ge::FORMAT_NHWC;
    in.channel = 64;
    in.xDtype = ge::DT_FLOAT16;
    in.paramDtype = ge::DT_FLOAT16;
    in.ubSize = 67936; // ubSizeCanUse = 67936 - 256 - 224 - 65536 - 1280 = 640 < aAlignSize * 5 = 1280
    TilingResult result;
    RunTiling(in, result);
    // BlockSplitR 让出后由 RA Welford(500000) 承接。
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS) << JoinErrorMessages(result.errors);
    EXPECT_EQ(result.tilingKey, 500000U);
}

// tiling data 容量只有 8 字节时，BlockSplitR 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_block_split_r_arch35.cpp:339
TEST(BatchNormV3LogTextTiling, block_split_r_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 30000, 64});
    in.format = ge::FORMAT_NHWC;
    in.channel = 64;
    in.xDtype = ge::DT_FLOAT16;
    in.paramDtype = ge::DT_FLOAT16;
    CheckTilingKey(in, 600000U);
    CheckTilingDataCapacityRejection(in);
}

// 推理模板收到 NHWC 存储格式时记录不支持该格式的 INFO 日志并放弃
// covers batch_norm_v3_tiling_infer_arch35.cpp:224
TEST(BatchNormV3LogTextTiling, infer_template_declines_nhwc_storage_format)
{
    // InferLastChannel(90000) 排在 Infer(91000) 之前，且对 NHWC/NDHWC 恒适用；其余格式会先被训练模板以
    // GRAPH_FAILED 拒绝。因此 Infer 的格式分支只能单独驱动优先级 91000 的模板来执行。
    TilingInput in;
    in.xShape = MakeShape({4, 2, 2, 9});
    in.format = ge::FORMAT_NHWC;
    in.channel = 9;
    in.isTraining = false;
    in.onlyPriorities = {91000};
    TilingResult result;
    RunTiling(in, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// 平台 UB 为 10 字节时推理模板算不出正的 aInner，DoOpTiling 拒绝并给出各切分参数与 UB 大小
// covers batch_norm_v3_tiling_infer_arch35.cpp:306
TEST(BatchNormV3LogTextTiling, infer_do_op_tiling_rejects_non_positive_a_inner)
{
    TilingInput in;
    in.xShape = MakeShape({1, 8, 1, 128});
    in.channel = 8;
    in.isTraining = false;
    in.ubSize = 10;
    TilingResult result;
    RunTiling(in, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const std::string messages = JoinErrorMessages(result.errors);
    EXPECT_NE(messages.find("Invalid tiling params: aInner, b0Inner and b1Inner should be greater than 0."),
              std::string::npos)
        << messages;
    EXPECT_NE(messages.find("ubSize: 10 bytes"), std::string::npos) << messages;
    int64_t aInner = 1;
    ASSERT_TRUE(FindIntAfter(messages, "aInner: ", aInner)) << messages;
    EXPECT_LE(aInner, 0) << messages;
}

// tiling data 容量只有 8 字节时，Infer 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_infer_arch35.cpp:372
TEST(BatchNormV3LogTextTiling, infer_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({1, 8, 1, 128});
    in.channel = 8;
    in.isTraining = false;
    CheckTilingKey(in, 910000U);
    CheckTilingDataCapacityRejection(in);
}

// tiling data 容量只有 8 字节时，InferLastChannel 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_infer_last_channel_arch35.cpp:408
TEST(BatchNormV3LogTextTiling, infer_last_channel_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({2495, 2, 2, 319});
    in.format = ge::FORMAT_NHWC;
    in.channel = 319;
    in.isTraining = false;
    CheckTilingKey(in, 900000U);
    CheckTilingDataCapacityRejection(in);
}

// 平台 UB 为 10 字节时 RA Welford 的 ubSizeCanUse 为负数，BinaryAddTiling 拒绝并给出该值
// covers batch_norm_v3_tiling_ra_welford_arch35.cpp:96
TEST(BatchNormV3LogTextTiling, ra_welford_binary_add_tiling_rejects_non_positive_ub_size_can_use)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 1500, 4156});
    in.format = ge::FORMAT_NHWC;
    in.channel = 4156;
    in.ubSize = 10;
    TilingResult result;
    RunTiling(in, result);
    // 该 shape 下 RA FullReduce、BlockSplitR 均不适用，RA Welford 以 GRAPH_PARAM_INVALID 让出，
    // 整条链路最终由 Welford(30000) 以 GRAPH_FAILED 结束。
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const std::string messages = JoinErrorMessages(result.errors);
    EXPECT_NE(messages.find("ubSizeCanUse is "), std::string::npos) << messages;
    EXPECT_NE(messages.find(", which should be greater than 0."), std::string::npos) << messages;
    int64_t ubSizeCanUse = 1;
    ASSERT_TRUE(FindIntAfter(messages, "ubSizeCanUse is ", ubSizeCanUse)) << messages;
    EXPECT_LE(ubSizeCanUse, 0) << messages;
}

// tiling data 容量只有 8 字节时，RA Welford 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_ra_welford_arch35.cpp:172
TEST(BatchNormV3LogTextTiling, ra_welford_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 1500, 4156});
    in.format = ge::FORMAT_NHWC;
    in.channel = 4156;
    CheckTilingKey(in, 500000U);
    CheckTilingDataCapacityRejection(in);
}

// tiling data 容量只有 8 字节时，RARBlockSplitR 模板的 PostTiling 拒绝，日志给出带单位的两个字节数
// covers batch_norm_v3_tiling_rar_block_split_r_arch35.cpp:372
TEST(BatchNormV3LogTextTiling, rar_block_split_r_post_tiling_rejects_small_tiling_data_capacity)
{
    TilingInput in;
    in.xShape = MakeShape({4096, 16, 8});
    in.channel = 16;
    CheckTilingKey(in, 250000U);
    CheckTilingDataCapacityRejection(in);
}

// 平台 UB 为 10 字节时 Welford 的 ubSizeAlign 不为正，DoOpTiling 拒绝并给出 UB 总量与对齐后的可用量
// covers batch_norm_v3_tiling_welford_arch35.cpp:307
TEST(BatchNormV3LogTextTiling, welford_do_op_tiling_rejects_non_positive_ub_size_align)
{
    TilingInput in;
    in.xShape = MakeShape({1, 1, 1500, 4156});
    in.format = ge::FORMAT_NHWC;
    in.channel = 4156;
    in.ubSize = 10;
    TilingResult result;
    RunTiling(in, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    const std::string messages = JoinErrorMessages(result.errors);
    EXPECT_NE(messages.find("ub size 10 bytes is not enough, ubSizeAlign is "), std::string::npos) << messages;
    EXPECT_NE(messages.find(" bytes."), std::string::npos) << messages;
    int64_t ubSizeAlign = 1;
    ASSERT_TRUE(FindIntAfter(messages, "ubSizeAlign is ", ubSizeAlign)) << messages;
    EXPECT_LE(ubSizeAlign, 0) << messages;
}
