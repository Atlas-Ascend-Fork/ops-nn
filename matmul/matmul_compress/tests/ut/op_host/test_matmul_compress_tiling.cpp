/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <string>

#include "base/err_mgr.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "../../../op_host/op_tiling/matmul_compress_tiling_base.h"
#include "../../../op_kernel/matmul_compress_tiling_data.h"

namespace {
// Positive-path inputs: A is [POSITIVE_A_DIM_0, POSITIVE_A_DIM_1], so transposeA decides which dimension becomes m
// and which becomes k. The serialized tiling data therefore exposes whether the attribute value was consumed.
constexpr int64_t POSITIVE_A_DIM_0 = 16;
constexpr int64_t POSITIVE_A_DIM_1 = 32;
constexpr int64_t POSITIVE_OUTPUT_N = 32;
constexpr int64_t POSITIVE_ATTR_TILING_K = 0;
constexpr int64_t POSITIVE_ATTR_TILING_N = 0;
constexpr size_t POSITIVE_INPUT_NUM = 2;
constexpr size_t POSITIVE_OUTPUT_NUM = 1;
constexpr uint32_t POSITIVE_IR_INSTANCE_NUM = 1;
constexpr size_t POSITIVE_WORKSPACE_NUM = 1;

// MatmulCompress is only supported on Ascend310P. Ascend910B is used by the host UT below purely as a probe:
// PpMatmulDefaultTilingData::SetBaseOp() consumes mmInfo.transB only when isNpuArch2002 is false, so a fake
// Ascend910B platform is the only place where the value assigned to params_.transB becomes observable.
constexpr char SOC_VERSION_ASCEND_310P[] = "Ascend310P";
constexpr char SOC_VERSION_ASCEND_910B[] = "Ascend910B";

// Expected n0/nLoop/coreLoop/blockDim of the Ascend910B probe case (m=16, n=32, coreNum=8, l0cSize=262144):
// the cost search picks m0=16/n0=32, and only the mmInfo.transB branch of SetBaseOp() then rewrites n0.
constexpr uint32_t PROBE_N0_WITHOUT_TRANS_B = 32;
constexpr uint32_t PROBE_N0_WITH_TRANS_B = 16;
constexpr uint32_t PROBE_N_LOOP_WITHOUT_TRANS_B = 1;
constexpr uint32_t PROBE_N_LOOP_WITH_TRANS_B = 2;
constexpr uint32_t PROBE_CORE_LOOP_WITHOUT_TRANS_B = 1;
constexpr uint32_t PROBE_CORE_LOOP_WITH_TRANS_B = 2;
constexpr uint32_t PROBE_BLOCK_DIM_WITHOUT_TRANS_B = 1;
constexpr uint32_t PROBE_BLOCK_DIM_WITH_TRANS_B = 2;

constexpr char PLATFORM_RES_VERSION[] = "version";
constexpr char PLATFORM_RES_SOC_INFO[] = "SoCInfo";
constexpr char PLATFORM_RES_AI_CORE_SPEC[] = "AICoreSpec";
constexpr char SOC_VERSION_KEY[] = "SoC_version";
constexpr char SHORT_SOC_VERSION_KEY[] = "Short_SoC_version";
constexpr char AI_CORE_CNT_KEY[] = "ai_core_cnt";
constexpr char AI_CORE_CNT_VALUE[] = "8";
constexpr char L2_SIZE_KEY[] = "l2_size";
constexpr char L2_SIZE_VALUE[] = "33554432";
constexpr char L0_A_SIZE_KEY[] = "l0_a_size";
constexpr char L0_B_SIZE_KEY[] = "l0_b_size";
constexpr char L0_C_SIZE_KEY[] = "l0_c_size";
constexpr char L1_SIZE_KEY[] = "l1_size";
constexpr char L0_A_B_SIZE_VALUE[] = "65536";
constexpr char L0_C_SIZE_VALUE[] = "262144";
constexpr char L1_SIZE_VALUE[] = "1048576";
constexpr char CORE_TYPE_AI_CORE[] = "AICore";

constexpr char OP_TYPE_MATMUL_COMPRESS[] = "MatmulCompress";
constexpr char ATTR_NAME_TRANSPOSE_A[] = "transposeA";
constexpr char ATTR_NAME_TRANSPOSE_B[] = "transposeB";
constexpr char ATTR_NAME_TILING_K[] = "tilingK";
constexpr char ATTR_NAME_TILING_N[] = "tilingN";

struct PositiveTilingOutcome {
    bool prepared{false};
    ge::graphStatus status{ge::GRAPH_FAILED};
    size_t errorCount{0};
    size_t dataSize{0};
    MatmulCompressTilingDataArch20 tilingData{};
};

// Runs the registered MatmulCompress tiling with all four op attrs present and returns the serialized tiling data.
// socVersion only selects the fake platform of the probe; it does not claim that MatmulCompress runs on it.
PositiveTilingOutcome RunTilingWithTransposeAttrs(bool transA, bool transB, const char* socVersion)
{
    PositiveTilingOutcome outcome;
    const int64_t expectedM = transA ? POSITIVE_A_DIM_1 : POSITIVE_A_DIM_0;
    const int64_t expectedK = transA ? POSITIVE_A_DIM_0 : POSITIVE_A_DIM_1;
    gert::StorageShape x1 = {{POSITIVE_A_DIM_0, POSITIVE_A_DIM_1}, {POSITIVE_A_DIM_0, POSITIVE_A_DIM_1}};
    // matmul_compress host tiling only reads the A and C shapes; keep B consistent with the case anyway.
    gert::StorageShape x2 = {{expectedK, POSITIVE_OUTPUT_N}, {expectedK, POSITIVE_OUTPUT_N}};
    gert::StorageShape output = {{expectedM, POSITIVE_OUTPUT_N}, {expectedM, POSITIVE_OUTPUT_N}};
    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return outcome;
    }
    std::map<std::string, std::string> version = {{SOC_VERSION_KEY, socVersion}, {SHORT_SOC_VERSION_KEY, socVersion}};
    std::map<std::string, std::string> socInfo = {{AI_CORE_CNT_KEY, AI_CORE_CNT_VALUE}, {L2_SIZE_KEY, L2_SIZE_VALUE}};
    std::map<std::string, std::string> coreSpec = {{L0_A_SIZE_KEY, L0_A_B_SIZE_VALUE},
                                                   {L0_B_SIZE_KEY, L0_A_B_SIZE_VALUE},
                                                   {L0_C_SIZE_KEY, L0_C_SIZE_VALUE},
                                                   {L1_SIZE_KEY, L1_SIZE_VALUE}};
    platformInfo.SetPlatformRes(PLATFORM_RES_VERSION, version);
    platformInfo.SetPlatformRes(PLATFORM_RES_SOC_INFO, socInfo);
    platformInfo.SetPlatformRes(PLATFORM_RES_AI_CORE_SPEC, coreSpec);
    platformInfo.SetCoreNumByCoreType(CORE_TYPE_AI_CORE);
    optiling::pp_matmul::HardwareInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(sizeof(MatmulCompressTilingDataArch20));
    auto workspace = gert::ContinuousVector::Create<size_t>(POSITIVE_WORKSPACE_NUM);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE_MATMUL_COMPRESS)
                      .NodeIoNum(POSITIVE_INPUT_NUM, POSITIVE_OUTPUT_NUM)
                      .IrInstanceNum({POSITIVE_IR_INSTANCE_NUM, POSITIVE_IR_INSTANCE_NUM})
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&output})
                      .NodeAttrs({{ATTR_NAME_TRANSPOSE_A, Ops::NN::AnyValue::CreateFrom<bool>(transA)},
                                  {ATTR_NAME_TRANSPOSE_B, Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                                  {ATTR_NAME_TILING_K, Ops::NN::AnyValue::CreateFrom<int64_t>(POSITIVE_ATTR_TILING_K)},
                                  {ATTR_NAME_TILING_N, Ops::NN::AnyValue::CreateFrom<int64_t>(POSITIVE_ATTR_TILING_N)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return outcome;
    }
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE_MATMUL_COMPRESS);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return outcome;
    }
    outcome.prepared = true;
    // Only observe the real tiling call, not diagnostics from context construction.
    (void)error_message::GetErrMgrRawErrorMessages();
    outcome.status = opImpl->tiling(context);
    outcome.errorCount = error_message::GetErrMgrRawErrorMessages().size();
    if (outcome.status != ge::GRAPH_SUCCESS) {
        return outcome;
    }
    outcome.dataSize = context->GetRawTilingData()->GetDataSize();
    if (outcome.dataSize == sizeof(MatmulCompressTilingDataArch20)) {
        std::memcpy(static_cast<void*>(&outcome.tilingData), context->GetRawTilingData()->GetData(),
                    sizeof(outcome.tilingData));
    }
    return outcome;
}

class MatmulCompressErrorReportTest : public testing::Test {
protected:
    void SetUp() override
    {
        savedContext_ = error_message::GetErrMgrContext();
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    void TearDown() override
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

private:
    error_message::ErrorManagerContext savedContext_;
};

TEST_F(MatmulCompressErrorReportTest, ZeroShapeDimensionReportsOneParameterError)
{
    gert::StorageShape x1 = {{0, 32}, {0, 32}};
    gert::StorageShape x2 = {{32, 16}, {32, 16}};
    gert::StorageShape output = {{0, 16}, {0, 16}};
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> version = {{"SoC_version", "Ascend310P"}, {"Short_SoC_version", "Ascend310P"}};
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "8"}, {"l2_size", "33554432"}};
    std::map<std::string, std::string> coreSpec = {
        {"l0_a_size", "65536"}, {"l0_b_size", "65536"}, {"l0_c_size", "262144"}, {"l1_size", "1048576"}};
    platformInfo.SetPlatformRes("version", version);
    platformInfo.SetPlatformRes("SoCInfo", socInfo);
    platformInfo.SetPlatformRes("AICoreSpec", coreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    optiling::pp_matmul::HardwareInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(1);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MatmulCompress")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&output})
                      .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"tilingK", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"tilingN", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetRawTilingData(), reinterpret_cast<gert::TilingData*>(tilingData.get()));
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulCompress")->tiling;
    ASSERT_NE(tiling, nullptr);
    // Only observe the real tiling call, not diagnostics from context construction.
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(tiling(context), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ1001");
    ASSERT_EQ(errors[0].args_key.size(), 1U);
    ASSERT_EQ(errors[0].args_value.size(), 1U);
    EXPECT_STREQ(errors[0].args_key[0].get(), "message");
    ASSERT_NE(errors[0].args_value[0], nullptr);
    EXPECT_NE(std::string(errors[0].args_value[0].get()).find("should not be zero"), std::string::npos);
}

TEST_F(MatmulCompressErrorReportTest, InsufficientTilingCapacityReportsOneExecutionError)
{
    gert::StorageShape x1 = {{16, 32}, {16, 32}};
    gert::StorageShape x2 = {{32, 16}, {32, 16}};
    gert::StorageShape output = {{16, 16}, {16, 16}};
    fe::PlatFormInfos platformInfo;
    optiling::pp_matmul::HardwareInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(1);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MatmulCompress")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetRawTilingData(), reinterpret_cast<gert::TilingData*>(tilingData.get()));
    ASSERT_EQ(context->GetRawTilingData()->GetCapacity(), 1U);
    optiling::matmul_compress::MatmulCompressTilingBase tiling(context);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ1008");
    ASSERT_EQ(errors[0].args_key.size(), 2U);
    ASSERT_EQ(errors[0].args_value.size(), 2U);
    EXPECT_STREQ(errors[0].args_key[0].get(), "opName");
    EXPECT_STREQ(errors[0].args_key[1].get(), "reason");
    ASSERT_NE(errors[0].args_value[1], nullptr);
    const std::string reason = errors[0].args_value[1].get();
    EXPECT_NE(reason.find("memcpy_s failed"), std::string::npos);
    EXPECT_NE(reason.find("required bytes="), std::string::npos);
    EXPECT_NE(reason.find("capacity bytes=1"), std::string::npos);
}

TEST_F(MatmulCompressErrorReportTest, MissingTransposeAReportsInvalidInput)
{
    gert::StorageShape x1 = {{16, 32}, {16, 32}};
    gert::StorageShape x2 = {{32, 16}, {32, 16}};
    gert::StorageShape output = {{16, 16}, {16, 16}};
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> version = {{"SoC_version", "Ascend310P"}, {"Short_SoC_version", "Ascend310P"}};
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "8"}, {"l2_size", "33554432"}};
    std::map<std::string, std::string> coreSpec = {
        {"l0_a_size", "65536"}, {"l0_b_size", "65536"}, {"l0_c_size", "262144"}, {"l1_size", "1048576"}};
    platformInfo.SetPlatformRes("version", version);
    platformInfo.SetPlatformRes("SoCInfo", socInfo);
    platformInfo.SetPlatformRes("AICoreSpec", coreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    optiling::pp_matmul::HardwareInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(1);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MatmulCompress")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulCompress")->tiling;
    ASSERT_NE(tiling, nullptr);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(tiling(context), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ0004");
    ASSERT_EQ(errors[0].args_key.size(), 2U);
    ASSERT_EQ(errors[0].args_value.size(), 2U);
    bool paramFound = false;
    for (size_t i = 0; i < errors[0].args_key.size(); ++i) {
        ASSERT_NE(errors[0].args_key[i], nullptr);
        if (std::string(errors[0].args_key[i].get()) == "param_name") {
            ASSERT_NE(errors[0].args_value[i], nullptr);
            EXPECT_STREQ(errors[0].args_value[i].get(), "transposeA");
            paramFound = true;
        }
    }
    EXPECT_TRUE(paramFound);
}

TEST_F(MatmulCompressErrorReportTest, MissingTransposeBReportsInvalidInput)
{
    gert::StorageShape x1 = {{16, 32}, {16, 32}};
    gert::StorageShape x2 = {{32, 16}, {32, 16}};
    gert::StorageShape output = {{16, 16}, {16, 16}};
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> version = {{"SoC_version", "Ascend310P"}, {"Short_SoC_version", "Ascend310P"}};
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "8"}, {"l2_size", "33554432"}};
    std::map<std::string, std::string> coreSpec = {
        {"l0_a_size", "65536"}, {"l0_b_size", "65536"}, {"l0_c_size", "262144"}, {"l1_size", "1048576"}};
    platformInfo.SetPlatformRes("version", version);
    platformInfo.SetPlatformRes("SoCInfo", socInfo);
    platformInfo.SetPlatformRes("AICoreSpec", coreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    optiling::pp_matmul::HardwareInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(1);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MatmulCompress")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x1, &x2})
                      .OutputShapes({&output})
                      .NodeAttrs({{"transposeA", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulCompress")->tiling;
    ASSERT_NE(tiling, nullptr);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(tiling(context), ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_STREQ(errors[0].error_id.get(), "EZ0004");
    ASSERT_EQ(errors[0].args_key.size(), 2U);
    ASSERT_EQ(errors[0].args_value.size(), 2U);
    bool paramFound = false;
    for (size_t i = 0; i < errors[0].args_key.size(); ++i) {
        ASSERT_NE(errors[0].args_key[i], nullptr);
        if (std::string(errors[0].args_key[i].get()) == "param_name") {
            ASSERT_NE(errors[0].args_value[i], nullptr);
            EXPECT_STREQ(errors[0].args_value[i].get(), "transposeB");
            paramFound = true;
        }
    }
    EXPECT_TRUE(paramFound);
}

TEST_F(MatmulCompressErrorReportTest, CompleteAttributesTilingSucceedsAndAppliesTransposeA)
{
    const auto noTranspose = RunTilingWithTransposeAttrs(false, false, SOC_VERSION_ASCEND_310P);
    // Only transposeA differs from noTranspose, so an m/k that is wrongly taken from transposeB fails here.
    const auto transposedA = RunTilingWithTransposeAttrs(true, false, SOC_VERSION_ASCEND_310P);
    // Both transpose attrs true is the canonical MatmulCompress call; it complements but never replaces the
    // isolated transposedA case above.
    const auto bothTransposed = RunTilingWithTransposeAttrs(true, true, SOC_VERSION_ASCEND_310P);

    ASSERT_TRUE(noTranspose.prepared);
    EXPECT_EQ(noTranspose.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(noTranspose.errorCount, 0U);
    ASSERT_EQ(noTranspose.dataSize, sizeof(MatmulCompressTilingDataArch20));
    // transposeA == false keeps A as [m, k].
    EXPECT_EQ(noTranspose.tilingData.m, static_cast<uint32_t>(POSITIVE_A_DIM_0));
    EXPECT_EQ(noTranspose.tilingData.k, static_cast<uint32_t>(POSITIVE_A_DIM_1));
    EXPECT_EQ(noTranspose.tilingData.n, static_cast<uint32_t>(POSITIVE_OUTPUT_N));

    ASSERT_TRUE(transposedA.prepared);
    EXPECT_EQ(transposedA.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(transposedA.errorCount, 0U);
    ASSERT_EQ(transposedA.dataSize, sizeof(MatmulCompressTilingDataArch20));
    // transposeA == true swaps m and k, so the attribute value is really consumed by GetMatMulInfo().
    EXPECT_EQ(transposedA.tilingData.m, static_cast<uint32_t>(POSITIVE_A_DIM_1));
    EXPECT_EQ(transposedA.tilingData.k, static_cast<uint32_t>(POSITIVE_A_DIM_0));
    EXPECT_EQ(transposedA.tilingData.n, static_cast<uint32_t>(POSITIVE_OUTPUT_N));

    ASSERT_TRUE(bothTransposed.prepared);
    EXPECT_EQ(bothTransposed.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(bothTransposed.errorCount, 0U);
    ASSERT_EQ(bothTransposed.dataSize, sizeof(MatmulCompressTilingDataArch20));
    // transposeB takes no part in m/k, so both-true keeps the same m and k as the isolated transposedA case.
    EXPECT_EQ(bothTransposed.tilingData.m, static_cast<uint32_t>(POSITIVE_A_DIM_1));
    EXPECT_EQ(bothTransposed.tilingData.k, static_cast<uint32_t>(POSITIVE_A_DIM_0));
    EXPECT_EQ(bothTransposed.tilingData.n, static_cast<uint32_t>(POSITIVE_OUTPUT_N));
}

TEST_F(MatmulCompressErrorReportTest, TransposeBValueIsAppliedOnNonArch2002Platform)
{
    // Ascend310P (arch2002) host tiling never consumes transB, so the value of params_.transB is probed on a fake
    // Ascend910B platform: SetBaseOp() rewrites n0 only when mmInfo.transB is true. Assigning transB from the
    // transposeA attribute, or inverting it, changes n0/nLoop/coreLoop/blockDim and fails these assertions.
    const auto withoutTransposeB = RunTilingWithTransposeAttrs(false, false, SOC_VERSION_ASCEND_910B);
    const auto withTransposeB = RunTilingWithTransposeAttrs(false, true, SOC_VERSION_ASCEND_910B);

    ASSERT_TRUE(withoutTransposeB.prepared);
    EXPECT_EQ(withoutTransposeB.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(withoutTransposeB.errorCount, 0U);
    ASSERT_EQ(withoutTransposeB.dataSize, sizeof(MatmulCompressTilingDataArch20));
    EXPECT_EQ(withoutTransposeB.tilingData.n0, PROBE_N0_WITHOUT_TRANS_B);
    EXPECT_EQ(withoutTransposeB.tilingData.nLoop, PROBE_N_LOOP_WITHOUT_TRANS_B);
    EXPECT_EQ(withoutTransposeB.tilingData.coreLoop, PROBE_CORE_LOOP_WITHOUT_TRANS_B);
    EXPECT_EQ(withoutTransposeB.tilingData.blockDim, PROBE_BLOCK_DIM_WITHOUT_TRANS_B);

    ASSERT_TRUE(withTransposeB.prepared);
    EXPECT_EQ(withTransposeB.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(withTransposeB.errorCount, 0U);
    ASSERT_EQ(withTransposeB.dataSize, sizeof(MatmulCompressTilingDataArch20));
    EXPECT_EQ(withTransposeB.tilingData.n0, PROBE_N0_WITH_TRANS_B);
    EXPECT_EQ(withTransposeB.tilingData.nLoop, PROBE_N_LOOP_WITH_TRANS_B);
    EXPECT_EQ(withTransposeB.tilingData.coreLoop, PROBE_CORE_LOOP_WITH_TRANS_B);
    EXPECT_EQ(withTransposeB.tilingData.blockDim, PROBE_BLOCK_DIM_WITH_TRANS_B);
}
} // namespace
