/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <stdlib.h>

#include <iostream>
#include <limits>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "base/err_mgr.h"
#include "register/tilingdata_base.h"

using namespace std;

struct TransQuantParamV2TilingTestParam {
    string caseName;

    // output
    uint32_t scaleLength;
    uint32_t offsetLength;
};

class TestTransQuantParamV2Tiling : public testing::TestWithParam<TransQuantParamV2TilingTestParam> {};

using namespace ge;
using namespace ut_util;

static void SplitStr2Vec(const string& input, const string& delimiter, vector<string>& output)
{
    auto delimiterLen = delimiter.size();
    std::string::size_type currPos = 0;
    std::string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }

    if (currPos < input.size()) {
        output.emplace_back(input.substr(currPos));
    }
}

struct TransQuantParamV2CompileInfo {};

static TransQuantParamV2TilingTestParam casesParams[] = {
    {"test_2_2", 2, 2},       {"test_1_1", 1, 1},       {"test_8193_8193", 8193, 8193},
    {"test_8193_1", 8193, 1}, {"test_1_8193", 1, 8193},
};

static void TestOneParamCase(const TransQuantParamV2TilingTestParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    std::vector<string> testParam;
    SplitStr2Vec(param.caseName.substr(param.caseName.find_first_of('_') + 1), "_", testParam);

    size_t idx = 0;
    int64_t shape = stol(testParam[idx++]);
    int64_t hasOffset = stol(testParam[idx++]);

    ge::DataType scaleDtype = ge::DT_FLOAT;
    ge::DataType offsetDtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_UINT64;

    gert::StorageShape scaleShape;
    gert::StorageShape offsetShape;
    gert::StorageShape outputShape;

    scaleShape.MutableStorageShape() = gert::Shape({shape});
    offsetShape.MutableStorageShape() = gert::Shape({shape});
    outputShape.MutableStorageShape() = gert::Shape({shape});
    scaleShape.MutableOriginShape() = scaleShape.MutableStorageShape();
    offsetShape.MutableOriginShape() = offsetShape.MutableStorageShape();
    outputShape.MutableOriginShape() = outputShape.MutableStorageShape();

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    TransQuantParamV2CompileInfo compileInfo;

    std::string opType("TransQuantParamV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&scaleShape, &offsetShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, offsetDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                             .Outputs({&compileInfoStr})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    ASSERT_EQ(tilingParseFunc(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_P(TestTransQuantParamV2Tiling, generalTest)
{
    TransQuantParamV2TilingTestParam param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_CASE_P(TQPV2, TestTransQuantParamV2Tiling, testing::ValuesIn(casesParams));

static void ThreadFunc(const TransQuantParamV2TilingTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const TransQuantParamV2TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

// ErrorManager raw message helpers (replaces weak-symbol capture)
static std::vector<std::string> g_ezCodes;
static bool g_ezCodesLoaded = false;

static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    g_ezCodes.clear();
    g_ezCodesLoaded = false;
}

static void LoadEZCodes()
{
    if (g_ezCodesLoaded) {
        return;
    }
    g_ezCodes.clear();
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& e : errors) {
        g_ezCodes.push_back(e.error_id == nullptr ? std::string() : std::string(e.error_id.get()));
    }
    g_ezCodesLoaded = true;
}

static bool HasEZCode(const std::string& code)
{
    LoadEZCodes();
    for (const auto& id : g_ezCodes) {
        if (id == code) {
            return true;
        }
    }
    return false;
}

static int GetEZCodeCount()
{
    LoadEZCodes();
    return static_cast<int>(g_ezCodes.size());
}

TEST_F(TestTransQuantParamV2Tiling, multi_thread)
{
    TestMultiThread(casesParams, sizeof(casesParams) / sizeof(TransQuantParamV2TilingTestParam), 3);
}
// namespace error_message

#define EXPECT_ERROR_CODE(expected) EXPECT_TRUE(HasEZCode(expected)) << "Expected error code " << expected

// After each test, verify no user-segment EZ1008/EZ1014 misused for internal-state failures
// (内部状态失败走 OP_LOGE 自带的 EZ9999; EZ1008/EZ1014 注册项缺 Possible Cause/Symptom, 用户无法闭环)
class Tqp2EzCodeGuard : public testing::EmptyTestEventListener {
public:
    void OnTestStart(const testing::TestInfo& test_info) override
    {
        InitErrMgr();
        (void)error_message::GetErrMgrErrorMessage(); // 清除上一用例残留捕获, 避免多算子联合UT下跨套件级联误判
    }
    void OnTestEnd(const testing::TestInfo& test_info) override
    {
        // 只守护本文件的测试套件, 框架层或其他算子用例的错误码不跨套件追责
        static const char* const guardedSuites[] = {"TestTransQuantParamV2Tiling"};
        bool guarded = false;
        for (const char* s : guardedSuites) {
            if (std::string(test_info.test_suite_name()) == s) {
                guarded = true;
                break;
            }
        }
        if (!guarded) {
            return;
        }
        if (HasEZCode("EZ1008") || HasEZCode("EZ1014")) {
            ADD_FAILURE() << "EZ1008/EZ1014 captured during test [" << test_info.name() << "] in " << test_info.file();
        }
    }
};
static const auto _inst_tqp2 = []() {
    testing::UnitTest::GetInstance()->listeners().Append(new Tqp2EzCodeGuard());
    return 0;
}();

// 错误码用例公共入口: 沿用原用例的 faker 搭建, 支持覆盖 round_mode、scale 原始形状与 tiling 容量
static ge::graphStatus RunTqp2TilingCase(int64_t roundMode, const gert::Shape& scaleOriShape, size_t tilingCap,
                                         const gert::Shape& offsetOriShape = gert::Shape({8}), bool hasOffset = true,
                                         bool supportGrouped = false, uint32_t* scaleLength = nullptr,
                                         uint32_t* blockDim = nullptr, uint32_t vectorCoreCnt = 48U,
                                         uint32_t cubeCoreCnt = 24U)
{
    gert::StorageShape scaleShape;
    gert::StorageShape offsetShape;
    gert::StorageShape outputShape;
    scaleShape.MutableStorageShape() = scaleOriShape;
    offsetShape.MutableStorageShape() = offsetOriShape;
    const bool useOffsetOut = hasOffset && (offsetOriShape.GetShapeSize() > scaleOriShape.GetShapeSize());
    outputShape.MutableStorageShape() = useOffsetOut ? offsetOriShape : scaleOriShape;
    scaleShape.MutableOriginShape() = scaleOriShape;
    offsetShape.MutableOriginShape() = offsetShape.MutableStorageShape();
    outputShape.MutableOriginShape() = outputShape.MutableStorageShape();

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compileInfoStr = std::string(R"({"hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0", )") +
                            R"("Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true, )" +
                            R"("Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, )" +
                            R"("UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032, )" +
                            R"("L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )" +
                            std::to_string(cubeCoreCnt) + R"(, "cube_core_cnt": )" + std::to_string(cubeCoreCnt) +
                            R"(, "vector_core_cnt": )" + std::to_string(vectorCoreCnt) +
                            R"(, "core_type_list": "CubeCore,VectorCore"}})";
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    TransQuantParamV2CompileInfo compileInfo;

    std::string opType("TransQuantParamV2");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto rawTilingData = gert::TilingData::CreateCap(tilingCap);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&scaleShape, hasOffset ? &offsetShape : nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(roundMode)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    if (supportGrouped) {
        intrinsics["Intrinsic_data_move_l12bt"] = "bf16";
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    const auto status = opImpl->tiling(tilingContext);
    if (status == ge::GRAPH_SUCCESS && scaleLength != nullptr) {
        *scaleLength = *reinterpret_cast<const uint32_t*>(tilingContext->GetRawTilingData()->GetData());
    }
    if (status == ge::GRAPH_SUCCESS && blockDim != nullptr) {
        *blockDim = tilingContext->GetBlockDim();
    }
    return status;
}

TEST_F(TestTransQuantParamV2Tiling, err_round_mode_ez0026)
{
    InitErrMgr();
    EXPECT_EQ(RunTqp2TilingCase(5, gert::Shape({8}), 4096), ge::GRAPH_FAILED);
    EXPECT_ERROR_CODE("EZ0026");
}

TEST_F(TestTransQuantParamV2Tiling, round_mode_int64_validation)
{
    const int64_t invalidModes[] = {-1,
                                    2,
                                    4294967295LL,
                                    4294967296LL,
                                    4294967297LL,
                                    -4294967296LL,
                                    -4294967295LL,
                                    std::numeric_limits<int64_t>::min(),
                                    std::numeric_limits<int64_t>::max()};
    for (int64_t mode : invalidModes) {
        SCOPED_TRACE(testing::Message() << "round_mode=" << mode);
        EXPECT_EQ(RunTqp2TilingCase(mode, gert::Shape({8}), 4096), ge::GRAPH_FAILED);
    }
    for (int64_t mode : {0, 1}) {
        SCOPED_TRACE(testing::Message() << "round_mode=" << mode);
        EXPECT_EQ(RunTqp2TilingCase(mode, gert::Shape({8}), 4096), ge::GRAPH_SUCCESS);
    }
}

TEST_F(TestTransQuantParamV2Tiling, err_scale_shape_invalid_ez0009)
{
    InitErrMgr();
    // 平台不支持 l12bt bf16 且 scale 为 (2,8), 不满足 (n,)/(1,n) 约束
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({2, 8}), 4096), ge::GRAPH_FAILED);
    EXPECT_ERROR_CODE("EZ0009");
}

TEST_F(TestTransQuantParamV2Tiling, RegisteredTilingSizeIsSufficientAndNecessary)
{
    auto data = optiling::CTilingDataClassFactory::GetInstance().CreateTilingDataInstance("TransQuantParamV2");
    ASSERT_NE(data, nullptr);
    const auto size = data->GetDataSize();
    ASSERT_GT(size, 0U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8}), size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8}), size - 1), ge::GRAPH_FAILED);
}

TEST_F(TestTransQuantParamV2Tiling, err_tiling_capacity_ez9999)
{
    InitErrMgr();
    // tiling 数据 12 字节 > 容量 8 字节, 触发 tiling 框架契约检查, 内部状态失败走 OP_LOGE 自带的 EZ9999
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8}), 8), ge::GRAPH_FAILED);
    EXPECT_ERROR_CODE("EZ9999");
}

TEST_F(TestTransQuantParamV2Tiling, element_count_boundaries)
{
    // Shape-only checks exercise the registered tiling function without allocating tensor data.
    uint32_t length = 0;
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({4294967295LL}), 4096, {}, false, true, &length), ge::GRAPH_SUCCESS);
    EXPECT_EQ(length, UINT32_MAX);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({65535, 65537}), 4096, {}, false, true, &length), ge::GRAPH_SUCCESS);
    EXPECT_EQ(length, UINT32_MAX);
    for (const auto& shape : {gert::Shape({4294967296LL}), gert::Shape({1, 4294967297LL}), gert::Shape({65536, 65536}),
                              gert::Shape({INT64_MAX, INT64_MAX}), gert::Shape({0}), gert::Shape({-1})}) {
        EXPECT_EQ(RunTqp2TilingCase(0, shape, 4096, {}, false, true), ge::GRAPH_FAILED);
    }
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({1}), 4096, gert::Shape({4294967296LL}), true, true), ge::GRAPH_FAILED);
}

TEST_F(TestTransQuantParamV2Tiling, multicore_block_dim_scaling)
{
    uint32_t blockDim = 0;
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8}), 4096, gert::Shape({8}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({255}), 4096, gert::Shape({255}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({256}), 4096, gert::Shape({256}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({511}), 4096, gert::Shape({511}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({512}), 4096, gert::Shape({512}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 2U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8193}), 4096, gert::Shape({8193}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 32U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({1}), 4096, gert::Shape({1, 8193}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 32U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({8193}), 4096, gert::Shape({8}), false, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 32U);
    EXPECT_EQ(RunTqp2TilingCase(0, gert::Shape({65536}), 4096, gert::Shape({65536}), true, false, nullptr, &blockDim),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 48U);
    // Fallback to AIC core count when AIV count is 0, and to 1 when both are 0.
    EXPECT_EQ(
        RunTqp2TilingCase(0, gert::Shape({65536}), 4096, gert::Shape({65536}), true, false, nullptr, &blockDim, 0, 8),
        ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 8U);
    EXPECT_EQ(
        RunTqp2TilingCase(0, gert::Shape({65536}), 4096, gert::Shape({65536}), true, false, nullptr, &blockDim, 0, 0),
        ge::GRAPH_SUCCESS);
    EXPECT_EQ(blockDim, 1U);
}
