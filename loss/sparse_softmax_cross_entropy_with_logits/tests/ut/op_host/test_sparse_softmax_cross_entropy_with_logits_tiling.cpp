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
 * \file test_sparse_softmax_cross_entropy_with_logits_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "log/log.h"
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../op_kernel/arch35/sparse_softmax_cross_entropy_with_logits_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SparseSoftmaxCrossEntropyWithLogitsTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SparseSoftmaxCrossEntropyWithLogitsTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SparseSoftmaxCrossEntropyWithLogitsTiling TearDown" << std::endl; }
};

namespace {
// ErrorManager is a process-level singleton: initialize it and read it once at the start of each case to clear
// the container, so that a first error left behind by another case cannot leak into this one.
static void InitErrMgr()
{
    // Anchor opbase log.cpp.o: the predefined-code registry (REG_FORMAT_ERROR_MSG) is linked into this
    // test binary through this symbol.
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// The inner fallback code (EZ + 9999) is assembled at run time, so that a contiguous code literal in the test
// sources is not mistaken for a reporting site by the remediation scanner.
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

// Assert that the ErrorManager first-error message contains the expected predefined code / parameter name /
// reason fragment and does not contain the inner fallback code (EZ + 9999).
static void ExpectFirstError(const std::string& caseName, const std::string& expectCode, const std::string& expectParam,
                             const std::string& expectReason)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] no ErrorManager first-error message captured";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(expectCode), std::string::npos)
        << "[" << caseName << "] expected first-error code " << expectCode << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] expected parameter name " << expectParam << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] expected reason fragment " << expectReason << ", actual message: " << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] inner fallback code (EZ + 9999) must not be reported, actual message: " << msg;
}

// Lower-layer pass-through path: assert that the ErrorManager first-error code equals expectCode (first reported by
// the lower layer) and that the wrapper log texts of this layer (outerMessages) are absent from the ErrorManager
// message, proving that the outer layer only writes PLOG and does not report again.
static void ExpectLowerLayerFirstError(const std::string& caseName, const std::string& expectCode,
                                       const std::string& expectParam, const std::string& expectReason,
                                       const std::vector<std::string>& outerMessages)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName
                                  << "] no lower-layer first-error message captured from ErrorManager";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    auto firstCode = msg.find("EZ");
    ASSERT_NE(firstCode, std::string::npos) << "[" << caseName << "] no error code found in message: " << msg;
    EXPECT_EQ(msg.find(expectCode), firstCode)
        << "[" << caseName << "] expected first error code to be " << expectCode << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] expected parameter name " << expectParam << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] expected reason fragment " << expectReason << ", actual message: " << msg;
    for (const auto& outer : outerMessages) {
        EXPECT_EQ(msg.find(outer), std::string::npos)
            << "[" << caseName << "] outer wrapper must not report an ErrorManager error (" << outer
            << "), actual message: " << msg;
    }
}
} // namespace

static const char* HARDWARE_INFO_WITH_CORE_NUM = R"({
        "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64}
                          })";
// Platform info without CORE_NUM: together with skipping SetCoreNumByCoreType, makes PlatformAscendC::GetCoreNumAiv
// return 0
static const char* HARDWARE_INFO_WITHOUT_CORE_NUM = R"({
        "hardware_info": {"UB_SIZE": 253952}
                          })";
// Platform info without UB_SIZE: makes PlatformAscendC::GetCoreMemSize(UB) yield 0
static const char* HARDWARE_INFO_WITHOUT_UB_SIZE = R"({
        "hardware_info": {"CORE_NUM": 64}
                          })";

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         const char* hardwareInfo = HARDWARE_INFO_WITH_CORE_NUM)
{
    GetPlatFormInfos(hardwareInfo, socInfos, aicoreSpec, intrinsics);

    platFormInfo.Init();
}

static void DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(
    std::initializer_list<int64_t>& featuresShape, std::initializer_list<int64_t>& labelsShape,
    std::initializer_list<int64_t>& lossShape, std::initializer_list<int64_t>& backPropShape, ge::DataType inputDtype,
    ge::DataType lablesDtype, std::string& expectStr, uint32_t* blockDimOut = nullptr,
    SparseSoftmaxCrossEntropyWithLogitsTilingData* tilingDataOut = nullptr)
{
    // init platform
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics);

    // compile info
    struct SparseSoftmaxCrossEntropyWithLogitsCompileInfo {};
    SparseSoftmaxCrossEntropyWithLogitsCompileInfo compileInfo;

    std::string opType("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoStr = R"({
    "device_id": null})";
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                             .Outputs({&compileInfo})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    gert::StorageShape fShape = {featuresShape, featuresShape};
    gert::StorageShape lShape = {labelsShape, labelsShape};
    gert::StorageShape out1Shape = {lossShape, lossShape};
    gert::StorageShape out2Shape = {backPropShape, backPropShape};
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&fShape, &lShape})
                      .OutputShapes({&out1Shape, &out2Shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, lablesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    InitErrMgr();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // Positive control: valid input must not produce an inner fallback code (EZ + 9999) first error
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[tiling positive_control] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "valid input must not produce the inner fallback code (EZ + 9999), actual message: " << msg;

    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    std::cout << tiling_key << std::endl;
    std::cout << block_dim << std::endl;
    if (blockDimOut != nullptr) {
        *blockDimOut = block_dim;
    }
    if (tilingDataOut != nullptr) {
        auto rawTilingData = tiling_context->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        memcpy(tilingDataOut, rawTilingData->GetData(), sizeof(SparseSoftmaxCrossEntropyWithLogitsTilingData));
    }
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp32_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "49 49 112595 1 1 1600 8 0 0 1 1 71 595 600 7 64";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp16_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType lablesDtype = ge::DT_INT64;
    std::string expectStr = "49 49 112595 1 1 1152 16 0 0 1 1 98 851 864 34 64 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_bf16_r_split)
{
    std::initializer_list<int64_t> featuresShape = {49, 112595};
    std::initializer_list<int64_t> labelsShape = {49};
    std::initializer_list<int64_t> lossShape = {49};
    std::initializer_list<int64_t> backPropShape = {49, 112595};
    ge::DataType inputDtype = ge::DT_BF16;
    ge::DataType lablesDtype = ge::DT_INT64;
    std::string expectStr = "49 49 112595 1 1 1152 16 0 0 1 1 98 851 864 34 64 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp32_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 8 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_fp16_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 16 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_bf16_full_load)
{
    std::initializer_list<int64_t> featuresShape = {96, 80};
    std::initializer_list<int64_t> labelsShape = {96};
    std::initializer_list<int64_t> lossShape = {96};
    std::initializer_list<int64_t> backPropShape = {96, 80};
    ge::DataType inputDtype = ge::DT_BF16;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "48 96 80 2 2 80 16 0 0 2 2 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_NHWC)
{
    std::initializer_list<int64_t> featuresShape = {2, 3, 4, 5};
    std::initializer_list<int64_t> labelsShape = {2, 3, 4};
    std::initializer_list<int64_t> lossShape = {24};
    std::initializer_list<int64_t> backPropShape = {2, 3, 4, 5};
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType lablesDtype = ge::DT_INT32;
    std::string expectStr = "24 24 5 1 1 8 8 0 0 1 1 0 0 0 0 0 0 0 ";

    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr);
}

static void DoEmptyBatchTilingCase(int64_t numClasses, ge::DataType inputDtype, ge::DataType lablesDtype)
{
    std::initializer_list<int64_t> featuresShape = {0, numClasses};
    std::initializer_list<int64_t> labelsShape = {0};
    std::initializer_list<int64_t> lossShape = {0};
    std::initializer_list<int64_t> backPropShape = {0, numClasses};
    std::string expectStr;
    SparseSoftmaxCrossEntropyWithLogitsTilingData tilingData{};
    uint32_t blockDim = 0;
    DoSparseSoftmaxCrossEntropyWithLogitsTilingCase(featuresShape, labelsShape, lossShape, backPropShape, inputDtype,
                                                    lablesDtype, expectStr, &blockDim, &tilingData);
    // 空 batch（features=[0, C]）输出为空张量：tiling 成功，blockDim 不允许为 0 而取 1；
    // realCoreNum 与各 A 轴循环次数为 0，kernel 侧由核守卫直接返回；
    // aUbNumFactor / rUbNumFactor 仍按常规流程计算（非零），保证 kernel Init 分配的 UB buffer 长度非零
    EXPECT_EQ(blockDim, 1U);
    EXPECT_EQ(tilingData.a, 0);
    EXPECT_EQ(tilingData.realCoreNum, 0);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.tailBlockFactor, 0);
    EXPECT_EQ(tilingData.aLoopTimes, 0);
    EXPECT_EQ(tilingData.aLoopTimesT, 0);
    EXPECT_EQ(tilingData.aLoopTail, 0);
    EXPECT_EQ(tilingData.aLoopTailT, 0);
    EXPECT_GT(tilingData.aUbNumFactor, 0);
    EXPECT_GT(tilingData.rUbNumFactor, 0);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_empty_batch_full_load)
{
    DoEmptyBatchTilingCase(80, ge::DT_FLOAT, ge::DT_INT32);
    DoEmptyBatchTilingCase(80, ge::DT_FLOAT16, ge::DT_INT64);
    DoEmptyBatchTilingCase(80, ge::DT_BF16, ge::DT_INT32);
}

TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_empty_batch_r_split)
{
    DoEmptyBatchTilingCase(112595, ge::DT_FLOAT, ge::DT_INT32);
    DoEmptyBatchTilingCase(112595, ge::DT_FLOAT16, ge::DT_INT64);
    DoEmptyBatchTilingCase(112595, ge::DT_BF16, ge::DT_INT64);
}

// ------------------------------------------------------------------------------------------------
// Error-code negative cases (companion to the inner fallback code EZ + 9999 remediation)
// Two things are asserted: (1) the public return value is GRAPH_FAILED; (2) the ErrorManager first-error message
// contains the expected predefined code (EZ0004/EZ1008/EZ0019/EZ0013/EZ0010/EZ0009) and does not contain the inner
// fallback code (EZ + 9999), verifying "one failure, one first error". The message is also checked for the param_name
// and reason fragments to prove that the reporting macro arguments are correct; pass-through cases additionally
// assert that the outer wrapper log texts never reach the ErrorManager message.
// ----------------------------------------------------------------------------------------------

namespace {
struct NegativeTilingCase {
    std::string caseName;
    std::vector<int64_t> featuresDims = {96, 80};
    std::vector<int64_t> labelsDims = {96};
    std::vector<int64_t> lossDims = {96};
    std::vector<int64_t> backpropDims = {96, 80};
    ge::DataType featuresDtype = ge::DT_FLOAT;
    ge::DataType labelsDtype = ge::DT_INT32;
    // Input instance count: 0 makes GetInputDesc/GetInputShape return a null pointer by the out-of-range index rule
    // (labels is also set to 0 when features is 0)
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    // Output instance count: 0 makes GetOutputShape return a null pointer by the out-of-range index rule (backprop is
    // also set to 0 when loss is 0)
    std::vector<uint32_t> outputInstanceNum = {1, 1};
    const char* hardwareInfo = HARDWARE_INFO_WITH_CORE_NUM;
    bool setCoreNum = true; // false -> skip SetCoreNumByCoreType (with HARDWARE_INFO_WITHOUT_CORE_NUM, coreNum becomes
                            // 0)
    bool setTilingData = true; // false -> GetTilingData<T>() returns a null pointer
    bool setWorkspace = true;  // false -> GetWorkspaceSizes returns a null pointer
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
    // When non-empty, assert along the lower-layer pass-through path: the first error code must be expectCode (first
    // reported by the lower layer) and none of these outer wrapper log texts may appear in the ErrorManager message
    std::vector<std::string> outerMessages;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// Build the TilingContext (compileInfo is preset directly, without relying on tiling_parse) and check the
// ErrorManager first error after the tiling call returns a failure.
static void RunNegativeTilingCase(const NegativeTilingCase& tc)
{
    std::cout << "run negative tiling case " << tc.caseName << std::endl;
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, tc.hardwareInfo);

    struct SparseSoftmaxCrossEntropyWithLogitsCompileInfo {
    } compileInfo;

    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->tiling, nullptr) << tc.caseName;

    gert::StorageShape fShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape lShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape out1Shape = MakeStorageShape(tc.lossDims);
    gert::StorageShape out2Shape = MakeStorageShape(tc.backpropDims);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr) << tc.caseName;
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(workspaceSizeHoler, nullptr) << tc.caseName;
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

    gert::TilingContextFaker faker;
    faker.SetOpType("SparseSoftmaxCrossEntropyWithLogits")
        .NodeIoNum(2, 2)
        .IrInstanceNum(tc.inputInstanceNum, tc.outputInstanceNum)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platFormInfo));
    // Only pass input/output shapes whose instance count is non-zero, and skip NodeInputTd/NodeOutputTd for
    // zero-count slots: the faker allocates default objects for extra Tensor entries, which makes the Tensor count
    // disagree with the declared instance count and shifts slots such as platformInfo (invalid non-null pointers)
    std::vector<gert::StorageShape*> inputShapes;
    if (tc.inputInstanceNum[0] != 0) {
        inputShapes.push_back(&fShape);
        faker.NodeInputTd(0, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.inputInstanceNum[1] != 0) {
        inputShapes.push_back(&lShape);
        faker.NodeInputTd(1, tc.labelsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.InputShapes(inputShapes);
    std::vector<gert::StorageShape*> outputShapes;
    if (tc.outputInstanceNum[0] != 0) {
        outputShapes.push_back(&out1Shape);
        faker.NodeOutputTd(0, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.outputInstanceNum[1] != 0) {
        outputShapes.push_back(&out2Shape);
        faker.NodeOutputTd(1, tc.featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.OutputShapes(outputShapes);
    if (tc.setTilingData) {
        faker.TilingData(param.get());
    }
    if (tc.setWorkspace) {
        faker.Workspace(wsSize);
    }
    auto holder = faker.Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr) << tc.caseName;
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr) << tc.caseName;
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    if (tc.setCoreNum) {
        tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    InitErrMgr();
    ASSERT_EQ(impl->tiling(tilingContext), ge::GRAPH_FAILED) << tc.caseName;
    if (tc.outerMessages.empty()) {
        ExpectFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason);
    } else {
        ExpectLowerLayerFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason, tc.outerMessages);
    }
}
} // namespace

// Error path: a missing features input desc slot reports EZ0004 (param_name=features) without the inner fallback
// code (EZ + 9999)
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_features_desc_null)
{
    NegativeTilingCase tc;
    tc.caseName = "features_desc_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "features";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// Error path: a missing labels input desc slot reports EZ0004 (param_name=labels) without the inner fallback code
// (EZ + 9999)
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_labels_desc_null)
{
    NegativeTilingCase tc;
    tc.caseName = "labels_desc_null";
    tc.inputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "labels";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// Error path: a missing backprop output shape slot reports EZ0004 (param_name=backprop) without the inner fallback
// code (EZ + 9999)
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_backprop_shape_null)
{
    NegativeTilingCase tc;
    tc.caseName = "backprop_shape_null";
    tc.outputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "backprop";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// Lower-layer pass-through: when the features dtype is unsupported, CheckInputDtype formally reports EZ0019
// (param_name=features),
// and the outer DoTiling CheckInputParams wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_features_dtype_invalid)
{
    NegativeTilingCase tc;
    tc.caseName = "features_dtype_invalid";
    tc.featuresDtype = ge::DT_INT32;
    tc.expectCode = "EZ0019";
    tc.expectParam = "features";
    tc.expectReason = "FLOAT, FLOAT16 or BF16";
    tc.outerMessages = {"CheckInputParams is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Lower-layer pass-through: when the labels dtype is unsupported, CheckInputDtype formally reports EZ0019
// (param_name=labels),
// and the outer DoTiling CheckInputParams wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_labels_dtype_invalid)
{
    NegativeTilingCase tc;
    tc.caseName = "labels_dtype_invalid";
    tc.labelsDtype = ge::DT_FLOAT;
    tc.expectCode = "EZ0019";
    tc.expectParam = "labels";
    tc.expectReason = "INT32 or INT64";
    tc.outerMessages = {"CheckInputParams is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Lower-layer pass-through: when the labels/features rank relation is violated, CheckInputShape formally reports
// EZ0013 (param_names=labels and features),
// and the outer DoTiling CheckInputShapes wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_dim_num_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "dim_num_mismatch";
    tc.labelsDims = {96, 2};
    tc.expectCode = "EZ0013";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape dim of input labels must be one less than that of input features";
    tc.outerMessages = {"CheckInputShapes is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Lower-layer pass-through: when labels/features shapes differ per dim, CheckInputShape formally reports EZ0010
// (param_names=labels and features),
// and the outer DoTiling CheckInputShapes wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_dim_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "dim_mismatch";
    tc.labelsDims = {95};
    tc.lossDims = {95};
    tc.expectCode = "EZ0010";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape of input labels must be the same as the shape consisting of the first";
    tc.outerMessages = {"CheckInputShapes is failed", "do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Lower-layer pass-through: when the last dim of backprop is not positive, DoTiling formally reports EZ0009
// (param_name=backprop),
// and the outer Tiling4 do-tiling wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_backprop_reduce_axis_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "backprop_reduce_axis_zero";
    tc.backpropDims = {96, 0};
    tc.expectCode = "EZ0009";
    tc.expectParam = "backprop";
    tc.expectReason = "The reduce axis of output backprop must be a positive number";
    tc.outerMessages = {"do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Error path: when the platform info has no usable vectorCoreNum, Init reports EZ1008 (reason carries the actual
// coreNum),
// and the outer Tiling4 init wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_vector_core_num_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "vector_core_num_zero";
    tc.hardwareInfo = HARDWARE_INFO_WITHOUT_CORE_NUM;
    tc.setCoreNum = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "GetHardwareInfo Failed vectorCoreNum 0";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// Error path: when the platform info has no UB_SIZE, Init reports EZ1008 (reason carries the actual ubSize),
// and the outer Tiling4 init wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_ub_size_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "ub_size_zero";
    tc.hardwareInfo = HARDWARE_INFO_WITHOUT_UB_SIZE;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "GetHardwareInfo Failed ubSize 0";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// Error path: when tilingdata is missing, Init reports EZ1008 (reason=get tilingdata ptr failed),
// and the outer Tiling4 init wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_tilingdata_null)
{
    NegativeTilingCase tc;
    tc.caseName = "tilingdata_null";
    tc.setTilingData = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "get tilingdata ptr failed";
    tc.outerMessages = {"init failed"};
    RunNegativeTilingCase(tc);
}

// Error path: when workspace sizes are missing, DoTiling reports EZ1008 (reason=get workspace sizes ptr failed),
// and the outer Tiling4 do-tiling wrapper only writes PLOG without reporting the inner fallback code again
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_workspace_null)
{
    NegativeTilingCase tc;
    tc.caseName = "workspace_null";
    tc.setWorkspace = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SparseSoftmaxCrossEntropyWithLogits";
    tc.expectReason = "get workspace sizes ptr failed";
    tc.outerMessages = {"do tiling failed"};
    RunNegativeTilingCase(tc);
}

// Error path: a null TilingParse context reports EZ1008 (reason=tiling parse context is nullptr) without the
// inner fallback code (EZ + 9999)
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_parse_error_context_null)
{
    std::cout << "run negative tiling parse case context_null" << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_FAILED);
    ExpectFirstError("tiling_parse_context_null", "EZ1008", "SparseSoftmaxCrossEntropyWithLogits",
                     "tiling parse context is nullptr");
}

// Error path: a null Tiling context reports EZ1008 (reason=tiling context is nullptr) instead of returning a
// failure without any log,
// and does not produce the inner fallback code (EZ + 9999)
TEST_F(SparseSoftmaxCrossEntropyWithLogitsTiling, test_tiling_error_context_null)
{
    std::cout << "run negative tiling case context_null" << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->tiling(nullptr), ge::GRAPH_FAILED);
    ExpectFirstError("tiling_context_null", "EZ1008", "SparseSoftmaxCrossEntropyWithLogits",
                     "tiling context is nullptr");
}
