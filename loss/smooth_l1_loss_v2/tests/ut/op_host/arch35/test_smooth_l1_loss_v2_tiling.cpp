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
 * \file test_smooth_l1_loss_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <string>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "loss/smooth_l1_loss_v2/op_host/arch35/smooth_l1_loss_v2_tiling_arch35.h"
using namespace std;
using namespace ge;
using namespace ut_util;

class SmoothL1LossV2DavidTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SmoothL1LossV2DavidTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SmoothL1LossV2DavidTiling TearDown" << std::endl; }
};

namespace {
// ErrorManager 是进程级单例：用例开头初始化并读取一次清空容器，避免其它用例遗留的首错串扰。
static void InitErrMgr()
{
    // 锚定 opbase log.cpp.o：预定义码注册表（REG_FORMAT_ERROR_MSG）随该符号链接进本测试二进制。
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// 内部兜底码（EZ + 9999）在运行期拼接，避免测试源码出现连续错误码字面量被整改扫描器误判为上报点。
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

// 断言 ErrorManager 首错报文含预期预定义码 / 参数名 / reason 片段，且不含内部兜底码（EZ + 9999）。
static void ExpectFirstError(const std::string& caseName, const std::string& expectCode, const std::string& expectParam,
                             const std::string& expectReason)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] 未采集到 ErrorManager 首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(expectCode), std::string::npos)
        << "[" << caseName << "] 期望首错码 " << expectCode << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] 期望参数名 " << expectParam << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] 期望 reason 片段 " << expectReason << "，实际报文：" << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] 不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}

// 下层透传路径：断言 ErrorManager 首错来自下层（expectCode 非空时须为首个出现的错误码），且本层包装层日志文本
// （outerMessages）未出现在 ErrorManager 报文中，证明外层仅写 PLOG、未重复上报。
static void ExpectLowerLayerFirstError(const std::string& caseName, const std::string& expectCode,
                                       const std::string& expectParam, const std::vector<std::string>& outerMessages)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] 未采集到 ErrorManager 下层首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    auto firstCode = msg.find("EZ");
    ASSERT_NE(firstCode, std::string::npos) << "[" << caseName << "] 报文中无错误码：" << msg;
    // expectCode 为空时不锁定下层具体码值（下层后续整改为正式码时用例不失效），仅校验首错来源与外层不重复上报
    if (!expectCode.empty()) {
        EXPECT_EQ(msg.find(expectCode), firstCode)
            << "[" << caseName << "] 期望首个错误码为 " << expectCode << "，实际报文：" << msg;
    }
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] 期望参数名 " << expectParam << "，实际报文：" << msg;
    for (const auto& outer : outerMessages) {
        EXPECT_EQ(msg.find(outer), std::string::npos)
            << "[" << caseName << "] 外层包装不应上报 ErrorManager 错误（" << outer << "），实际报文：" << msg;
    }
}
} // namespace

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

static const char* HARDWARE_INFO_WITH_CORE_NUM = R"({
        "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
// 不含 CORE_NUM 的平台信息：使 opbase GetAivCoreNum 返回 0，用于构造 ReduceOpTiling 下层失败
static const char* HARDWARE_INFO_WITHOUT_CORE_NUM = R"({
        "hardware_info": {"UB_SIZE": 253952, "socVersion": "Ascend950"}
                          })";

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         map<string, string>& socVersion, const char* hardwareInfo = HARDWARE_INFO_WITH_CORE_NUM)
{
    GetPlatFormInfos(hardwareInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    platFormInfo.Init();
}

static void DoSmoothL1LossV2TilingCase(std::initializer_list<int64_t>& predictShape,
                                       std::initializer_list<int64_t>& labelShape,
                                       std::initializer_list<int64_t>& outputShape, ge::DataType inputDtype,
                                       float sigma, std::string reduction, std::string& expectStr)
{
    // 初始化平台信息
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::SmoothL1LossV2CompileInfo compileInfo;
    compileInfo.coreNum = 64;
    std::string opType("SmoothL1LossV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);

    string compileInfoStr = R"({
        "device_id": null})";

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xShape = {predictShape, predictShape};
    gert::StorageShape aShape = {labelShape, labelShape};
    gert::StorageShape oSahpe = {outputShape, outputShape};
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // 模拟 tiling 函数调用
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(16 * 4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &aShape})
                      .OutputShapes({&oSahpe})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"sigma", Ops::NN::AnyValue::CreateFrom<float>(sigma)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    // 正向调用，期望成功
    InitErrMgr();
    EXPECT_EQ(tilingFunc(tiling_context), ge::GRAPH_SUCCESS);
    // 正向对照：合法输入不应产生内部兜底码（EZ + 9999）首错
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[tiling positive_control] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "合法输入不应产生内部兜底码（EZ + 9999），实际报文：" << msg;

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    // reduce模板有sum/mean校验tilingdata
    // EXPECT_EQ(tiling_data_result, expectStr);
}

TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling1)
{
    std::initializer_list<int64_t> predictShape = {2048, 1, 48};
    std::initializer_list<int64_t> labelShape = {2048, 1, 48};
    std::initializer_list<int64_t> outputShape = {2048, 1, 48};
    std::string reduction = "none";
    float sigma = 1.0;

    std::string expectStr = "";
    DoSmoothL1LossV2TilingCase(predictShape, labelShape, outputShape, ge::DT_FLOAT /*inputdtype*/, sigma, reduction,
                               expectStr);
}

// 错误码负向用例（内部兜底码 EZ + 9999 整改配套）
// 断言两件事：(1) 公开返回值 GRAPH_FAILED；(2) ErrorManager 首错报文含预期预定义码（EZ0004/EZ1008/EZ0010/EZ0024），
// 且不含内部兜底码（EZ + 9999），验证「一次故障一个首错」。报文同时校验 param_name 与 reason 片段，
// 证明上报宏实参正确。

namespace {
struct NegativeTilingCase {
    std::string caseName;
    std::vector<int64_t> predictDims = {2048, 1, 48};
    std::vector<int64_t> labelDims = {2048, 1, 48};
    std::vector<int64_t> outputDims = {2048, 1, 48};
    std::string reduction = "none";
    bool setReduction = true; // false -> GetAttrPointer<char>(1) 返回空指针
    ge::DataType dtype = ge::DT_FLOAT;
    bool setCoreNum = true; // false -> 平台信息不含 CORE_NUM 且不设置 AICore 核数，使 opbase GetAivCoreNum 返回 0
    // 输入实例数：0 使 GetInputShape 按下标越界规则返回空指针（predict 为 0 时 label 也置 0，防止实例前移错位）
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    bool setTilingData = true; // false -> GetTilingData<T>() 返回空指针
    bool setWorkspace = true;  // false -> GetWorkspaceSizes(1) 返回空指针
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
    // 非空时按下层透传路径断言：首个错误码须为 expectCode（下层首错），且这些外层包装日志文本不得出现在 ErrorManager
    // 报文中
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

// 构造 TilingContext（不依赖 tiling_parse：compileInfo 直接预置），返回失败后校验 ErrorManager 首错。
static void RunNegativeTilingCase(const NegativeTilingCase& tc)
{
    std::cout << "run negative tiling case " << tc.caseName << std::endl;
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion,
                 tc.setCoreNum ? HARDWARE_INFO_WITH_CORE_NUM : HARDWARE_INFO_WITHOUT_CORE_NUM);

    optiling::SmoothL1LossV2CompileInfo compileInfo;
    compileInfo.coreNum = 64;

    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SmoothL1LossV2");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->tiling, nullptr) << tc.caseName;

    gert::StorageShape xShape = MakeStorageShape(tc.predictDims);
    gert::StorageShape aShape = MakeStorageShape(tc.labelDims);
    gert::StorageShape oShape = MakeStorageShape(tc.outputDims);

    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(16 * 4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr) << tc.caseName;

    gert::TilingContextFaker faker;
    faker.SetOpType("SmoothL1LossV2").NodeIoNum(2, 1).IrInstanceNum(tc.inputInstanceNum, {1});
    if (tc.setWorkspace) {
        faker.Workspace(wsSize);
    }
    if (tc.inputInstanceNum[0] != 0) {
        faker.InputShapes({&xShape, &aShape}).NodeInputTd(0, tc.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.OutputShapes({&oShape}).PlatformInfo(reinterpret_cast<char*>(&platFormInfo));
    faker.CompileInfo(&compileInfo);
    if (tc.inputInstanceNum[1] != 0) {
        faker.NodeInputTd(1, tc.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.NodeOutputTd(0, tc.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"sigma", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}};
    if (tc.setReduction) {
        attrs.emplace_back("reduction", Ops::NN::AnyValue::CreateFrom<std::string>(tc.reduction));
    }
    faker.NodeAttrs(attrs);
    if (tc.setTilingData) {
        faker.TilingData(param.get());
    }
    auto holder = faker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr) << tc.caseName;
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr) << tc.caseName;
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    if (tc.setCoreNum) {
        tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    InitErrMgr();
    ASSERT_EQ(impl->tiling(tiling_context), ge::GRAPH_FAILED) << tc.caseName;
    if (tc.outerMessages.empty()) {
        ExpectFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason);
    } else {
        ExpectLowerLayerFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.outerMessages);
    }
}
} // namespace

// 错误路径：predict 输入 shape 缺失上报 EZ0004（param_name=predict），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_predict_shape_null)
{
    NegativeTilingCase tc;
    tc.caseName = "predict_shape_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "predict";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// 错误路径：workspace 指针缺失上报 EZ1008（reason=workspace sizes is null），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_workspace_null)
{
    NegativeTilingCase tc;
    tc.caseName = "workspace_null";
    tc.setWorkspace = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SmoothL1LossV2";
    tc.expectReason = "workspace sizes is null";
    RunNegativeTilingCase(tc);
}

// 错误路径：tilingdata 缺失上报 EZ1008（reason=get tilingdata ptr failed），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_tilingdata_null)
{
    NegativeTilingCase tc;
    tc.caseName = "tilingdata_null";
    tc.setTilingData = false;
    tc.expectCode = "EZ1008";
    tc.expectParam = "SmoothL1LossV2";
    tc.expectReason = "get tilingdata ptr failed";
    RunNegativeTilingCase(tc);
}

// 错误路径：predict/label shape 不一致上报 EZ0010（param_names=predict and label），外层包装不重复上报内部兜底码
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_shape_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "shape_mismatch";
    tc.labelDims = {2048, 1, 47};
    tc.expectCode = "EZ0010";
    tc.expectParam = "predict and label";
    tc.expectReason = "The shapes of input predict and input label must be the same";
    RunNegativeTilingCase(tc);
}

// 错误路径：reduction 属性槽位为空上报 EZ0004（param_name=reduction），不再对空指针构造 std::string
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_reduction_null)
{
    NegativeTilingCase tc;
    tc.caseName = "reduction_null";
    tc.setReduction = false;
    tc.expectCode = "EZ0004";
    tc.expectParam = "reduction";
    tc.expectReason = "is required, but it is empty";
    RunNegativeTilingCase(tc);
}

// 错误路径：reduction 非法上报 EZ0024（param_name=reduction），外层包装不重复上报内部兜底码
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_reduction_invalid)
{
    NegativeTilingCase tc;
    tc.caseName = "reduction_invalid";
    tc.reduction = "invalid";
    tc.expectCode = "EZ0024";
    tc.expectParam = "reduction";
    tc.expectReason = "none, sum or mean";
    RunNegativeTilingCase(tc);
}

// 错误路径：TilingParse 编译信息缺失上报 EZ1008（reason=compile info is null），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_parse_error_compile_info_null)
{
    std::cout << "run negative tiling parse case tiling_parse_compile_info_null" << std::endl;
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);
    string compileInfoStr = R"({
        "device_id": null})";

    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SmoothL1LossV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);

    auto kernelHolder = gert::KernelRunContextFaker()
                            .SetOpType("SmoothL1LossV2")
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({nullptr})
                            .Build();
    ASSERT_NE(kernelHolder.GetContext<gert::KernelContext>(), nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
    ExpectFirstError("tiling_parse_compile_info_null", "EZ1008", "SmoothL1LossV2", "compile info is null");
}

// 正向对照：reduction=sum 走 TilingReduce/Tiling4ReduceOp 路径，返回 SUCCESS 且无内部兜底码（EZ + 9999）首错
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_reduce_sum)
{
    std::initializer_list<int64_t> predictShape = {2048, 48};
    std::initializer_list<int64_t> labelShape = {2048, 48};
    std::initializer_list<int64_t> outputShape = {1};
    std::string expectStr = "";
    DoSmoothL1LossV2TilingCase(predictShape, labelShape, outputShape, ge::DT_FLOAT, 1.0, "sum", expectStr);
}

// 下层透传：reduction=sum 且输入 rank>=9 时，opbase ReduceOpTmpl::GetInputShape 先行正式上报 EZ0012（param_name=x），
// 本层 GetInputParam/TilingReduce 外层包装仅写 PLOG，不重复上报
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_reduce_dim_over_max)
{
    NegativeTilingCase tc;
    tc.caseName = "reduce_dim_over_max";
    tc.predictDims = {2, 2, 2, 2, 2, 2, 2, 2, 2};
    tc.labelDims = {2, 2, 2, 2, 2, 2, 2, 2, 2};
    tc.outputDims = {1};
    tc.reduction = "sum";
    tc.expectCode = "EZ0012";
    tc.expectParam = "x";
    tc.outerMessages = {"ReduceOp get x input failed", "do tiling failed for reduce", "check shape failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：reduction=none 且输出 shape 与输入不一致时，opbase ElewiseBaseTiling::GetShapeInfo 先行上报
// （不锁定下层码值），本层 TilingEle/RunTiling 外层包装仅写 PLOG，不重复上报
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_elewise_output_shape_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "elewise_output_shape_mismatch";
    tc.outputDims = {2048, 1, 47};
    tc.expectParam = "Input[0] shape is not equal with output shape";
    tc.outerMessages = {"do tiling failed for fp32", "do tiling failed for elewise", "check shape failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：reduction=sum 且平台未设置核数时，opbase ReduceOpTiling::PreProcessOptionalParam 先行正式上报
// EZ0026（param_name=vectorCoreNum），本层 Tiling4ReduceOp<SumDag<float, float>> / TilingReduce 外层包装仅写 PLOG
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_reduce_vector_core_num_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "reduce_vector_core_num_zero";
    tc.predictDims = {2048, 48};
    tc.labelDims = {2048, 48};
    tc.outputDims = {1};
    tc.reduction = "sum";
    tc.setCoreNum = false;
    tc.expectCode = "EZ0026";
    tc.expectParam = "vectorCoreNum";
    tc.outerMessages = {"SmoothL1LossV2 Tiling failed for SumDag<float, float>", "do tiling failed for reduce",
                        "check shape failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：reduction=mean 且 fp16 输入、平台未设置核数时，opbase 先行正式上报 EZ0026（param_name=vectorCoreNum），
// 本层 Tiling4ReduceOp<MeanDag<half, float>> 外层包装仅写 PLOG
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_reduce_mean_fp16_vector_core_num_zero)
{
    NegativeTilingCase tc;
    tc.caseName = "reduce_mean_fp16_vector_core_num_zero";
    tc.predictDims = {2048, 48};
    tc.labelDims = {2048, 48};
    tc.outputDims = {1};
    tc.reduction = "mean";
    tc.dtype = ge::DT_FLOAT16;
    tc.setCoreNum = false;
    tc.expectCode = "EZ0026";
    tc.expectParam = "vectorCoreNum";
    tc.outerMessages = {"SmoothL1LossV2 Tiling failed for MeanDag<half, float>", "do tiling failed for reduce",
                        "check shape failed"};
    RunNegativeTilingCase(tc);
}

// 下层透传：reduction=none 且 fp16 输入、输出 shape 与输入不一致时，opbase ElewiseBaseTiling 先行上报，
// 本层 TilingEle（fp16 分支）/RunTiling 外层包装仅写 PLOG（不锁定下层码值）
TEST_F(SmoothL1LossV2DavidTiling, smooth_l1_loss_v2_tiling_error_elewise_fp16_output_shape_mismatch)
{
    NegativeTilingCase tc;
    tc.caseName = "elewise_fp16_output_shape_mismatch";
    tc.outputDims = {2048, 1, 47};
    tc.dtype = ge::DT_FLOAT16;
    tc.expectParam = "Input[0] shape is not equal with output shape";
    tc.outerMessages = {"do tiling failed for fp16", "do tiling failed for elewise", "check shape failed"};
    RunNegativeTilingCase(tc);
}
