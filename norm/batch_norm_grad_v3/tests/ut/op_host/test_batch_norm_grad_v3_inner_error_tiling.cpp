/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "base/err_mgr.h"

using namespace std;

namespace {
std::string ExpectInnerError(const char* expectedPrefix)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        const std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_FALSE(errors.empty());
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    if (expectedPrefix != nullptr && expectedPrefix[0] != '\0') {
        EXPECT_NE(text.find(expectedPrefix), std::string::npos) << text;
    }
    return text;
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

// faker 需要非空 compile info 才能构建 TilingContext；这里只借用指针，不解释其内容。
static int64_t compileInfoPlaceholder = 0;

template <class T>
class Exposed : public T {
public:
    using T::T;
    ge::graphStatus CallGetShapeAttrsInfo() { return this->GetShapeAttrsInfo(); }
    ge::graphStatus CallPostTiling() { return this->PostTiling(); }
    ge::graphStatus CallGetWorkspaceSize() { return this->GetWorkspaceSize(); }
};

// nullSlot：构建后置空的 TilingContext 输出槽（3 = tiling data，4 = workspace；SIZE_MAX 表示不置空）。
gert::KernelRunContextHolder MakeNoWorkspaceContextImpl(const char* opType, fe::PlatFormInfos& platform,
                                                        gert::TilingData* tilingData)
{
    // 上下文只保存指针、不接管所有权：workspace 缓冲区必须比上下文活得久，这里登记到静态表，进程结束才释放
    // 用 shared_ptr<void> 保管，不依赖 ContinuousVector::Create 的具体返回类型（不同 CANN 版本可能不同）
    static std::vector<std::shared_ptr<void>> g_workspaceKeepAlive;
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    // 输入/输出 shape 同样只以指针形式挂进上下文，必须是静态对象
    static gert::StorageShape shape = MakeShape({2, 3, 4});
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .CompileInfo(&compileInfoPlaceholder)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsHolder.get()))
                      .Build();
    g_workspaceKeepAlive.emplace_back(std::move(wsHolder));
    return holder;
}

void NullOutputSlot(gert::KernelContext* kernel, size_t index)
{
    ASSERT_NE(kernel, nullptr);
    auto* slot = kernel->GetOutput(index);
    ASSERT_NE(slot, nullptr);
    slot->Set(nullptr, nullptr);
}

gert::KernelRunContextHolder MakeNoWorkspaceContext(const char* opType, fe::PlatFormInfos& platform,
                                                    gert::TilingData* tilingData, size_t nullSlot = 4)
{
    auto holder = MakeNoWorkspaceContextImpl(opType, platform, tilingData);
    if (nullSlot != SIZE_MAX) {
        NullOutputSlot(holder.GetContext<gert::KernelContext>(), nullSlot);
    }
    return holder;
}

void ResetErrorManager()
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
}

// ErrorManager raw message helpers（与 test_ada_layer_norm_quant_tiling.cpp 同款）。
static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

} // namespace
#include "../../../op_host/batch_norm_grad_v3_tiling.h"
#include "../../../op_host/batch_norm_grad_v3_base_tiling.h"
#include "../../../op_host/batch_norm_grad_v3_tiling_ra_split_r.h"

TEST(BatchNormGradV3InnerError, baseNullContextReportsInnerError)
{
    optiling::BatchNormGradV3BaseTilingData data;
    Exposed<optiling::BatchNormGradV3Base> tiling(nullptr);
    ResetErrorManager();
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectInnerError("TilingContext is null");
    (void)data;
}

class ExposedV3TilingBase : public optiling::BatchNormGradV3TilingBase {
public:
    using optiling::BatchNormGradV3TilingBase::BatchNormGradV3TilingBase;
    bool IsCapable() override { return true; }
    uint64_t GetTilingKey() const override { return 0; }
    ge::graphStatus GetWorkspaceSize() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
    ge::graphStatus CallGetPlatformInfo() { return GetPlatformInfo(); }
};

TEST(BatchNormGradV3InnerError, raSplitRWithoutWorkspaceReportsInnerError)
{
    fe::PlatFormInfos platform;
    platform.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeNoWorkspaceContext("BatchNormGradV3", platform,
                                         reinterpret_cast<gert::TilingData*>(tilingData.get()));
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    NullOutputSlot(holder.GetContext<gert::KernelContext>(), 4);
    Exposed<optiling::BatchNormGradV3TilingRASplitR> tiling(context);
    ResetErrorManager();
    EXPECT_EQ(tiling.CallGetWorkspaceSize(), ge::GRAPH_FAILED);
    ExpectInnerError(nullptr);
}

// ===== 错误码整改补充负向用例（框架契约类失败逐文件覆盖）=====
// 内部码 EZ9999 负向用例套件（ada_layer_norm_quant 风格：SetUp 即 InitErrMgr）。
class BatchNormGradV3InnerErrorTiling : public testing::Test {
protected:
    void SetUp() override
    {
        InitErrMgr();
        // 被测代码经 metadef 的 ErrorManager 上报，读断言前先初始化并清空该实例。
        (void)ErrorManager::GetInstance().Init();
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }
};

namespace {
constexpr const char* kOpType = "BatchNormGradV3";
constexpr size_t kInputNum = 7U;
constexpr size_t kOutputNum = 3U;
// 输入链尾部槽位：[输入.., 输出.., compileInfo, platformInfo]
constexpr size_t kCompileInfoSlot = kInputNum + kOutputNum;
// KernelContext 输出槽：3=tiling data, 4=workspace（与上游 nullSlot 注释一致）
constexpr size_t kWorkspaceSlot = 4U;

// 打印 ErrorManager 捕获的原始错误记录（错误码、文案、参数），并返回拼接后的文本供断言。
template <class Errors>
std::string DumpErrors(const Errors& errors)
{
    std::string text;
    for (const auto& err : errors) {
        std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    return text;
}

// 初始化并清空被测代码所用的 ErrorManager（metadef 实例）。
void ResetErrMgr()
{
    (void)ErrorManager::GetInstance().Init();
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
}

// 断言内部码 EZ9999 已上报且文案包含 expected。
// 被测代码经 ErrorManager（metadef 实例）上报，断言必须读同一实例，
// 不能走 error_message 命名空间的另一套 ErrorManager。
void ExpectInnerErrorStrict(const char* expected)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    const auto text = DumpErrors(errors);
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, "EZ9999");
    EXPECT_NE(text.find(expected), std::string::npos) << text;
}

struct BngContextShapes {
    gert::StorageShape feature;   // dy/x/dx
    gert::StorageShape parameter; // weight/running_mean/running_var/save_mean/save_rstd/dweight/dbias
    ge::Format featureFormat = ge::FORMAT_NCHW;
    ge::DataType featureDtype = ge::DT_FLOAT;
    ge::DataType parameterDtype = ge::DT_FLOAT;
    bool training = true;
};

// 构造一个完整的 BatchNormGradV3 tiling 上下文（等价现有正例的 faker 流程）。
// socVersion "Ascend950"（NpuArch 3510，Regbase 路径）；"Ascend910B"（2201，legacy 路径）。
gert::TilingContext* MakeBngTilingContext(gert::KernelRunContextHolder& holder, BngContextShapes& shapes,
                                          const char* socVersion, uint32_t ubSize, uint32_t coreNum, bool nullWorkspace,
                                          bool nullCompileInfo)
{
    std::string compileInfoString =
        std::string(
            R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
                "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
                "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )") +
        std::to_string(ubSize) +
        R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                "CORE_NUM": )" +
        std::to_string(coreNum) + R"(, "socVersion": ")" + socVersion + R"("}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersionMap;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersionMap);

    static fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // 上下文只保存指针、不接管所有权：compileInfo 必须比上下文活得久，否则 tiling 读取时已是悬垂栈内存
    static optiling::BatchNormGradV3CompileInfo compileInfo;

    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (opImpl == nullptr || opImpl->tiling_parse == nullptr) {
        ADD_FAILURE() << "BatchNormGradV3 tiling_parse is not registered";
        return nullptr;
    }
    auto* tilingParseFunc = opImpl->tiling_parse;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
        !parseContext->GetPlatformInfo()->Init()) {
        ADD_FAILURE() << "TilingParseContext platform info init failed";
        return nullptr;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersionMap);
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        ADD_FAILURE() << "tiling_parse failed";
        return nullptr;
    }

    auto rawData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    // 上下文只保存指针、不接管所有权：tiling data 与 workspace 缓冲必须比上下文活得久，
    // 登记到静态保活表（与上游 inner_error UT 的 g_workspaceKeepAlive 同一做法）。
    static std::vector<std::shared_ptr<void>> g_keepAlive;
    auto* rawDataPtr = rawData.get();
    auto* workspacePtr = reinterpret_cast<gert::ContinuousVector*>(workspace.get());
    g_keepAlive.emplace_back(std::shared_ptr<void>(std::move(rawData)));
    g_keepAlive.emplace_back(std::shared_ptr<void>(std::move(workspace)));
    holder = gert::TilingContextFaker()
                 .SetOpType(kOpType)
                 .NodeIoNum(kInputNum, kOutputNum)
                 .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                 .InputShapes({&shapes.feature, &shapes.feature, &shapes.parameter, &shapes.parameter,
                               &shapes.parameter, &shapes.parameter, &shapes.parameter})
                 .OutputShapes({&shapes.feature, &shapes.parameter, &shapes.parameter})
                 .CompileInfo(&compileInfo)
                 .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                 .NodeInputTd(0, shapes.featureDtype, shapes.featureFormat, shapes.featureFormat)
                 .NodeInputTd(1, shapes.featureDtype, shapes.featureFormat, shapes.featureFormat)
                 .NodeInputTd(2, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(3, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(4, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(5, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(6, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, shapes.featureDtype, shapes.featureFormat, shapes.featureFormat)
                 .NodeOutputTd(1, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(2, shapes.parameterDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeAttrs({{"is_training", Ops::NN::AnyValue::CreateFrom<bool>(shapes.training)},
                             {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
                 .TilingData(rawDataPtr)
                 .Workspace(workspacePtr)
                 .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        ADD_FAILURE() << "TilingContext or platform info is null";
        return nullptr;
    }
    // 与既有正例一致：version 资源带 NpuArch，保证 GetCurNpuArch 分流在任意环境一致。
    std::map<std::string, std::string> npuArch = {
        {"NpuArch", std::string(socVersion) == "Ascend910B" ? "2201" : "3510"}};
    context->GetPlatformInfo()->SetPlatformRes("version", npuArch);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto* kernel = holder.GetContext<gert::KernelContext>();
    if (kernel == nullptr) {
        ADD_FAILURE() << "KernelContext is null";
        return nullptr;
    }
    if (nullCompileInfo) {
        if (kernel->MutableInput(kCompileInfoSlot) == nullptr) {
            ADD_FAILURE() << "compile info slot is null";
            return nullptr;
        }
        kernel->MutableInput(kCompileInfoSlot)->Set(nullptr, nullptr);
        EXPECT_EQ(context->GetCompileInfo(), nullptr);
    }
    if (nullWorkspace) {
        // workspace 是 TilingContext 的输出槽（kOutputWorkspace），置空后 GetWorkspaceSizes 返回 null。
        if (kernel->GetOutput(kWorkspaceSlot) == nullptr) {
            ADD_FAILURE() << "workspace output slot is null";
            return nullptr;
        }
        kernel->GetOutput(kWorkspaceSlot)->Set(nullptr, nullptr);
        EXPECT_EQ(context->GetWorkspaceSizes(1), nullptr);
    }
    return context;
}

void RunTilingExpectInnerError(gert::KernelRunContextHolder& holder, BngContextShapes& shapes, const char* socVersion,
                               uint32_t ubSize, uint32_t coreNum, bool nullWorkspace, bool nullCompileInfo,
                               const char* expectedReason)
{
    auto* context = MakeBngTilingContext(holder, shapes, socVersion, ubSize, coreNum, nullWorkspace, nullCompileInfo);
    ASSERT_NE(context, nullptr);
    ResetErrMgr();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    ExpectInnerErrorStrict(expectedReason);
}
} // namespace

// covers batch_norm_grad_v3_tiling.cpp:1440（tiling parse 入口：TilingParseContext 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_tiling_parse_null_context_ez9999)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    ResetErrMgr();
    EXPECT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_FAILED);
    ExpectInnerErrorStrict("TilingParseContext is null");
}

// covers batch_norm_grad_v3_base_tiling.cpp:85（GetPlatformInfo：compile info 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_base_tiling_compile_info_null_ez9999)
{
    // legacy 2201 平台 + 训练 shape：fullload 模板（priority 1000）的 GetPlatformInfo 读 compile info。
    BngContextShapes shapes;
    shapes.feature = {{5, 2, 3, 4}, {5, 2, 3, 4}};
    shapes.parameter = {{2}, {2}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend910B", 196608, 40, false, true, "compile info is null");
}

// covers batch_norm_grad_v3_fullload_tiling.cpp:122（PostTiling：workspace 槽位为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_fullload_posttiling_workspace_null_ez9999)
{
    // legacy 2201 平台推理（is_training=false）+ 小 shape：fullload（priority 1000）被选中。
    BngContextShapes shapes;
    shapes.feature = {{5, 2, 3, 4}, {5, 2, 3, 4}};
    shapes.parameter = {{2}, {2}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend910B", 196608, 40, true, false,
                              "GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_splitload_crosscore_tiling.cpp:295（PostTiling：workspace 槽位为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_crosscore_posttiling_workspace_null_ez9999)
{
    // legacy 2201 推理 + 小 A 维 shape：crosscore（priority 1050）被选中（正例 key 20012 同款 shape）。
    BngContextShapes shapes;
    shapes.feature = {{50, 2, 30, 40}, {50, 2, 30, 40}};
    shapes.parameter = {{2}, {2}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend910B", 196608, 40, true, false,
                              "GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_splitload_tiling.cpp:153（PostTiling：workspace 槽位为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_splitload_posttiling_workspace_null_ez9999)
{
    // legacy 2201 推理 + 较大 A 维 shape：splitload（priority 1100）被选中（正例 key 20002 同款 shape）。
    BngContextShapes shapes;
    shapes.feature = {{50, 40, 30, 40}, {50, 40, 30, 40}};
    shapes.parameter = {{40}, {40}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend910B", 196608, 40, true, false,
                              "GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_tiling_reduce_empty.cpp:57（空归约模板：AIV 核数/UB 配置非法）
TEST_F(BatchNormGradV3InnerErrorTiling, err_reduce_empty_invalid_core_ez9999)
{
    // 3510 训练 + 空归约 shape：reduce_empty（priority 1500）被选中。
    // 极小 UB（32 字节，减半后不足一个 block）触发 DoOpTiling 的 AIV 核数/UB 配置校验。
    BngContextShapes shapes;
    shapes.feature = {{2, 65537, 0, 4}, {2, 65537, 0, 4}};
    shapes.parameter = {{65537}, {65537}};
    shapes.training = true;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend950", 32, 64, false, false,
                              "Invalid AIV core count or UB configuration");
}

// covers batch_norm_grad_v3_tiling_infer_grad.cpp:320（推理参数梯度模板：weight/running_var shape 缺失）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_grad_weight_shape_missing_ez0037)
{
    // 3510 推理（默认 output_mask 请求全部参数梯度）→ InferGrad 系列模板，
    // 置空 weight 的 shape 槽（输入 2）触发 GetShapeAttrsInfo 的 shape 缺失分支。
    BngContextShapes shapes;
    shapes.feature = {{4, 64, 1, 64}, {4, 64, 1, 64}};
    shapes.parameter = {{64}, {64}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    auto* context = MakeBngTilingContext(holder, shapes, "Ascend950", 245760, 64, false, false);
    ASSERT_NE(context, nullptr);
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->MutableInput(2U), nullptr);
    kernel->MutableInput(2U)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(2), nullptr);
    ResetErrMgr();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    // 必选输入 shape 缺失属用户可修复错误：基类参数校验先按正式码 EZ0037 上报，
    // 不占用内部码（也不应走到 InferGrad 模板的内部上报分支）。
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, "EZ0037");
}

// covers batch_norm_grad_v3_tiling_infer_grad_rar_split_core_r1.cpp:389（推理 RAR split-core R1：workspace 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_grad_rar_split_core_r1_ws_null_ez9999)
{
    // 3510 推理 NCHW {64,3,4096} + 参数梯度 mask：InferGrad RAR split-core R1（priority 80020）被选中。
    BngContextShapes shapes;
    shapes.feature = {{64, 3, 1, 4096}, {64, 3, 1, 4096}};
    shapes.parameter = {{3}, {3}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend950", 245760, 64, true, false,
                              "GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_tiling_infer_grad_rar_split_core_r0.cpp:428（推理 RAR split-core R0：workspace 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_grad_rar_split_core_r0_ws_null_ez9999)
{
    // 3510 推理 NCHW {40,3,4096} + 参数梯度 mask：InferGrad RAR split-core R0（priority 80025）被选中。
    BngContextShapes shapes;
    shapes.feature = {{40, 3, 1, 4096}, {40, 3, 1, 4096}};
    shapes.parameter = {{3}, {3}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend950", 245760, 64, true, false,
                              "GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_tiling_infer.cpp:133（推理 dx-only：PostTiling workspace 为空，mask 只请求 dx）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_dx_only_workspace_null_ez9999)
{
    // 3510 推理 NCHW {2,3,4,5}：B1=20 != 1，dx-only BAB 模板（priority 91000）被选中。
    // 注意 IsCapable 无 training 判断，但 InferGrad 系列要求参数梯度 mask；dx-only mask 使其全部跳过。
    BngContextShapes shapes;
    shapes.feature = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    shapes.parameter = {{3}, {3}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    auto* context = MakeBngTilingContext(holder, shapes, "Ascend950", 245760, 64, true, false);
    ASSERT_NE(context, nullptr);
    ResetErrMgr();
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    ExpectInnerErrorStrict("GetWorkspaceSizes(1) returned null");
}

// covers batch_norm_grad_v3_tiling_infer_base.cpp:89（InferBase::GetPlatformInfo：compile info 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_base_compile_info_null_ez9999)
{
    // 3510 推理 NCHW：任一推理模板都会经过 InferBase::GetPlatformInfo（tiling_infer_base.cpp:89）。
    BngContextShapes shapes;
    shapes.feature = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    shapes.parameter = {{3}, {3}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend950", 245760, 64, false, true, "compile info is null");
}

// covers batch_norm_grad_v3_tiling_infer_channel_last.cpp:114（推理 channel-last：PostTiling workspace 为空）
TEST_F(BatchNormGradV3InnerErrorTiling, err_infer_channel_last_workspace_null_ez9999)
{
    // 3510 推理 NCHW {2,3,4,1}：B1==1，channel-last BA 模板（priority 90000）被选中。
    BngContextShapes shapes;
    shapes.feature = {{2, 3, 4, 1}, {2, 3, 4, 1}};
    shapes.parameter = {{3}, {3}};
    shapes.training = false;
    gert::KernelRunContextHolder holder;
    RunTilingExpectInnerError(holder, shapes, "Ascend950", 245760, 64, true, false,
                              "GetWorkspaceSizes(1) returned null");
}
