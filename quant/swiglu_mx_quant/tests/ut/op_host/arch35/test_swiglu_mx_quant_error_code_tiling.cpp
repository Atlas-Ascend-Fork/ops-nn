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
 * \file test_swiglu_mx_quant_error_code_tiling.cpp
 * \brief SwigluMxQuant host 侧 tiling 错误码逐点单元测试（arch35 / Ascend950）
 *
 * 被测：op_host/arch35/swiglu_mx_quant_tiling_arch35.cpp 每个整改上报点。
 * 合法基线取自 docs/aclnnSwigluMxQuant.md 调用示例：
 *   x{2,64} BF16 → y{2,32} FLOAT8_E4M3FN, mxscale{2,1,2} FLOAT8_E8M0,
 *   activateLeft=true, dstType=36, activateDim=-1, swigluMode=1, clampLimit=7.0, gluAlpha=1.0, gluBias=1.702,
 *   groupMode=0, axis=-1, scaleAlg=0, roundMode="rint"
 *
 * 断言口径：返回 GRAPH_FAILED；错误码精确等于目标码（精确相等本身即排除内部码）；
 * 关键 Arglist 字段按实现断言；单故障 error.count==1（首错唯一，验证外层 OP_LOGE_WITHOUT_REPORT 不重复上报）。
 * 框架契约路径（platformInfo/attrs/tilingData/workspace 为空）用 raw TilingContextFaker 构造。
 */

#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <securec.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/err_mgr.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/swiglu_mx_quant_tiling_arch35.h"

// 故障注入：可执行文件内的强定义在运行时抢占 libc_sec.so 的 memset_s（可执行文件符号优先）。
// 仅在 g_failMemsetS 置位期间返回非 EOK，其余情况转发到真实实现。
bool g_failMemsetS = false;
errno_t memset_s(void* dest, size_t destMax, int c, size_t count)
{
    if (g_failMemsetS) {
        return 1;
    }
    using RealMemsetS = errno_t (*)(void*, size_t, int, size_t);
    static RealMemsetS real = reinterpret_cast<RealMemsetS>(dlsym(RTLD_NEXT, "memset_s"));
    return real != nullptr ? real(dest, destMax, c, count) : EOK;
}

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

constexpr const char* kOpName = "SwigluMxQuant";
constexpr uint64_t kCoreNum = 64U;
constexpr uint64_t kUbSize = 262144U;

static optiling::SwigluMxQuantCompileInfo g_compileInfo{};

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct SwigluMxQuantParams {
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType mxscaleDtype = ge::DT_FLOAT8_E8M0;
    std::vector<int64_t> xDims = {4, 256, 4096};
    std::vector<int64_t> yDims = {4, 256, 2048};
    std::vector<int64_t> mxscaleDims = {4, 256, 32, 2};
    bool hasGroup = false;
    std::vector<int64_t> groupDims = {1};
    ge::DataType groupDtype = ge::DT_INT32;
    int64_t activateDim = -1;
    bool activateLeft = false;
    int64_t swigluMode = 0;
    float clampLimit = 7.0f;
    float gluAlpha = 1.702f;
    float gluBias = 1.0f;
    int64_t axis = -1;
    int64_t dstType = 36;
    std::string roundMode = "rint";
    int64_t scaleAlg = 0;
    uint64_t coreNum = kCoreNum;
    uint64_t ubSize = kUbSize;
};

// docs/aclnnSwigluMxQuant.md 调用示例的合法参数组合
SwigluMxQuantParams DocBaseline()
{
    SwigluMxQuantParams p;
    p.xDtype = ge::DT_BF16;
    p.xDims = {2, 64};
    p.yDims = {2, 32};
    p.mxscaleDims = {2, 1, 2};
    p.activateLeft = true;
    p.swigluMode = 1;
    p.clampLimit = 7.0f;
    p.gluAlpha = 1.0f;
    p.gluBias = 1.702f;
    return p;
}

std::vector<OpAttr> MakeAttrs(const SwigluMxQuantParams& p)
{
    return {
        {"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(p.activateDim)},
        {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(p.activateLeft)},
        {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(p.swigluMode)},
        {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(p.clampLimit)},
        {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(p.gluAlpha)},
        {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(p.gluBias)},
        {"group_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
        {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(p.axis)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(p.dstType)},
        {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(p.roundMode)},
        {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(p.scaleAlg)},
        {"max_dtype_value", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
    };
}

gert::TilingContextPara MakePara(const SwigluMxQuantParams& p)
{
    const auto xShape = MakeShape(p.xDims);
    const auto yShape = MakeShape(p.yDims);
    const auto mxscaleShape = MakeShape(p.mxscaleDims);
    std::vector<TensorDesc> inputs = {
        {xShape, p.xDtype, ge::FORMAT_ND},
    };
    if (p.hasGroup) {
        inputs.push_back({MakeShape(p.groupDims), p.groupDtype, ge::FORMAT_ND});
    }
    std::vector<TensorDesc> outputs = {
        {yShape, p.yDtype, ge::FORMAT_ND},
        {mxscaleShape, p.mxscaleDtype, ge::FORMAT_ND},
    };
    const std::vector<OpAttr> attrs = MakeAttrs(p);
    if (p.hasGroup) {
        return gert::TilingContextPara(kOpName, inputs, outputs, attrs, {1U, 1U}, {1U, 1U}, &g_compileInfo, p.coreNum,
                                       p.ubSize);
    }
    return gert::TilingContextPara(kOpName, inputs, outputs, attrs, &g_compileInfo, p.coreNum, p.ubSize);
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode, size_t expectedArgCount)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    if (error.code != expectedCode) {
        for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
            std::cout << "[actual error] " << error.keys[i] << "=" << error.values[i] << std::endl;
        }
    }
    EXPECT_EQ(error.code, expectedCode);
    EXPECT_EQ(error.keys.size(), expectedArgCount);
    EXPECT_EQ(error.values.size(), expectedArgCount);
}

// ---------------------------------------------------------------------------
// raw TilingContextFaker：用于构造框架契约空指针路径（platformInfo/attrs/input/output/tilingData/workspace）
// ---------------------------------------------------------------------------
struct RawOptions {
    size_t outputIrNum = 2; // 0：声明无输出（GetOutputShape(0/1) 为 nullptr，platform slot 不受影响）
    bool withPlatform = true;
    bool withAttrs = true;
    bool withInputShape = true;
    bool withOutputY = true;
    bool withOutputScale = true;
    bool withTilingData = true;
    bool withWorkspace = true;
};

const char* kRawCompileInfo = R"({
     "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                       "Intrinsic_fix_pipe_l0c2out": false,
                       "Intrinsic_data_move_l12ub": true,
                       "Intrinsic_data_move_l0c2ub": true,
                       "Intrinsic_data_move_out2l1_nd2nz": false,
                       "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                       "CORE_NUM": 64}
                       })";

struct RawContext {
    gert::KernelRunContextHolder holder;
    gert::StorageShape xShape;
    gert::StorageShape yShape;
    gert::StorageShape mxscaleShape;
    fe::PlatFormInfos platformInfo;
    std::unique_ptr<uint8_t[]> tilingData;
    std::unique_ptr<uint8_t[]> workspace;
};

std::unique_ptr<RawContext> BuildRawContext(const SwigluMxQuantParams& p, const RawOptions& o)
{
    auto raw = std::make_unique<RawContext>();
    raw->xShape = MakeShape(p.xDims);
    raw->yShape = MakeShape(p.yDims);
    raw->mxscaleShape = MakeShape(p.mxscaleDims);
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    if (o.withPlatform) {
        GetPlatFormInfos(kRawCompileInfo, socInfos, aicoreSpec, intrinsics);
        raw->platformInfo.Init();
    }
    if (o.withTilingData) {
        raw->tilingData = gert::TilingData::CreateCap(4096);
    }
    if (o.withWorkspace) {
        raw->workspace = gert::ContinuousVector::Create<size_t>(4096);
    }
    auto faker = gert::TilingContextFaker();
    faker.SetOpType(kOpName).NodeIoNum(2, o.outputIrNum);
    faker.IrInstanceNum(
        {o.withInputShape ? 1U : 0U, 0U},
        o.outputIrNum == 0 ? std::vector<uint32_t>{} :
        o.outputIrNum == 1 ? std::vector<uint32_t>{o.withOutputY ? 1U : 0U} :
                             std::vector<uint32_t>{o.withOutputY ? 1U : 0U, o.withOutputScale ? 1U : 0U});
    faker.NodeInputTd(0, p.xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (o.outputIrNum > 0) {
        faker.NodeOutputTd(0, p.yDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (o.outputIrNum > 1) {
        faker.NodeOutputTd(1, p.mxscaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (o.withInputShape) {
        faker.InputShapes({&raw->xShape});
    }
    // 始终提供两个输出 tensor 以保持 GE 的 io slot 对齐（PlatformInfo 按 inputs_num_+outputs_num_ 定位 slot），
    // 实例数为 0 的输出由 GE 侧返回 nullptr。
    if (o.outputIrNum == 1) {
        std::vector<void*> outputShapes = {static_cast<void*>(&raw->yShape)};
        faker.OutputShapes(outputShapes);
    } else if (o.outputIrNum > 1) {
        std::vector<void*> outputShapes = {static_cast<void*>(&raw->yShape), static_cast<void*>(&raw->mxscaleShape)};
        faker.OutputShapes(outputShapes);
    }
    if (o.withAttrs) {
        std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrPairs;
        for (const auto& attr : MakeAttrs(p)) {
            attrPairs.emplace_back(attr.attrName_, attr.attr_);
        }
        faker.NodeAttrs(attrPairs);
    }
    if (o.withTilingData) {
        faker.TilingData(raw->tilingData.get());
    }
    if (o.withWorkspace) {
        faker.Workspace(reinterpret_cast<gert::ContinuousVector*>(raw->workspace.get()));
    }
    if (o.withPlatform) {
        faker.PlatformInfo(reinterpret_cast<char*>(&raw->platformInfo));
    }
    faker.CompileInfo(&g_compileInfo);
    raw->holder = faker.Build();
    if (raw->holder.GetContext<gert::TilingContext>() == nullptr) {
        // GE builder 拒绝构建（如无 PlatformInfo / 无输出）；由调用方断言处理
        return raw;
    }
    if (o.withPlatform) {
        auto* ctx = raw->holder.GetContext<gert::TilingContext>();
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        ctx->GetPlatformInfo()->SetPlatformRes("version", socVersions);
    }
    return raw;
}

ge::graphStatus RunRawTiling(const std::unique_ptr<RawContext>& raw)
{
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling;
    return tilingFunc(raw->holder.GetContext<gert::TilingContext>());
}

class SwigluMxQuantTilingErrorCodeTest : public testing::Test {
protected:
    // 单算子 UT 构建不链接 libops_base.so，且静态库成员 log.cpp.o 仅在被引用时才链入；
    // 这里引用 Ops::Base::ToString 强制链入 log.cpp.o，使其 REG_FORMAT_ERROR_MSG 在
    // static-init 阶段注册 EZ0001~EZ0038 模板（等价于生产环境加载 libops_base.so）。
    static void SetUpTestCase() { (void)Ops::Base::ToString(ge::DT_FLOAT16); }
};

// ======== 第一批：代表用例（保留） ========

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_invalid_x_dtype_reports_ez0020_once)
{
    SwigluMxQuantParams p;
    p.xDtype = ge::DT_INT32;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(ErrorValue(error, "reason"), "dtype of x must be FLOAT16 or BF16");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_x_rank_lt2_reports_ez0012_once)
{
    SwigluMxQuantParams p;
    p.xDims = {128};
    p.yDims = {64};
    p.mxscaleDims = {1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "1D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of x must be >= 2");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_empty_x_reports_ez0009_once)
{
    SwigluMxQuantParams p;
    p.xDims = {0, 128};
    p.yDims = {0, 64};
    p.mxscaleDims = {0, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[0, 128]");
    EXPECT_EQ(ErrorValue(error, "reason"), "x must not be an empty tensor");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_invalid_dst_type_reports_ez0026_once)
{
    SwigluMxQuantParams p;
    p.dstType = 99;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "dst_type");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "99");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "dst_type must be one of 35(FLOAT8_E5M2), 36(FLOAT8_E4M3FN), 40(FLOAT4_E2M1), 41(FLOAT4_E1M2)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_fp8_non_rint_round_mode_reports_ez0026_once)
{
    SwigluMxQuantParams p;
    p.roundMode = "floor";
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "round_mode");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "floor");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "round_mode must be rint when dst_type is 35(FLOAT8_E5M2) or 36(FLOAT8_E4M3FN)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_dst_type_y_dtype_mismatch_reports_ez0027_once)
{
    SwigluMxQuantParams p;
    p.dstType = 40;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0027", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "dst_type, y");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_values"), "dst_type 40, y dtype DT_FLOAT8_E4M3FN");
    EXPECT_EQ(ErrorValue(error, "reason"), "dst_type must equal the dtype of y");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_mxscale_rank_lt3_reports_ez0012_once)
{
    SwigluMxQuantParams p;
    p.mxscaleDims = {4, 256};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "2D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of mxscale must be >= 3");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_mxscale_last_dim_not2_reports_ez0009_once)
{
    SwigluMxQuantParams p;
    p.mxscaleDims = {4, 256, 32, 3};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[4, 256, 32, 3]");
    EXPECT_EQ(ErrorValue(error, "reason"), "last dim of mxscale must be 2");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_y_x_shape_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p;
    p.yDims = {4, 256, 2047};
    p.mxscaleDims = {4, 256, 32, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [4, 256, 4096], y [4, 256, 2047]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[-1] of y must equal dim[-1] of x / 2, expected 2048");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_axis_not_last_ub_insufficient_reports_ez1008_once)
{
    SwigluMxQuantParams p;
    p.axis = -2;
    p.mxscaleDims = {4, 4, 2048, 2};
    p.ubSize = 1024U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"),
              "Required UB size 199168 bytes exceeds available UB size 1024 bytes for the fixed 64x256 basic block");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_valid_fp16_to_fp8_reports_no_error)
{
    SwigluMxQuantParams p;
    ScopedErrorContext errorContext;
    TilingInfo tilingInfo;
    const bool tilingOk = ExecuteTiling(MakePara(p), tilingInfo);

    ASSERT_TRUE(tilingOk) << "valid case must succeed, otherwise tilingInfo is unusable";
    EXPECT_GT(tilingInfo.tilingKey, 0U);

    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
    EXPECT_TRUE(error.code.empty());
}

// ======== 第二批：以文档调用示例为基线的逐点用例 ========
// 用例命名：tiling_<line>_<scenario>；行号为整改后 swiglu_mx_quant_tiling_arch35.cpp 的上报点行号。

// 正例控制：文档示例参数组合必须通过 tiling 且不产生任何 ErrorManager 记录
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_doc_baseline_reports_no_error)
{
    ScopedErrorContext errorContext;
    TilingInfo tilingInfo;
    const bool tilingOk = ExecuteTiling(MakePara(DocBaseline()), tilingInfo);

    ASSERT_TRUE(tilingOk) << "doc example must succeed";
    EXPECT_GT(tilingInfo.tilingKey, 0U);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "doc example must not report any error, actual code=" << error.code;
}

// ---- GetNpuInfo（L137 platformInfo 为空：GE builder 要求 PlatformInfo，无法经公开 builder 构造，见报告）----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l144_core_num_zero_reports_ez1008_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.coreNum = 0U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "Failed to get core num, totalCoreNum is 0.");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l154_ub_size_zero_reports_ez1008_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.ubSize = 0U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "Failed to get UB size, ubSize is 0.");
}

// ---- ParseAttrs ----

// 框架实测：TilingContext 的 attrs 容器始终存在（经 faker 无法构造 GetAttrs()==nullptr，L168 为防御性检查）；
// 缺省属性按 ParseAttrs 的默认值回退（dst_type 默认 40），随后在 ValidateScaleOutput 以正式码 EZ0027 拒绝。
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_missing_attrs_fall_back_to_defaults_reports_ez0027_once)
{
    RawOptions o;
    o.withAttrs = false;
    auto raw = BuildRawContext(DocBaseline(), o);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0027", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "dst_type, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_values"), "dst_type 40, y dtype DT_FLOAT8_E4M3FN");
    EXPECT_EQ(ErrorValue(error, "reason"), "dst_type must equal the dtype of y");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l216_dst_type_out_of_range_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.dstType = 34;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "dst_type");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "34");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "dst_type must be one of 35(FLOAT8_E5M2), 36(FLOAT8_E4M3FN), 40(FLOAT4_E2M1), 41(FLOAT4_E1M2)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l227_invalid_round_mode_string_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.roundMode = "ceil";
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "round_mode");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "ceil");
    EXPECT_EQ(ErrorValue(error, "reason"), "round_mode must be one of rint, floor, round");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l245_scale_alg_out_of_range_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.scaleAlg = 3;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "scale_alg");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "3");
    EXPECT_EQ(ErrorValue(error, "reason"), "scale_alg must be one of 0(OCP), 1(cuBLAS), 2(RNE)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l259_activate_dim_out_of_range_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.activateDim = 2;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "activate_dim");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "2");
    EXPECT_EQ(ErrorValue(error, "reason"), "activate_dim must be in [-rank(x), rank(x) - 1], rank(x) is 2");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l267_axis_out_of_range_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.axis = -3;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "axis");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "-3");
    EXPECT_EQ(ErrorValue(error, "reason"), "axis must be in [-rank(x), rank(x) - 1], rank(x) is 2");
}

// activate_dim 在范围内但归一化后不是 -1/-2：需要 rank>=3 且 activate_dim=0（→ -3）
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l287_activate_dim_not_tail_reports_ez0026_once)
{
    SwigluMxQuantParams p;
    p.xDims = {2, 4, 64};
    p.yDims = {2, 2, 64};
    p.mxscaleDims = {2, 2, 1, 2};
    p.activateDim = 0;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "activate_dim");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "0");
    EXPECT_EQ(ErrorValue(error, "reason"), "activate_dim must be -1 or -2 (the last or second-to-last dimension of x)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l299_axis_not_tail_reports_ez0026_once)
{
    SwigluMxQuantParams p;
    p.xDims = {2, 4, 64};
    p.yDims = {2, 4, 32};
    p.mxscaleDims = {2, 4, 1, 2};
    p.axis = 0;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "axis");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "0");
    EXPECT_EQ(ErrorValue(error, "reason"), "axis must be -1 or -2 (the last or second-to-last dimension of x)");
}

// ---- ValidateInput（L320 x / L360 group_index shape 为空：faker 构造输入实例 0 会先触发 L311
// 既有未判空解引用，见报告）----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l356_group_index_dtype_reports_ez0020_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.hasGroup = true;
    p.groupDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_FLOAT16");
    EXPECT_EQ(ErrorValue(error, "reason"), "dtype of group_index must be INT32 or INT64");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l367_group_index_rank_not1_reports_ez0012_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.hasGroup = true;
    p.groupDims = {1, 1};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "2D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of group_index must be 1");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l376_group_index_empty_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.hasGroup = true;
    p.groupDims = {0};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[0]");
    EXPECT_EQ(ErrorValue(error, "reason"), "shape[0] of group_index must be in (0, 256]");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l376_group_index_num_gt256_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.hasGroup = true;
    p.groupDims = {257};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[257]");
    EXPECT_EQ(ErrorValue(error, "reason"), "shape[0] of group_index must be in (0, 256]");
}

// ---- CheckScaleShape（axis=-1）----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l395_mxscale_axis_dim_mismatch_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.mxscaleDims = {2, 2, 2}; // 期望 CeilDiv(32, 64) = 1
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 2, 2]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[-2] of mxscale must be CeilDiv(y.shape[-1], 64), expected 1");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l402_mxscale_y_batch_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.mxscaleDims = {4, 1, 2}; // y 为 [2, 32]
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "mxscale, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "mxscale [4, 1, 2], y [2, 32]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dims [0, rank-2) of mxscale must equal those of y, dim 0 differs");
}

// axis=-2 的合法基线：x{2,64} → y{2,32}，mxscale = yShape 替换 axis 维后追加 [2] → {1,32,2}
SwigluMxQuantParams DocBaselineAxisNotLast()
{
    SwigluMxQuantParams p = DocBaseline();
    p.axis = -2;
    p.swigluMode = 0; // swigluMode=1 要求 activate_dim 为尾轴，这里 activate_dim 仍为 -1，可保留 1；为贴近 axis=-2
                      // 常规用法取 0
    p.mxscaleDims = {1, 32, 2};
    return p;
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l415_axis2_mxscale_m_dim_mismatch_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaselineAxisNotLast();
    p.mxscaleDims = {2, 32, 2}; // 期望 CeilDiv(y[-2]=2, 64) = 1
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 32, 2]");
    EXPECT_EQ(
        ErrorValue(error, "reason"),
        "dim[-3] of mxscale must be CeilDiv(y.shape[-2], 64) (or FloorDiv(y.shape[-2], 64) + group_index.shape[0] "
        "when group_index is provided), expected 1");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l423_axis2_mxscale_n_mismatch_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaselineAxisNotLast();
    p.mxscaleDims = {1, 31, 2}; // 期望等于 y[-1]=32
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[1, 31, 2]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[-2] of mxscale must equal y.shape[-1], expected 32");
}

// axis=-2 且 rank=3 时才会进入 dims[0, rank-3) 的逐维比较
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l430_axis2_mxscale_y_batch_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p;
    p.xDims = {2, 4, 64};
    p.yDims = {2, 4, 32};
    p.mxscaleDims = {3, 1, 32, 2}; // 期望 [2,1,32,2]
    p.axis = -2;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "mxscale, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "mxscale [3, 1, 32, 2], y [2, 4, 32]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dims [0, rank-3) of mxscale must equal those of y, dim 0 differs");
}

// ---- ValidateScaleOutput ----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l446_group_non_tail_rank_not2_reports_ez0012_once)
{
    SwigluMxQuantParams p;
    p.xDims = {2, 4, 64};
    p.yDims = {2, 4, 32};
    p.mxscaleDims = {2, 1, 32, 2};
    p.hasGroup = true;
    p.groupDims = {1};
    p.axis = -2;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "3D");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "rank of x must be 2 when group_index is provided and activate_dim or axis is not the last axis");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l454_y_dtype_unsupported_reports_ez0020_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.yDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "y");
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_FLOAT16");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "dtype of y must be one of FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l467_fp4_scale_alg_nonzero_reports_ez0026_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.dstType = 40;
    p.yDtype = ge::DT_FLOAT4_E2M1;
    p.scaleAlg = 1;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "scale_alg");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "1");
    EXPECT_EQ(ErrorValue(error, "reason"), "scale_alg must be 0 when dst_type is 40(FLOAT4_E2M1) or 41(FLOAT4_E1M2)");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l475_mxscale_dtype_unsupported_reports_ez0020_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.mxscaleDtype = ge::DT_FLOAT16;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_FLOAT16");
    EXPECT_EQ(ErrorValue(error, "reason"), "dtype of mxscale must be FLOAT8_E8M0");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l492_mxscale_empty_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.mxscaleDims = {2, 0, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 0, 2]");
    EXPECT_EQ(ErrorValue(error, "reason"), "mxscale must not be an empty tensor");
}

// ---- ValidateYOutput ----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l530_y_inner_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p;
    p.xDims = {2, 4, 64};
    p.yDims = {2, 5, 32}; // 期望 [2,4,32]
    p.mxscaleDims = {2, 5, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [2, 4, 64], y [2, 5, 32]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dims [0, rank-1) of y must equal those of x, dim 1 differs");
}

// activate_dim=-2：y 的倒数第二维 = x 倒数第二维 / 2，其余维（除尾轴外）与 x 相同
SwigluMxQuantParams ActDimNotLastBaseline()
{
    SwigluMxQuantParams p;
    p.xDims = {4, 64, 64};
    p.yDims = {4, 32, 64};
    p.mxscaleDims = {4, 32, 1, 2};
    p.activateDim = -2;
    return p;
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l540_actdim2_y_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p = ActDimNotLastBaseline();
    p.yDims = {4, 33, 64};
    p.mxscaleDims = {4, 33, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [4, 64, 64], y [4, 33, 64]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[-2] of y must equal dim[-2] of x / 2, expected 32");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l547_actdim2_y_last_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p = ActDimNotLastBaseline();
    p.yDims = {4, 32, 63};
    p.mxscaleDims = {4, 32, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [4, 64, 64], y [4, 32, 63]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[-1] of y must equal dim[-1] of x, expected 64");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l553_actdim2_y_batch_dim_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p = ActDimNotLastBaseline();
    p.yDims = {3, 32, 64};
    p.mxscaleDims = {3, 32, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [4, 64, 64], y [3, 32, 64]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dims [0, rank-2) of y must equal those of x, dim 0 differs");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l564_fp4_y_last_dim_odd_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.xDims = {2, 66};
    p.yDims = {2, 33};
    p.mxscaleDims = {2, 1, 2};
    p.dstType = 40;
    p.yDtype = ge::DT_FLOAT4_E2M1;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 33]");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "last dim of y must be even when dst_type is 40(FLOAT4_E2M1) or 41(FLOAT4_E1M2)");
}

// ---- PreProcess ----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l582_y_empty_reports_ez0009_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.yDims = {2, 0};
    p.mxscaleDims = {2, 0, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[2, 0]");
    EXPECT_EQ(ErrorValue(error, "reason"), "y must not be an empty tensor");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l587_y_rank_mismatch_reports_ez0010_once)
{
    SwigluMxQuantParams p = DocBaseline();
    p.yDims = {2, 2, 32};
    p.mxscaleDims = {2, 2, 1, 2};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0010", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "x, y");
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "x [2, 64], y [2, 2, 32]");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of y must equal rank of x, rank(x) is 2");
}

// ---- FillTilingData / SetParams（框架契约，合法输入）----

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l744_tiling_data_null_reports_ez1008_once)
{
    RawOptions o;
    o.withTilingData = false;
    auto raw = BuildRawContext(DocBaseline(), o);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "tiling data ptr is null");
}

TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l818_workspace_null_reports_ez1008_once)
{
    RawOptions o;
    o.withWorkspace = false;
    auto raw = BuildRawContext(DocBaseline(), o);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "workspace sizes is null");
}

// 实测：声明 0 个输出（NodeIoNum(1,0)）时 GE builder 拒绝构建（返回空 context），
// 即 L577（y shape 为空）无法经公开 builder 构造；此处固化该框架行为，避免误判为被测代码缺陷。
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_raw_builder_refuses_zero_outputs)
{
    RawOptions o;
    o.outputIrNum = 0;
    auto raw = BuildRawContext(DocBaseline(), o);
    EXPECT_EQ(raw->holder.GetContext<gert::TilingContext>(), nullptr);
}

// L748：合法输入 + memset_s 故障注入 → FillTilingData 上报 EZ1008
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_l748_memset_s_failure_reports_ez1008_once)
{
    auto raw = BuildRawContext(DocBaseline(), RawOptions{});
    ScopedErrorContext errorContext;
    g_failMemsetS = true;
    const ge::graphStatus status = RunRawTiling(raw);
    g_failMemsetS = false;
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "memset tilingData failed.");
}

// 合法输入 + raw faker（全部框架对象齐全）必须成功，证明 raw 构造路径本身不会误触发框架契约分支
TEST_F(SwigluMxQuantTilingErrorCodeTest, tiling_raw_doc_baseline_reports_no_error)
{
    auto raw = BuildRawContext(DocBaseline(), RawOptions{});
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_SUCCESS);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "raw doc example must not report any error, actual code=" << error.code;
}

} // namespace
