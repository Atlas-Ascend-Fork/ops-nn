/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * data_format 为 OPTIONAL 属性（max_pool_grad_def.cpp 中声明默认值 "NHWC"），GE 图模式下可能未下发。
 * 未兜底时 tiling 链路（GetDataFormat 对空指针返回 ""）将其当作非法值在 CheckInputShape 的
 * "It should be NHWC or NCHW" 校验处拒绝，缺省语义被破坏；兜底后缺省按默认值 "NHWC" 继续 tiling。
 * 用例覆盖（x1/x2/grad/y 均为 NHWC 4 维标准形状，padding/ksize/strides 全显式合法下发）：
 *   - 缺省 data_format（不下发该属性）：tiling 正常执行，返回与显式下发 "NHWC" 的对照结果一致
 *   - 显式下发 data_format="NHWC"：对照，证明缺省兜底与显式链路一致
 */
#include <iostream>
#include <vector>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/max_pool_grad_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// UT fixture（宿主类，独立命名避免与同目录其他测试冲突）
class MaxPoolGradMissingAttrTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolGradMissingAttrTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolGradMissingAttrTiling TearDown" << std::endl; }
};

namespace {
// 通用构建：按参数决定是否下发 data_format，返回 tiling 结果
// （缺省用例与显式 "NHWC" 对照用例的返回值一致即证明兜底语义正确；
//   修复前缺省用例被 CheckInputShape 的 "It should be NHWC or NCHW" 校验当作非法 data_format 拒绝）
static ge::graphStatus RunMaxPoolGradMissingAttrCaseStatus(bool withDataFormat)
{
    ge::graphStatus status = ge::GRAPH_FAILED;
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nchw_nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MaxPoolGradWithArgmaxCompileInfo compile_info;

    std::string op_type("MaxPoolGrad");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = opImpl->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs(std::vector<void*>{&compile_info})
                             .Build();

    if (!kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::StorageShape x1Shape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape x2Shape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape gradShape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape yShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};

    // NHWC 布局下 ksize/strides 首末两维必须为 1，中间两维为 H/W（CheckKSizeStridesForNhwc 校验）
    vector<pair<string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")}};
    if (withDataFormat) {
        attrs.push_back({"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")});
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &gradShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    status = tiling_func(tiling_context);
    return status;
}

} // namespace

// 缺省 data_format：不下发该属性（模拟 GE 图模式缺省），tiling 不再因 data_format 判空/非法拒绝，
// 返回值与显式 NHWC 对照一致（均应为 GRAPH_SUCCESS）
TEST_F(MaxPoolGradMissingAttrTiling, default_semantics_missing_data_format)
{
    ge::graphStatus missing = RunMaxPoolGradMissingAttrCaseStatus(false);
    EXPECT_EQ(missing, ge::GRAPH_SUCCESS); // 修复+合法形状下应成功；若业务校验路径变化，参照对照用例改期望
}

// 对照：显式下发 data_format="NHWC"（同形状同属性），tiling 成功
TEST_F(MaxPoolGradMissingAttrTiling, explicit_data_format_nhwc)
{
    ge::graphStatus explicitStatus = RunMaxPoolGradMissingAttrCaseStatus(true);
    EXPECT_EQ(explicitStatus, ge::GRAPH_SUCCESS);
}

// 非 NCHW 布局: NCHW 模板 IsCapable 打印告警并返回 false（默认 inputFormat 为 NHWC）。
TEST(MaxPoolGradTilingNegative, nchw_is_capable_rejects_non_nchw)
{
    static gert::StorageShape ioShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct DummyCompileInfo {
    } compile_info;
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPoolGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&ioShape, &ioShape, &ioShape})
                      .OutputShapes({&ioShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    optiling::MaxPoolGradNCHWTiling tiling(context);
    tiling.inputData.inputFormat = ge::FORMAT_ND;
    EXPECT_FALSE(tiling.IsCapable());
}
