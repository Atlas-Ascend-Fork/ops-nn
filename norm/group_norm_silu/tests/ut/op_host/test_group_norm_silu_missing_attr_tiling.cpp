/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * eps 与 activate_silu 为 OPTIONAL 属性（group_norm_silu_def.cpp 中声明默认值 1e-5/true），GE 图模式下可能未下发。
 * arch22 腿 SetAttrParams 未兜底时对 GetAttrPointer 返回的空指针直接解引用导致段错误（arch35/regbase 腿同函数
 * 已有 `ptr == nullptr ? DEFAULT : *ptr` 兜底，arch22 版漏抄）；兜底后缺省按默认值继续 tiling。
 * 用例覆盖（arch22 腿，soc ascend910b 编译目标）：
 *   - 缺省 eps/activate_silu：tiling 成功且 tilingData.epsilon == 1e-5、activateSilu == true
 *   - 显式下发 eps/activate_silu：tilingData 取下发值（对照，证明兜底与显式链路一致）
 */
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "tests/ut/common/any_value.h"
#include "norm/group_norm_silu/op_host/group_norm_silu_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../op_graph/group_norm_silu_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// UT fixture（宿主类，命名与同目录 test_group_norm_silu_tiling.cpp 的 GroupNormSiluTiling 区分）
class GroupNormSiluMissingAttrTiling : public testing::Test {};

namespace {
struct GroupNormSiluAttrCase {
    bool withAttrs; // false: NodeAttrs 仅传 REQUIRED 的 num_groups；true: 显式下发 eps/activate_silu
    float eps;
    bool activateSilu;
};

static void RunGroupNormSiluAttrCase(const GroupNormSiluAttrCase& c)
{
    gert::StorageShape x_shape = {{384, 3968, 64, 65}, {384, 3968, 64, 65}};
    gert::StorageShape gamma_shape = {{3968}, {3968}};
    gert::StorageShape beta_shape = {{3968}, {3968}};
    gert::StorageShape y_shape = {{384, 3968, 64, 65}, {384, 3968, 64, 65}};
    gert::StorageShape mean_shape = {{12288}, {12288}};
    gert::StorageShape rstd_shape = {{12288}, {12288}};

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GroupNormSiluCompileInfo compile_info;

    std::string op_type("GroupNormSilu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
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
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    // num_groups 为 REQUIRED 属性必须下发；eps/activate_silu 按用例决定是否下发
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    attrs.emplace_back("num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32));
    if (c.withAttrs) {
        attrs.emplace_back("eps", Ops::NN::AnyValue::CreateFrom<float>(c.eps));
        attrs.emplace_back("activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(c.activateSilu));
    }
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, &beta_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(attrs)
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

    // 宏定义的 TilingData 类 getter 读构造期成员缓存，从 raw buffer reinterpret 的对象不能直接 get_xxx()，
    // 按字段序列解析 raw 码流：14 个 int64 字段后是 epsilon(float, offset 112)、activateSilu(int64, offset 120)
    const auto* raw = tiling_context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    size_t epsOffset = 14 * sizeof(int64_t);
    ASSERT_GE(raw->GetDataSize(), epsOffset + sizeof(int64_t) + sizeof(float));
    float epsRead = 0.0f;
    int64_t siluRead = 0;
    std::memcpy(&epsRead, static_cast<const uint8_t*>(raw->GetData()) + epsOffset, sizeof(float));
    std::memcpy(&siluRead, static_cast<const uint8_t*>(raw->GetData()) + epsOffset + sizeof(int64_t), sizeof(int64_t));
    EXPECT_FLOAT_EQ(epsRead, c.eps) << "epsilon should be " << c.eps;
    EXPECT_EQ(siluRead, static_cast<int64_t>(c.activateSilu ? 1 : 0)) << "activateSilu should be " << c.activateSilu;
}

} // namespace

// 缺省 eps/activate_silu：tiling 成功，按 def 默认值 1e-5/true 兜底
TEST_F(GroupNormSiluMissingAttrTiling, default_semantics_missing_optional_attrs)
{
    GroupNormSiluAttrCase c{false, 1e-5f, true};
    RunGroupNormSiluAttrCase(c);
}

// 对照：显式下发 eps=0.01/activate_silu=false，tilingData 取下发值
TEST_F(GroupNormSiluMissingAttrTiling, explicit_attrs_align_default_semantics)
{
    GroupNormSiluAttrCase c{true, 0.01f, false};
    RunGroupNormSiluAttrCase(c);
}
