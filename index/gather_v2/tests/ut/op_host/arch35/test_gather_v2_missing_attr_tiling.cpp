/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>

#include "array_ops.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "../../../../op_host/arch35/gather_v2_tiling_arch35.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;

class GatherV2MissingAttrTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherV2MissingAttrTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherV2MissingAttrTilingTest TearDown" << std::endl; }
};

// batch_dims 与 negative_index_support 均为 OPTIONAL 属性（见 gather_v2_def.cpp，默认 0/false），GE
// 图模式下可能不携带。 未修复时 tiling 直接解引用 GetAttrPointer 返回的空指针导致段错误；修复后缺省按 def
// 默认值兜底，tiling 应成功。
struct GatherV2AttrCase {
    bool withAttrs; // false: NodeAttrs({}) 模拟 GE 图模式缺省；true: 显式下发两属性
    int64_t batchDims;
    bool negIndexSupport;
    uint64_t expectKey;
};

static void RunGatherV2TilingCase(const GatherV2AttrCase& c)
{
    gert::StorageShape params_shape = {{2, 5}, {2, 5}};
    gert::StorageShape indices_shape = {{2, 3}, {2, 3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{2, 3, 5}, {2, 3, 5}};
    ge::DataType params_dtype = ge::DT_INT32;
    ge::DataType indices_dtype = ge::DT_INT32;

    // axis 常量输入（index=2），值 0：输出形状 = indices 形状 + x 除 axis 外形状 = {2,3,5}，与 y_shape 一致
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> axis_tensors;
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t)]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{1}, {1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, ge::DT_INT32, nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<int64_t*>(input_tensor + 1);
    tensor_data[0] = 0;
    input_tensor->SetData(gert::TensorData{tensor_data});
    axis_tensors.emplace_back(size_t(2), std::move(input_tensor_holder));

    string compile_info_string = R"({
             "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                               "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                               "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                               "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                               "CORE_NUM": 64}
                               })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npu_arch = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    // TilingContextFaker 不可拷贝，先拼属性列表再一次性链式构造
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (c.withAttrs) {
        attrs = {{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(c.batchDims)},
                 {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(c.negIndexSupport)}};
    }
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&params_shape, &indices_shape, &axis_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(axis_tensors)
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
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npu_arch);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), c.expectKey);
}

TEST_F(GatherV2MissingAttrTilingTest, repro_arch35_missing_attrs_default_semantics)
{
    // 缺省两属性：tiling 成功，等价于 batch_dims=0 / negative_index_support=false（对照用例 expectKey）
    GatherV2AttrCase c{false, 0, false, 2000000004};
    RunGatherV2TilingCase(c);
}

TEST_F(GatherV2MissingAttrTilingTest, explicit_attrs_align_default_semantics)
{
    // 显式下发 batch_dims=0 / negative_index_support=false：tiling key 与缺省用例一致，证明缺省兜底值与 def 默认值等价
    GatherV2AttrCase c{true, 0, false, 2000000004};
    RunGatherV2TilingCase(c);
}
