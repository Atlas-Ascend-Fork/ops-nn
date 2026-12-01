/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/inplace_index_add_tiling.h"

using namespace std;

class InplaceIndexAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceIndexAddTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceIndexAddTiling TearDown" << std::endl; }
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int64_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_attr_axis_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{3}, {3}};
    gert::StorageShape shape3 = {{3, 5}, {3, 5}};
    gert::StorageShape shape4 = {{1}, {1}};
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::InplaceIndexAddCompileInfo compile_info;
    compile_info.core_num = 64;
    compile_info.ub_size = 262144;

    string op_type("InplaceIndexAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    compile_info_string = R"({})";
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&shape1, &shape2, &shape3, &shape4})
                      .OutputShapes({&shape1})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// 可配置faker选项：用于构造输入shape缺失、workspace缺失、变体路由等分支场景
static gert::StorageShape MakeInplaceIndexAddShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

struct InplaceIndexAddFakerOptions {
    bool setWorkspace = true;             // 是否设置Workspace
    ge::DataType varDtype = ge::DT_INT32; // var/updates/output的数据类型
    bool setVarDesc = true;               // 是否设置var输入desc
    int32_t deterministic = 0;            // deterministic开关
    std::string npuArch;                  // 平台NpuArch(如"9201")，为空则不设置version资源
    std::vector<int64_t> varDims;         // 为空则用默认{3,5}
    std::vector<int64_t> indicesDims;     // 为空则用默认{3}
    std::vector<int64_t> updatesDims;     // 为空则用默认{3,5}
    int64_t nullFromIndex = -1;           // 从该输入开始(含)置空shape：-1表示不置空
};

static void RunInplaceIndexAddTilingCase(int64_t axis, ge::graphStatus expected,
                                         const InplaceIndexAddFakerOptions& opt = InplaceIndexAddFakerOptions())
{
    std::vector<int64_t> varDims = opt.varDims.empty() ? std::vector<int64_t>{3, 5} : opt.varDims;
    std::vector<int64_t> indicesDims = opt.indicesDims.empty() ? std::vector<int64_t>{3} : opt.indicesDims;
    std::vector<int64_t> updatesDims = opt.updatesDims.empty() ? std::vector<int64_t>{3, 5} : opt.updatesDims;
    gert::StorageShape shape1 = MakeInplaceIndexAddShape(varDims);
    gert::StorageShape shape2 = MakeInplaceIndexAddShape(indicesDims);
    gert::StorageShape shape3 = MakeInplaceIndexAddShape(updatesDims);
    gert::StorageShape shape4 = MakeInplaceIndexAddShape({1});
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::InplaceIndexAddCompileInfo compile_info;
    compile_info.core_num = 64;
    compile_info.ub_size = 262144;

    string op_type("InplaceIndexAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    string parse_compile_info_string = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_compile_info_string.c_str()),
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

    // 从nullFromIndex开始的输入shape置为nullptr：框架按展平数组读取，目标输入的GetInputShape将返回空
    gert::StorageShape* shapePtrs[4] = {&shape1, &shape2, &shape3, &shape4};
    gert::StorageShape* inputPtrs[4];
    for (int i = 0; i < 4; i++) {
        inputPtrs[i] = (opt.nullFromIndex >= 0 && i >= opt.nullFromIndex) ? nullptr : shapePtrs[i];
    }

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType(op_type)
        .NodeIoNum(4, 1)
        .IrInstanceNum({1, 1, 1, 1})
        .InputShapes({inputPtrs[0], inputPtrs[1], inputPtrs[2], inputPtrs[3]})
        .OutputShapes({&shape1})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info));
    if (opt.setVarDesc) {
        tilingFaker.NodeInputTd(0, opt.varDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    tilingFaker.NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    tilingFaker.NodeInputTd(2, opt.varDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    tilingFaker.NodeInputTd(3, opt.varDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    tilingFaker.NodeOutputTd(0, opt.varDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    tilingFaker.NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)}});
    if (opt.deterministic != 0) {
        tilingFaker.DeterministicInfo(opt.deterministic);
    }
    tilingFaker.TilingData(param.get());
    if (opt.setWorkspace) {
        tilingFaker.Workspace(ws_size);
    }
    auto holder = tilingFaker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (!opt.npuArch.empty()) {
        map<string, string> socVersion = {{"NpuArch", opt.npuArch}};
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    }

    EXPECT_EQ(tiling_func(tiling_context), expected);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_axis_out_of_range)
{
    RunInplaceIndexAddTilingCase(10, ge::GRAPH_FAILED);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_var_shape_null)
{
    InplaceIndexAddFakerOptions opt;
    opt.nullFromIndex = 0;
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_indices_shape_null)
{
    InplaceIndexAddFakerOptions opt;
    opt.nullFromIndex = 1;
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_updates_shape_null)
{
    InplaceIndexAddFakerOptions opt;
    opt.nullFromIndex = 2;
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null_determinstic)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    opt.deterministic = 1;
    opt.varDtype = ge::DT_FLOAT; // DETERMIN_DTYPE仅支持FLOAT/FLOAT16/BF16
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null_simd)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    opt.varDims = {2, 16384};
    opt.updatesDims = {3, 16384};
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null_simt_sort)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    opt.varDims = {2, 16};
    opt.indicesDims = {12};
    opt.updatesDims = {12, 16};
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null_simd_sort)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    opt.varDims = {2, 16384};
    opt.indicesDims = {12};
    opt.updatesDims = {12, 16384};
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_ascendc_workspace_null_dma)
{
    InplaceIndexAddFakerOptions opt;
    opt.setWorkspace = false;
    opt.npuArch = "9201";
    opt.varDims = {2, 64};
    opt.updatesDims = {3, 64};
    RunInplaceIndexAddTilingCase(0, ge::GRAPH_FAILED, opt);
}

TEST_F(InplaceIndexAddTiling, test_tiling_parse_compile_info_null)
{
    string compile_info_string = R"({})";
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::InplaceIndexAddCompileInfo compile_info;

    string op_type("InplaceIndexAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    gert::TilingParseContextFaker parseFaker;
    parseFaker.KernelIONum(2, 1);
    parseFaker.Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)});
    auto kernelHolder = parseFaker.Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());

    EXPECT_NE(tiling_parse_func(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}
