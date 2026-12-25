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
#include <map>
#include <string>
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
#include "../../../../op_host/arch35/inplace_index_add_tiling_arch35.h"
#include "../../../../op_host/arch35/inplace_index_add_determinstic_tiling.h"
#include "../../../../op_host/arch35/inplace_index_add_dma_tiling.h"
#include "../../../../op_host/arch35/inplace_index_add_simd_sort_tiling.h"
#include "../../../../op_host/arch35/inplace_index_add_simd_tiling.h"
#include "../../../../op_host/arch35/inplace_index_add_simt_sort_tiling.h"
#include "../../../../op_host/arch35/inplace_index_add_simt_tiling.h"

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

namespace {
constexpr int64_t DEFAULT_CORE_NUM = 64;
constexpr int64_t DEFAULT_UB_SIZE = 262144;
constexpr int64_t UB_SIZE_ARCH35 = 229376;
constexpr uint64_t TILING_DATA_CAPACITY = 4096U;

struct TilingEnvironment {
    fe::PlatFormInfos platformInfo;
    optiling::InplaceIndexAddCompileInfo compileInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    explicit TilingEnvironment(int64_t coreNum = DEFAULT_CORE_NUM, int64_t ubSize = DEFAULT_UB_SIZE)
    {
        string compileInfoString = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                               "Intrinsic_fix_pipe_l0c2out": false,
                               "Intrinsic_data_move_l12ub": true,
                               "Intrinsic_data_move_l0c2ub": true,
                               "Intrinsic_data_move_out2l1_nd2nz": false,
                               "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                               "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                               "CORE_NUM": 64}})";
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
        platformInfo.Init();
        compileInfo.core_num = coreNum;
        compileInfo.ub_size = ubSize;
        compileInfo.coreNum = coreNum;
        compileInfo.ubSize = ubSize;
    }
};

struct CaseConfig {
    vector<int64_t> varDims = {2, 4, 8};
    vector<int64_t> indicesDims = {3};
    vector<int64_t> updatesDims = {2, 3, 8};
    int64_t axis = 1;
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType indicesDtype = ge::DT_INT64;
    int32_t deterministic = 0;
    string npuArch;
    bool setWorkspace = true;
    bool alphaPresent = true;
    vector<int64_t> alphaDims = {1};
    int64_t indicesStride = 1;
};

gert::StorageShape MakeShape(const vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

void ApplyPlatform(gert::TilingContext* context, TilingEnvironment& environment, const string& npuArch)
{
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", environment.socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", environment.aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", environment.intrinsics);
    if (!npuArch.empty()) {
        map<string, string> socVersion = {{"NpuArch", npuArch}};
        context->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    }
}

gert::KernelRunContextHolder BuildContext(const CaseConfig& config, TilingEnvironment& environment)
{
    gert::StorageShape shape1 = MakeShape(config.varDims);
    gert::StorageShape shape2 = MakeShape(config.indicesDims);
    gert::StorageShape shape3 = MakeShape(config.updatesDims);
    gert::StorageShape shape4 = MakeShape(config.alphaDims);

    static auto tilingData = gert::TilingData::CreateCap(TILING_DATA_CAPACITY);
    EXPECT_NE(tilingData, nullptr);
    if (tilingData == nullptr) {
        return {};
    }
    static gert::ContinuousVector workspaceVector;
    workspaceVector.Init(1);

    gert::TilingContextFaker faker;
    faker.SetOpType("InplaceIndexAdd");
    if (config.alphaPresent) {
        faker.NodeIoNum(4, 1)
            .IrInstanceNum({1, 1, 1, 1})
            .InputShapes({&shape1, &shape2, &shape3, &shape4})
            .OutputShapes({&shape1})
            .NodeInputTd(0, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, config.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    } else {
        faker.NodeIoNum(3, 1)
            .IrInstanceNum({1, 1, 1, 0})
            .InputShapes({&shape1, &shape2, &shape3})
            .OutputShapes({&shape1})
            .NodeInputTd(0, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, config.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, config.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.CompileInfo(&environment.compileInfo)
        .PlatformInfo(&environment.platformInfo)
        .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(config.axis)}});
    if (config.deterministic != 0) {
        faker.DeterministicInfo(config.deterministic);
    }
    faker.TilingData(tilingData.get());
    if (config.setWorkspace) {
        faker.Workspace(&workspaceVector);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context, nullptr);
    if (context != nullptr) {
        ApplyPlatform(context, environment, config.npuArch);
    }
    return holder;
}

ge::graphStatus RunTiling(const CaseConfig& config, TilingEnvironment& environment)
{
    auto holder = BuildContext(config, environment);
    auto* context = holder.GetContext<gert::TilingContext>();
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAdd");
    EXPECT_NE(context, nullptr);
    EXPECT_NE(impl, nullptr);
    if (context == nullptr || impl == nullptr || impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return impl->tiling(context);
}
} // namespace

class InplaceIndexAddCoverageTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceIndexAddCoverageTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "InplaceIndexAddCoverageTiling TearDown" << std::endl; }
};

TEST_F(InplaceIndexAddCoverageTiling, test_base_class_defaults_and_cast_helpers)
{
    TilingEnvironment environment;
    CaseConfig config;
    auto holder = BuildContext(config, environment);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    optiling::InplaceIndexAddTiling tiling(context);
    tiling.totalCoreNum_ = DEFAULT_CORE_NUM;
    tiling.ubSize_ = UB_SIZE_ARCH35;
    tiling.workspaceSize_ = 0;
    EXPECT_TRUE(tiling.IsCapable());
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetTilingKey(), 0U);
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_SUCCESS);
    tiling.DumpTilingInfo();

    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.varInAxis_ = 100;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 4U);
    tiling.varInAxis_ = 1000;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 1U);
    tiling.varInAxis_ = 100000;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 0U);

    tiling.indicesDtype_ = ge::DT_INT64;
    tiling.varInAxis_ = 100;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 5U);
    tiling.varInAxis_ = 1000;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 3U);
    tiling.varInAxis_ = 100000;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 2U);
    tiling.varInAxis_ = 3000000000LL;
    tiling.indicesCastMode_ = 0;
    tiling.GetCastTypeForSort();
    EXPECT_EQ(tiling.indicesCastMode_, 0U);

    tiling.dtype_ = ge::DT_INT16;
    tiling.castTypeSize_ = 0;
    tiling.GetCastTypeSize();
    EXPECT_EQ(tiling.castTypeSize_, 4);
    tiling.dtype_ = ge::DT_INT8;
    tiling.castTypeSize_ = 0;
    tiling.GetCastTypeSize();
    EXPECT_EQ(tiling.castTypeSize_, 4);
    tiling.dtype_ = ge::DT_UINT8;
    tiling.castTypeSize_ = 0;
    tiling.GetCastTypeSize();
    EXPECT_EQ(tiling.castTypeSize_, 4);
    tiling.dtype_ = ge::DT_BOOL;
    tiling.castTypeSize_ = 0;
    tiling.GetCastTypeSize();
    EXPECT_EQ(tiling.castTypeSize_, 2);
    tiling.dtype_ = ge::DT_FLOAT;
    tiling.castTypeSize_ = 0;
    tiling.GetCastTypeSize();
    EXPECT_EQ(tiling.castTypeSize_, 0);
}

TEST_F(InplaceIndexAddCoverageTiling, test_tiling_data_header_fields)
{
    optiling::InplaceIndexAddForAscendcTilingData base;
    base.set_preAxis(1);
    base.set_varInAxis(2);
    base.set_updatesInAxis(3);
    base.set_afterAxis(4);
    base.set_ubFactor(5);
    base.set_colUbFactor(6);
    base.set_indicesUbFactor(7);
    EXPECT_EQ(base.get_preAxis(), 1);
    EXPECT_EQ(base.get_varInAxis(), 2);
    EXPECT_EQ(base.get_updatesInAxis(), 3);
    EXPECT_EQ(base.get_afterAxis(), 4);
    EXPECT_EQ(base.get_ubFactor(), 5);
    EXPECT_EQ(base.get_colUbFactor(), 6);
    EXPECT_EQ(base.get_indicesUbFactor(), 7);

    optiling::InplaceIndexAddDeterminsticTilingData det;
    det.set_preAxis(1);
    det.set_varInAxis(2);
    det.set_updatesInAxis(3);
    det.set_afterAxis(4);
    det.set_usedCoreNumBefore(5);
    det.set_usedCoreNumAfter(6);
    det.set_ubIndexFactor(7);
    det.set_afterAxisFactor(8);
    det.set_ubVarOptiFactor(9);
    det.set_eachCorePreAxisCount(10);
    det.set_tailCorePreAxisCount(11);
    det.set_updateLoopSize(12);
    det.set_updateTailNum(13);
    det.set_indicesLoopSize(14);
    det.set_indiceAxisTailNum(15);
    det.set_isSplitPreAxis(16);
    det.set_eachCoreAfterAxisCount(17);
    det.set_tailCoreAfterAxisCount(18);
    det.set_tailUpdateLoopSize(19);
    det.set_tailUpdateAxisNum(20);
    det.set_isSplitAfterAxis(21);
    det.set_ubQuantaIndxFactor(22);
    det.set_ubVarFactor(23);
    det.set_eachCoreIndexCount(24);
    det.set_tailCoreIndexCount(25);
    det.set_eachCoreVarCount(26);
    det.set_tailCoreVarCount(27);
    det.set_isWithAlpha(28);
    det.set_isDeterminstic(29);
    det.set_isOpti(30);
    EXPECT_EQ(det.get_preAxis(), 1);
    EXPECT_EQ(det.get_varInAxis(), 2);
    EXPECT_EQ(det.get_updatesInAxis(), 3);
    EXPECT_EQ(det.get_afterAxis(), 4);
    EXPECT_EQ(det.get_usedCoreNumBefore(), 5);
    EXPECT_EQ(det.get_usedCoreNumAfter(), 6);
    EXPECT_EQ(det.get_ubIndexFactor(), 7);
    EXPECT_EQ(det.get_afterAxisFactor(), 8);
    EXPECT_EQ(det.get_ubVarOptiFactor(), 9);
    EXPECT_EQ(det.get_eachCorePreAxisCount(), 10);
    EXPECT_EQ(det.get_tailCorePreAxisCount(), 11);
    EXPECT_EQ(det.get_updateLoopSize(), 12);
    EXPECT_EQ(det.get_updateTailNum(), 13);
    EXPECT_EQ(det.get_indicesLoopSize(), 14);
    EXPECT_EQ(det.get_indiceAxisTailNum(), 15);
    EXPECT_EQ(det.get_isSplitPreAxis(), 16);
    EXPECT_EQ(det.get_eachCoreAfterAxisCount(), 17);
    EXPECT_EQ(det.get_tailCoreAfterAxisCount(), 18);
    EXPECT_EQ(det.get_tailUpdateLoopSize(), 19);
    EXPECT_EQ(det.get_tailUpdateAxisNum(), 20);
    EXPECT_EQ(det.get_isSplitAfterAxis(), 21);
    EXPECT_EQ(det.get_ubQuantaIndxFactor(), 22);
    EXPECT_EQ(det.get_ubVarFactor(), 23);
    EXPECT_EQ(det.get_eachCoreIndexCount(), 24);
    EXPECT_EQ(det.get_tailCoreIndexCount(), 25);
    EXPECT_EQ(det.get_eachCoreVarCount(), 26);
    EXPECT_EQ(det.get_tailCoreVarCount(), 27);
    EXPECT_EQ(det.get_isWithAlpha(), 28);
    EXPECT_EQ(det.get_isDeterminstic(), 29);
    EXPECT_EQ(det.get_isOpti(), 30);

    optiling::InplaceIndexAddDmaTilingData dma;
    dma.set_preAxis(1);
    dma.set_varInAxis(2);
    dma.set_updatesInAxis(3);
    dma.set_afterAxis(4);
    dma.set_usedCoreNumBefore(5);
    dma.set_ubIndexFactor(6);
    dma.set_afterAxisFactor(7);
    dma.set_eachCoreIndexCount(8);
    dma.set_tailCoreIndexCount(9);
    dma.set_mainCoreIndicesLoop(10);
    dma.set_tailCoreIndicesLoop(11);
    dma.set_mainCoreTailIndices(12);
    dma.set_tailCoreTailIndices(13);
    dma.set_isSplitIndicesAxis(14);
    dma.set_eachCorePreAxisCount(15);
    dma.set_tailCorePreAxisCount(16);
    dma.set_indicesLoopSize(17);
    dma.set_indiceAxisTailNum(18);
    dma.set_isSplitPreAxis(19);
    dma.set_eachCoreAfterAxisCount(20);
    dma.set_tailCoreAfterAxisCount(21);
    dma.set_updateLoopSize(22);
    dma.set_updateTailNum(23);
    dma.set_tailUpdateLoopSize(24);
    dma.set_tailUpdateAxisNum(25);
    dma.set_isSplitAfterAxis(26);
    dma.set_isWithAlpha(27);
    dma.set_indicesStride(28);
    EXPECT_EQ(dma.get_preAxis(), 1);
    EXPECT_EQ(dma.get_varInAxis(), 2);
    EXPECT_EQ(dma.get_updatesInAxis(), 3);
    EXPECT_EQ(dma.get_afterAxis(), 4);
    EXPECT_EQ(dma.get_usedCoreNumBefore(), 5);
    EXPECT_EQ(dma.get_ubIndexFactor(), 6);
    EXPECT_EQ(dma.get_afterAxisFactor(), 7);
    EXPECT_EQ(dma.get_eachCoreIndexCount(), 8);
    EXPECT_EQ(dma.get_tailCoreIndexCount(), 9);
    EXPECT_EQ(dma.get_mainCoreIndicesLoop(), 10);
    EXPECT_EQ(dma.get_tailCoreIndicesLoop(), 11);
    EXPECT_EQ(dma.get_mainCoreTailIndices(), 12);
    EXPECT_EQ(dma.get_tailCoreTailIndices(), 13);
    EXPECT_EQ(dma.get_isSplitIndicesAxis(), 14);
    EXPECT_EQ(dma.get_eachCorePreAxisCount(), 15);
    EXPECT_EQ(dma.get_tailCorePreAxisCount(), 16);
    EXPECT_EQ(dma.get_indicesLoopSize(), 17);
    EXPECT_EQ(dma.get_indiceAxisTailNum(), 18);
    EXPECT_EQ(dma.get_isSplitPreAxis(), 19);
    EXPECT_EQ(dma.get_eachCoreAfterAxisCount(), 20);
    EXPECT_EQ(dma.get_tailCoreAfterAxisCount(), 21);
    EXPECT_EQ(dma.get_updateLoopSize(), 22);
    EXPECT_EQ(dma.get_updateTailNum(), 23);
    EXPECT_EQ(dma.get_tailUpdateLoopSize(), 24);
    EXPECT_EQ(dma.get_tailUpdateAxisNum(), 25);
    EXPECT_EQ(dma.get_isSplitAfterAxis(), 26);
    EXPECT_EQ(dma.get_isWithAlpha(), 27);
    EXPECT_EQ(dma.get_indicesStride(), 28);

    optiling::InplaceIndexAddSimdSortTilingData simdSort;
    simdSort.set_preAxis(1);
    simdSort.set_varInAxis(2);
    simdSort.set_updatesInAxis(3);
    simdSort.set_afterAxis(4);
    simdSort.set_usedCoreNumBefore(5);
    simdSort.set_ubIndexFactor(6);
    simdSort.set_afterAxisFactor(7);
    simdSort.set_eachCoreIndexCount(8);
    simdSort.set_tailCoreIndexCount(9);
    simdSort.set_mainCoreIndicesLoop(10);
    simdSort.set_tailCoreIndicesLoop(11);
    simdSort.set_mainCoreTailIndices(12);
    simdSort.set_tailCoreTailIndices(13);
    simdSort.set_eachCorePreAxisCount(14);
    simdSort.set_tailCorePreAxisCount(15);
    simdSort.set_updateLoopSize(16);
    simdSort.set_updateTailNum(17);
    simdSort.set_indicesLoopSize(18);
    simdSort.set_indiceAxisTailNum(19);
    simdSort.set_eachCoreAfterAxisCount(20);
    simdSort.set_tailCoreAfterAxisCount(21);
    simdSort.set_tailUpdateLoopSize(22);
    simdSort.set_tailUpdateAxisNum(23);
    simdSort.set_isSplitPreAxis(24);
    simdSort.set_isSplitAfterAxis(25);
    simdSort.set_isSplitIndicesAxis(26);
    simdSort.set_isWithAlpha(27);
    simdSort.set_indicesStride(28);
    simdSort.set_indicesCastMode(29);
    simdSort.set_isProcessSingleRow(30);
    EXPECT_EQ(simdSort.get_preAxis(), 1);
    EXPECT_EQ(simdSort.get_varInAxis(), 2);
    EXPECT_EQ(simdSort.get_updatesInAxis(), 3);
    EXPECT_EQ(simdSort.get_afterAxis(), 4);
    EXPECT_EQ(simdSort.get_usedCoreNumBefore(), 5);
    EXPECT_EQ(simdSort.get_ubIndexFactor(), 6);
    EXPECT_EQ(simdSort.get_afterAxisFactor(), 7);
    EXPECT_EQ(simdSort.get_eachCoreIndexCount(), 8);
    EXPECT_EQ(simdSort.get_tailCoreIndexCount(), 9);
    EXPECT_EQ(simdSort.get_mainCoreIndicesLoop(), 10);
    EXPECT_EQ(simdSort.get_tailCoreIndicesLoop(), 11);
    EXPECT_EQ(simdSort.get_mainCoreTailIndices(), 12);
    EXPECT_EQ(simdSort.get_tailCoreTailIndices(), 13);
    EXPECT_EQ(simdSort.get_eachCorePreAxisCount(), 14);
    EXPECT_EQ(simdSort.get_tailCorePreAxisCount(), 15);
    EXPECT_EQ(simdSort.get_updateLoopSize(), 16);
    EXPECT_EQ(simdSort.get_updateTailNum(), 17);
    EXPECT_EQ(simdSort.get_indicesLoopSize(), 18);
    EXPECT_EQ(simdSort.get_indiceAxisTailNum(), 19);
    EXPECT_EQ(simdSort.get_eachCoreAfterAxisCount(), 20);
    EXPECT_EQ(simdSort.get_tailCoreAfterAxisCount(), 21);
    EXPECT_EQ(simdSort.get_tailUpdateLoopSize(), 22);
    EXPECT_EQ(simdSort.get_tailUpdateAxisNum(), 23);
    EXPECT_EQ(simdSort.get_isSplitPreAxis(), 24);
    EXPECT_EQ(simdSort.get_isSplitAfterAxis(), 25);
    EXPECT_EQ(simdSort.get_isSplitIndicesAxis(), 26);
    EXPECT_EQ(simdSort.get_isWithAlpha(), 27);
    EXPECT_EQ(simdSort.get_indicesStride(), 28);
    EXPECT_EQ(simdSort.get_indicesCastMode(), 29);
    EXPECT_EQ(simdSort.get_isProcessSingleRow(), 30);

    optiling::InplaceIndexAddSimdTilingData simd;
    simd.set_preAxis(1);
    simd.set_varInAxis(2);
    simd.set_updatesInAxis(3);
    simd.set_afterAxis(4);
    simd.set_ubFactor(5);
    simd.set_usedCoreNumBefore(6);
    simd.set_ubIndexFactor(7);
    simd.set_afterAxisFactor(8);
    simd.set_eachCoreIndexCount(9);
    simd.set_tailCoreIndexCount(10);
    simd.set_mainCoreIndicesLoop(11);
    simd.set_tailCoreIndicesLoop(12);
    simd.set_mainCoreTailIndices(13);
    simd.set_tailCoreTailIndices(14);
    simd.set_eachCorePreAxisCount(15);
    simd.set_tailCorePreAxisCount(16);
    simd.set_updateLoopSize(17);
    simd.set_updateTailNum(18);
    simd.set_indicesLoopSize(19);
    simd.set_indiceAxisTailNum(20);
    simd.set_isSplitPreAxis(21);
    simd.set_eachCoreAfterAxisCount(22);
    simd.set_tailCoreAfterAxisCount(23);
    simd.set_tailUpdateLoopSize(24);
    simd.set_tailUpdateAxisNum(25);
    simd.set_isSplitAfterAxis(26);
    simd.set_isSplitIndicesAxis(27);
    simd.set_isWithAlpha(28);
    simd.set_indicesStride(29);
    EXPECT_EQ(simd.get_preAxis(), 1);
    EXPECT_EQ(simd.get_varInAxis(), 2);
    EXPECT_EQ(simd.get_updatesInAxis(), 3);
    EXPECT_EQ(simd.get_afterAxis(), 4);
    EXPECT_EQ(simd.get_ubFactor(), 5);
    EXPECT_EQ(simd.get_usedCoreNumBefore(), 6);
    EXPECT_EQ(simd.get_ubIndexFactor(), 7);
    EXPECT_EQ(simd.get_afterAxisFactor(), 8);
    EXPECT_EQ(simd.get_eachCoreIndexCount(), 9);
    EXPECT_EQ(simd.get_tailCoreIndexCount(), 10);
    EXPECT_EQ(simd.get_mainCoreIndicesLoop(), 11);
    EXPECT_EQ(simd.get_tailCoreIndicesLoop(), 12);
    EXPECT_EQ(simd.get_mainCoreTailIndices(), 13);
    EXPECT_EQ(simd.get_tailCoreTailIndices(), 14);
    EXPECT_EQ(simd.get_eachCorePreAxisCount(), 15);
    EXPECT_EQ(simd.get_tailCorePreAxisCount(), 16);
    EXPECT_EQ(simd.get_updateLoopSize(), 17);
    EXPECT_EQ(simd.get_updateTailNum(), 18);
    EXPECT_EQ(simd.get_indicesLoopSize(), 19);
    EXPECT_EQ(simd.get_indiceAxisTailNum(), 20);
    EXPECT_EQ(simd.get_isSplitPreAxis(), 21);
    EXPECT_EQ(simd.get_eachCoreAfterAxisCount(), 22);
    EXPECT_EQ(simd.get_tailCoreAfterAxisCount(), 23);
    EXPECT_EQ(simd.get_tailUpdateLoopSize(), 24);
    EXPECT_EQ(simd.get_tailUpdateAxisNum(), 25);
    EXPECT_EQ(simd.get_isSplitAfterAxis(), 26);
    EXPECT_EQ(simd.get_isSplitIndicesAxis(), 27);
    EXPECT_EQ(simd.get_isWithAlpha(), 28);
    EXPECT_EQ(simd.get_indicesStride(), 29);

    optiling::InplaceIndexAddSimtSortTilingData simtSort;
    simtSort.set_preAxis(1);
    simtSort.set_varInAxis(2);
    simtSort.set_updatesInAxis(3);
    simtSort.set_afterAxis(4);
    simtSort.set_indicesUbFactor(5);
    simtSort.set_indicesLoopSize(6);
    simtSort.set_indiceAxisTailNum(7);
    simtSort.set_tailBlockIndicesLoopSize(8);
    simtSort.set_eachCoreIndexCount(9);
    simtSort.set_sortShareBufSize(10);
    simtSort.set_normalUpdatesPreNum(11);
    simtSort.set_tailUpdatesPreNum(12);
    simtSort.set_updatesPreLoop(13);
    simtSort.set_usedCoreNum(14);
    simtSort.set_indicesStride(15);
    simtSort.set_indicesCastMode(16);
    EXPECT_EQ(simtSort.get_preAxis(), 1);
    EXPECT_EQ(simtSort.get_varInAxis(), 2);
    EXPECT_EQ(simtSort.get_updatesInAxis(), 3);
    EXPECT_EQ(simtSort.get_afterAxis(), 4);
    EXPECT_EQ(simtSort.get_indicesUbFactor(), 5);
    EXPECT_EQ(simtSort.get_indicesLoopSize(), 6);
    EXPECT_EQ(simtSort.get_indiceAxisTailNum(), 7);
    EXPECT_EQ(simtSort.get_tailBlockIndicesLoopSize(), 8);
    EXPECT_EQ(simtSort.get_eachCoreIndexCount(), 9);
    EXPECT_EQ(simtSort.get_sortShareBufSize(), 10);
    EXPECT_EQ(simtSort.get_normalUpdatesPreNum(), 11);
    EXPECT_EQ(simtSort.get_tailUpdatesPreNum(), 12);
    EXPECT_EQ(simtSort.get_updatesPreLoop(), 13);
    EXPECT_EQ(simtSort.get_usedCoreNum(), 14);
    EXPECT_EQ(simtSort.get_indicesStride(), 15);
    EXPECT_EQ(simtSort.get_indicesCastMode(), 16);

    optiling::InplaceIndexAddSimtTilingData simt;
    simt.set_preAxis(1);
    simt.set_varInAxis(2);
    simt.set_updatesInAxis(3);
    simt.set_afterAxis(4);
    simt.set_ubFactor(5);
    simt.set_colUbFactor(6);
    simt.set_indicesStride(7);
    simt.set_indicesUbFactor(8);
    EXPECT_EQ(simt.get_preAxis(), 1);
    EXPECT_EQ(simt.get_varInAxis(), 2);
    EXPECT_EQ(simt.get_updatesInAxis(), 3);
    EXPECT_EQ(simt.get_afterAxis(), 4);
    EXPECT_EQ(simt.get_ubFactor(), 5);
    EXPECT_EQ(simt.get_colUbFactor(), 6);
    EXPECT_EQ(simt.get_indicesStride(), 7);
    EXPECT_EQ(simt.get_indicesUbFactor(), 8);
}

TEST_F(InplaceIndexAddCoverageTiling, test_negative_axis_and_view_indices)
{
    TilingEnvironment environment;
    CaseConfig config;
    config.varDims = {2, 4, 8};
    config.indicesDims = {3};
    config.updatesDims = {2, 3, 8};
    config.axis = -2;
    EXPECT_EQ(RunTiling(config, environment), ge::GRAPH_SUCCESS);

    TilingEnvironment viewEnvironment;
    CaseConfig viewConfig;
    viewConfig.varDims = {2, 4, 8};
    viewConfig.indicesDims = {3};
    viewConfig.updatesDims = {2, 3, 8};
    viewConfig.axis = 1;
    viewConfig.indicesDtype = ge::DT_INT32;
    viewConfig.indicesStride = 7;
    auto holder = BuildContext(viewConfig, viewEnvironment);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    gert::StorageShape indicesShape = MakeShape(viewConfig.indicesDims);
    gert::TensorV2 viewTensor;
    viewTensor.MutableStorageShape() = indicesShape.MutableStorageShape();
    viewTensor.MutableOriginShape() = indicesShape.MutableOriginShape();
    viewTensor.SetDataType(viewConfig.indicesDtype);
    viewTensor.SetStorageFormat(ge::FORMAT_ND);
    viewTensor.SetOriginFormat(ge::FORMAT_ND);
    viewTensor.MutableStride() = gert::Stride({viewConfig.indicesStride});
    viewTensor.SetOffset(0);
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernelContext, nullptr);
    auto* inputChain = kernelContext->MutableInput(1);
    ASSERT_NE(inputChain, nullptr);
    inputChain->any_value_.data.pointer = &viewTensor;
    inputChain->any_value_.deleter = nullptr;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAdd");
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_alpha_invalid_and_absent)
{
    TilingEnvironment environment;
    CaseConfig badAlpha;
    badAlpha.alphaDims = {2};
    EXPECT_EQ(RunTiling(badAlpha, environment), ge::GRAPH_FAILED);

    TilingEnvironment noAlphaEnvironment;
    CaseConfig noAlpha;
    noAlpha.alphaPresent = false;
    noAlpha.varDims = {2, 10, 10};
    noAlpha.indicesDims = {50};
    noAlpha.updatesDims = {2, 50, 10};
    noAlpha.axis = 1;
    noAlpha.dtype = ge::DT_INT64;
    noAlpha.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(noAlpha, noAlphaEnvironment), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_scalar_var_shape)
{
    TilingEnvironment environment;
    CaseConfig config;
    config.varDims = {};
    config.indicesDims = {1};
    config.updatesDims = {1};
    config.axis = 0;
    EXPECT_EQ(RunTiling(config, environment), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_split_after_branches)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 10, 1000000};
    config1.indicesDims = {1};
    config1.updatesDims = {1, 1, 1000000};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 10, 10000};
    config2.indicesDims = {1};
    config2.updatesDims = {1, 1, 10000};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_cast_dtypes)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 10, 10000};
    config1.indicesDims = {1};
    config1.updatesDims = {1, 1, 10000};
    config1.axis = 1;
    config1.dtype = ge::DT_INT16;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2 = config1;
    config2.dtype = ge::DT_BOOL;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_direct_split_paths)
{
    TilingEnvironment environment;
    CaseConfig config;
    auto holder = BuildContext(config, environment);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    {
        optiling::InplaceIndexAddSimdTiling tiling(context);
        tiling.totalCoreNum_ = DEFAULT_CORE_NUM;
        tiling.ubSize_ = UB_SIZE_ARCH35;
        tiling.varTypeSize_ = 4;
        tiling.indicesTypeSize_ = 8;
        tiling.afterAxis_ = 10;
        tiling.preAxis_ = 1;
        tiling.indicesAxis_ = 500;
        tiling.varAxis_ = 500;
        tiling.ubIndexFactor_ = 100000;
        tiling.castTypeSize_ = 0;
        tiling.indicesStride_ = 1;
        EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.isSplitIndicesAxis_, 1);
    }
    {
        optiling::InplaceIndexAddSimdTiling tiling(context);
        tiling.totalCoreNum_ = DEFAULT_CORE_NUM;
        tiling.ubSize_ = UB_SIZE_ARCH35;
        tiling.varTypeSize_ = 4;
        tiling.indicesTypeSize_ = 8;
        tiling.afterAxis_ = 10;
        tiling.preAxis_ = 1;
        tiling.indicesAxis_ = 500;
        tiling.varAxis_ = 500;
        tiling.ubIndexFactor_ = 0;
        tiling.castTypeSize_ = 0;
        tiling.indicesStride_ = 1;
        EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.isSplitIndicesAxis_, 1);
    }
    {
        optiling::InplaceIndexAddSimdTiling tiling(context);
        tiling.totalCoreNum_ = DEFAULT_CORE_NUM;
        tiling.ubSize_ = 20000;
        tiling.varTypeSize_ = 4;
        tiling.indicesTypeSize_ = 8;
        tiling.afterAxis_ = 2000;
        tiling.preAxis_ = 100;
        tiling.indicesAxis_ = 10;
        tiling.varAxis_ = 10;
        tiling.ubIndexFactor_ = 0;
        tiling.castTypeSize_ = 0;
        tiling.indicesStride_ = 1;
        EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.isSplitPreAxis_, 1);
    }
    {
        optiling::InplaceIndexAddSimdTiling tiling(context);
        tiling.totalCoreNum_ = DEFAULT_CORE_NUM;
        tiling.ubSize_ = UB_SIZE_ARCH35;
        tiling.varTypeSize_ = 4;
        tiling.indicesTypeSize_ = 8;
        tiling.afterAxis_ = 100;
        tiling.preAxis_ = 100;
        tiling.indicesAxis_ = 10;
        tiling.varAxis_ = 10;
        tiling.ubIndexFactor_ = 0;
        tiling.castTypeSize_ = 0;
        tiling.indicesStride_ = 1;
        EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.isSplitPreAxis_, 1);
    }
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_sort_split_after)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 100, 300000};
    config1.indicesDims = {500};
    config1.updatesDims = {1, 500, 300000};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 100, 262144};
    config2.indicesDims = {500};
    config2.updatesDims = {1, 500, 262144};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {1, 32767, 262144};
    config3.indicesDims = {163835};
    config3.updatesDims = {1, 163835, 262144};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT;
    config3.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_sort_split_indices)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 100, 5000};
    config1.indicesDims = {500};
    config1.updatesDims = {1, 500, 5000};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 100, 1000};
    config2.indicesDims = {500};
    config2.updatesDims = {1, 500, 1000};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {1, 32767, 1000};
    config3.indicesDims = {163835};
    config3.updatesDims = {1, 163835, 1000};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT;
    config3.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simd_sort_split_pre)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1000, 100, 20000};
    config1.indicesDims = {500};
    config1.updatesDims = {1000, 500, 20000};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1000, 100, 100};
    config2.indicesDims = {500};
    config2.updatesDims = {1000, 500, 100};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {500000, 40000, 100};
    config3.indicesDims = {200000};
    config3.updatesDims = {500000, 200000, 100};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT;
    config3.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simt_sort_paths)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {100, 100, 10};
    config1.indicesDims = {500};
    config1.updatesDims = {100, 500, 10};
    config1.axis = 1;
    config1.dtype = ge::DT_INT64;
    config1.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 32767, 10};
    config2.indicesDims = {163835};
    config2.updatesDims = {1, 163835, 10};
    config2.axis = 1;
    config2.dtype = ge::DT_INT64;
    config2.indicesDtype = ge::DT_INT32;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_simt_paths)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {2, 10, 10};
    config1.indicesDims = {3};
    config1.updatesDims = {2, 3, 10};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2 = config1;
    config2.dtype = ge::DT_INT16;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3 = config1;
    config3.dtype = ge::DT_BOOL;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);

    TilingEnvironment environment4;
    CaseConfig config4;
    config4.varDims = {2, 10, 1000};
    config4.indicesDims = {3};
    config4.updatesDims = {2, 3, 1000};
    config4.axis = 1;
    config4.dtype = ge::DT_FLOAT;
    EXPECT_EQ(RunTiling(config4, environment4), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_dma_paths)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 10, 1200000};
    config1.indicesDims = {50};
    config1.updatesDims = {1, 50, 1200000};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT32;
    config1.npuArch = "9201";
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 10, 200000};
    config2.indicesDims = {50};
    config2.updatesDims = {1, 50, 200000};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT64;
    config2.npuArch = "9202";
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {1, 10, 100000};
    config3.indicesDims = {50};
    config3.updatesDims = {1, 50, 100000};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT;
    config3.indicesDtype = ge::DT_INT32;
    config3.npuArch = "9201";
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);

    TilingEnvironment environment4;
    CaseConfig config4;
    config4.varDims = {100, 10, 100};
    config4.indicesDims = {50};
    config4.updatesDims = {100, 50, 100};
    config4.axis = 1;
    config4.dtype = ge::DT_FLOAT;
    config4.indicesDtype = ge::DT_INT32;
    config4.npuArch = "9201";
    EXPECT_EQ(RunTiling(config4, environment4), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_deterministic_split_pre_and_after)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {100, 10, 2};
    config1.indicesDims = {50};
    config1.updatesDims = {100, 50, 2};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT32;
    config1.deterministic = 1;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {20000, 10, 15000};
    config2.indicesDims = {1};
    config2.updatesDims = {20000, 1, 15000};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT32;
    config2.deterministic = 1;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {1, 10, 2000000};
    config3.indicesDims = {4};
    config3.updatesDims = {1, 4, 2000000};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT;
    config3.indicesDtype = ge::DT_INT32;
    config3.deterministic = 1;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);

    TilingEnvironment environment4;
    CaseConfig config4;
    config4.varDims = {1, 10, 1000};
    config4.indicesDims = {4};
    config4.updatesDims = {1, 4, 1000};
    config4.axis = 1;
    config4.dtype = ge::DT_FLOAT;
    config4.indicesDtype = ge::DT_INT32;
    config4.deterministic = 1;
    EXPECT_EQ(RunTiling(config4, environment4), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceIndexAddCoverageTiling, test_deterministic_split_indices_and_dtypes)
{
    TilingEnvironment environment1;
    CaseConfig config1;
    config1.varDims = {1, 1000, 1};
    config1.indicesDims = {64};
    config1.updatesDims = {1, 64, 1};
    config1.axis = 1;
    config1.dtype = ge::DT_FLOAT;
    config1.indicesDtype = ge::DT_INT64;
    config1.deterministic = 1;
    EXPECT_EQ(RunTiling(config1, environment1), ge::GRAPH_SUCCESS);

    TilingEnvironment environment2;
    CaseConfig config2;
    config2.varDims = {1, 100000, 1};
    config2.indicesDims = {200000};
    config2.updatesDims = {1, 200000, 1};
    config2.axis = 1;
    config2.dtype = ge::DT_FLOAT;
    config2.indicesDtype = ge::DT_INT64;
    config2.deterministic = 1;
    EXPECT_EQ(RunTiling(config2, environment2), ge::GRAPH_SUCCESS);

    TilingEnvironment environment3;
    CaseConfig config3;
    config3.varDims = {2, 4, 8};
    config3.indicesDims = {3};
    config3.updatesDims = {2, 3, 8};
    config3.axis = 1;
    config3.dtype = ge::DT_FLOAT16;
    config3.indicesDtype = ge::DT_INT32;
    config3.deterministic = 1;
    EXPECT_EQ(RunTiling(config3, environment3), ge::GRAPH_SUCCESS);

    TilingEnvironment environment4;
    CaseConfig config4 = config3;
    config4.dtype = ge::DT_BF16;
    EXPECT_EQ(RunTiling(config4, environment4), ge::GRAPH_SUCCESS);
}
