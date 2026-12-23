/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_elements_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include "../../../../common/scatter_elements_v2_amax_policy.h"
#include <vector>
#include <thread>
#include <utility>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "log/log.h"
#include "graph/graph.h"
#include "kernel_run_context_facker.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch22/scatter_elements_v2_tiling.h"

using namespace std;
using namespace ge;

class ScatterElementsV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterElementsV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterElementsV2Tiling TearDown" << std::endl; }
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int32_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

template <typename T>
static string to_string(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

struct Arch22TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    uint64_t includeSelf = 0;
    uint64_t mode = 0;
    uint64_t realDim = 0;
    uint64_t xDim0 = 0;
    uint64_t xDim1 = 0;
    uint32_t scheduleMode = 0;
};

enum class Arch22Workspace { Ready, Missing, Empty };

static Arch22TilingResult ExecuteArch22DeterministicCase(ge::DataType inputDtype, ge::DataType indicesDtype,
                                                         ge::DataType updatesDtype, gert::StorageShape& inputShape,
                                                         gert::StorageShape& indicesShape,
                                                         gert::StorageShape& updatesShape, int64_t axis,
                                                         const std::string& reduction, int32_t deterministic,
                                                         Arch22Workspace workspaceState = Arch22Workspace::Ready,
                                                         bool includeSelf = true, bool omitAttrs = false)
{
    std::string op_type("ScatterElementsV2");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::ScatterElementsV2CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    EXPECT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(workspaceState == Arch22Workspace::Empty ? 0 :
                                                                                                                  4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto outputShape = inputShape;

    gert::TilingContextFaker contextFaker;
    contextFaker.NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&inputShape, &indicesShape, &updatesShape})
        .OutputShapes({&outputShape})
        .CompileInfo(&compile_info)
        .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic));
    if (!omitAttrs) {
        contextFaker.NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                                {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)},
                                {"include_self", Ops::NN::AnyValue::CreateFrom<bool>(includeSelf)}});
    }
    auto holder = contextFaker.PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(workspaceState == Arch22Workspace::Missing ? nullptr : ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    Arch22TilingResult result;
    result.status = tiling_func(tiling_context);
    result.tilingKey = tiling_context->GetTilingKey();
    result.blockDim = tiling_context->GetBlockDim();
    result.scheduleMode = tiling_context->GetScheduleMode();
    auto* raw_tiling = tiling_context->GetRawTilingData();
    if (result.status == ge::GRAPH_SUCCESS && raw_tiling != nullptr && raw_tiling->GetData() != nullptr) {
        optiling::ScatterElementsV2TilingData tiling_data(raw_tiling->GetData());
        result.includeSelf = tiling_data.get_includeSelf();
        result.mode = tiling_data.get_mode();
        result.realDim = tiling_data.get_realDim();
        result.xDim0 = tiling_data.get_xDim0();
        result.xDim1 = tiling_data.get_xDim1();
    }
    return result;
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_float32)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{4096, 5933}, {4096, 5933}};
    gert::StorageShape indic_shape = {{4096, 5933}, {4096, 5933}};
    gert::StorageShape src_shape = {{4096, 5933}, {4096, 5933}};
    gert::StorageShape output_shape = {{4096, 5933}, {4096, 5933}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 120);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_float32_few)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{10, 5933}, {10, 5933}};
    gert::StorageShape indic_shape = {{10, 5933}, {10, 5933}};
    gert::StorageShape src_shape = {{10, 5933}, {10, 5933}};
    gert::StorageShape output_shape = {{10, 5933}, {10, 5933}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 120);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_float16)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{4096, 20000}, {4096, 20000}};
    gert::StorageShape indic_shape = {{4096, 2000}, {4096, 2000}};
    gert::StorageShape src_shape = {{4096, 2000}, {4096, 2000}};
    gert::StorageShape output_shape = {{4096, 20000}, {4096, 20000}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 210);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_bfloat16)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 620);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_mul_error)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mul")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 120);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_min)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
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
    optiling::ScatterElementsV2CompileInfo compile_info;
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("min")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 120);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_max)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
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
    optiling::ScatterElementsV2CompileInfo compile_info;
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("max")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 210);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_mean)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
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
    optiling::ScatterElementsV2CompileInfo compile_info;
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 620);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_none_deterministic_multi_core)
{
    gert::StorageShape input_shape = {{4096, 20000}, {4096, 20000}};
    gert::StorageShape indic_shape = {{4096, 2000}, {4096, 2000}};
    gert::StorageShape src_shape = {{4096, 2000}, {4096, 2000}};

    auto normalResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, input_shape,
                                                       indic_shape, src_shape, -1, "none", 0);
    EXPECT_EQ(normalResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(normalResult.tilingKey, 210);
    EXPECT_GT(normalResult.blockDim, 1U);

    auto deterministicResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, input_shape,
                                                              indic_shape, src_shape, -1, "none", 1);
    EXPECT_EQ(deterministicResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey, 210);
    EXPECT_EQ(deterministicResult.blockDim, normalResult.blockDim);
    EXPECT_GT(deterministicResult.blockDim, 1U);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_add_deterministic_multi_core)
{
    gert::StorageShape input_shape = {{4096, 5933}, {4096, 5933}};
    gert::StorageShape indic_shape = {{4096, 5933}, {4096, 5933}};
    gert::StorageShape src_shape = {{4096, 5933}, {4096, 5933}};

    auto normalResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                       indic_shape, src_shape, -1, "add", 0);
    EXPECT_EQ(normalResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(normalResult.tilingKey, 120);
    EXPECT_GT(normalResult.blockDim, 1U);

    auto deterministicResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                              indic_shape, src_shape, -1, "add", 1);
    EXPECT_EQ(deterministicResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey, 120);
    EXPECT_EQ(deterministicResult.blockDim, normalResult.blockDim);
    EXPECT_GT(deterministicResult.blockDim, 1U);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_mul_deterministic_single_core)
{
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};

    auto normalResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                       indic_shape, src_shape, -1, "mul", 0);
    EXPECT_EQ(normalResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(normalResult.tilingKey, 120);
    EXPECT_GT(normalResult.blockDim, 1U);

    auto deterministicResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                              indic_shape, src_shape, -1, "mul", 1);
    EXPECT_EQ(deterministicResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey, 120);
    EXPECT_EQ(deterministicResult.blockDim, 1U);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_mean_deterministic_single_core)
{
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 18192}, {4096, 18192}};
    gert::StorageShape src_shape = {{4096, 18192}, {4096, 18192}};

    auto normalResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                       indic_shape, src_shape, -1, "mean", 0);
    EXPECT_EQ(normalResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(normalResult.tilingKey, 120);
    EXPECT_GT(normalResult.blockDim, 1U);

    auto deterministicResult = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape,
                                                              indic_shape, src_shape, -1, "mean", 1);
    EXPECT_EQ(deterministicResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey, 120);
    EXPECT_EQ(deterministicResult.blockDim, 1U);
}

TEST_F(ScatterElementsV2Tiling, test_scatter_elements_v2_other_error)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_shape = {{6144, 18192}, {6144, 18192}};
    gert::StorageShape indic_shape = {{4096, 3192}, {4096, 3192}};
    gert::StorageShape src_shape = {{4096, 3192}, {4096, 3192}};
    gert::StorageShape output_shape = {{6144, 18192}, {6144, 18192}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape, &indic_shape, &src_shape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("other")}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_NE(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(ScatterElementsV2Tiling, MaxResourcePlan)
{
    for (uint64_t bytes : {2U, 4U}) {
        for (uint64_t n : {3U, 63U, 64U, 1888U, 65536U}) {
            for (uint64_t c : {1U, 8U, 33U, 64U, 256U, 4097U}) {
                for (bool compact : {false, true}) {
                    const auto plan = ScatterElementsV2Amax::Select(n, 4096, c, bytes, compact, 40, 196608);
                    ASSERT_TRUE(plan.valid);
                    EXPECT_LE(plan.ubBytes + ScatterElementsV2Amax::kRuntimeUbBytes, 196608U);
                    EXPECT_GT(plan.chunk, 0U);
                    EXPECT_GT(plan.cores, 0U);
                    EXPECT_LE(plan.cores, 40U);
                    if (plan.layout == ScatterElementsV2Amax::Layout::Rows) {
                        EXPECT_TRUE(compact);
                    }
                }
            }
        }
    }
    EXPECT_FALSE(ScatterElementsV2Amax::Select(3, 7, 8, 4, true, 0, 196608).valid);
    EXPECT_FALSE(ScatterElementsV2Amax::Select(3, 7, 8, 4, true, 40, 8192).valid);
}

TEST_F(ScatterElementsV2Tiling, MaxLayoutsDeterministic)
{
    struct MaxCase {
        int64_t n, e, c;
        bool compact;
        uint64_t key;
    };
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (const auto& shape : {MaxCase{1888, 4864, 256, true, 3100}, MaxCase{7, 4097, 32, false, 2100},
                                  MaxCase{7, 131, 32, false, 2100}, MaxCase{3, 67, 33, false, 1100}}) {
            gert::StorageShape input({shape.n, shape.c}, {shape.n, shape.c});
            gert::StorageShape index = shape.compact ? gert::StorageShape({shape.e}, {shape.e}) :
                                                       gert::StorageShape({shape.e, shape.c}, {shape.e, shape.c});
            gert::StorageShape updates({shape.e, shape.c}, {shape.e, shape.c});
            for (bool includeSelf : {false, true}) {
                SCOPED_TRACE(includeSelf);
                const auto normal = ExecuteArch22DeterministicCase(dtype, ge::DT_INT64, dtype, input, index, updates, 0,
                                                                   "max", 0, Arch22Workspace::Ready, includeSelf);
                const auto deterministic = ExecuteArch22DeterministicCase(dtype, ge::DT_INT64, dtype, input, index,
                                                                          updates, 0, "max", 1, Arch22Workspace::Ready,
                                                                          includeSelf);
                EXPECT_EQ(normal.status, ge::GRAPH_SUCCESS);
                EXPECT_EQ(deterministic.status, ge::GRAPH_SUCCESS);
                const uint64_t key = shape.key + (dtype == ge::DT_FLOAT ? 0 : (dtype == ge::DT_FLOAT16 ? 100 : 200));
                EXPECT_EQ(normal.tilingKey, key);
                EXPECT_EQ(deterministic.tilingKey, key);
                EXPECT_EQ(normal.blockDim, deterministic.blockDim);
                if (shape.key == 2100) {
                    EXPECT_GT(deterministic.blockDim, 1U);
                }
            }
        }
    }
}

TEST_F(ScatterElementsV2Tiling, MaxElementCountLimit)
{
    for (uint64_t bytes : {2U, 4U}) {
        EXPECT_TRUE(ScatterElementsV2Amax::Select(65535, 1, 65537, bytes, false, 48, 196608).valid);
        EXPECT_FALSE(ScatterElementsV2Amax::Select(65536, 1, 65536, bytes, false, 48, 196608).valid);
        EXPECT_FALSE(ScatterElementsV2Amax::Select(1, 65536, 65536, bytes, false, 48, 196608).valid);
        EXPECT_FALSE(ScatterElementsV2Amax::Select(1ULL << 32, 1, 1, bytes, false, 48, 196608).valid);
    }
    gert::StorageShape input({65536, 65536}, {65536, 65536});
    gert::StorageShape index({1, 65536}, {1, 65536});
    gert::StorageShape updates({1, 65536}, {1, 65536});
    const auto r = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input, index, updates, 0,
                                                  "max", 0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, MaxWorkspaceUnavailable)
{
    gert::StorageShape input({7, 32}, {7, 32});
    gert::StorageShape index({67, 32}, {67, 32});
    gert::StorageShape updates({67, 32}, {67, 32});
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto state : {Arch22Workspace::Missing, Arch22Workspace::Empty}) {
            const auto r = ExecuteArch22DeterministicCase(dtype, ge::DT_INT64, dtype, input, index, updates, 0, "max",
                                                          0, state);
            EXPECT_EQ(r.status, ge::GRAPH_FAILED);
        }
    }
}

TEST_F(ScatterElementsV2Tiling, arch22_bool_broadcast_uses_existing_keys_for_wide_suffix)
{
    gert::StorageShape self = {{64, 262144}, {64, 262144}};
    gert::StorageShape index = {{32, 262144}, {32, 262144}};
    for (auto indexType : {ge::DT_INT32, ge::DT_INT64}) {
        auto result = ExecuteArch22DeterministicCase(ge::DT_BOOL, indexType, ge::DT_BOOL, self, index, index, 0, "none",
                                                     0);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, indexType == ge::DT_INT32 ? 410U : 420U);
    }

    gert::StorageShape partialIndex = {{32, 131072}, {32, 131072}};
    auto partial = ExecuteArch22DeterministicCase(ge::DT_BOOL, ge::DT_INT64, ge::DT_BOOL, self, partialIndex,
                                                  partialIndex, 0, "none", 0);
    EXPECT_FALSE(partial.status == ge::GRAPH_SUCCESS && partial.tilingKey == 420U);
}

TEST_F(ScatterElementsV2Tiling, optional_attrs_default_to_op_def)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48, "socVersion": "Ascend310P"}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend310P"}, {"NpuArch", "2002"}};

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::ScatterElementsV2CompileInfo compile_info;
    // tilingParseFunc simulate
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto run_310p_case = [&](const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs,
                             gert::StorageShape shape) -> std::pair<ge::graphStatus, uint64_t> {
        auto indices_shape = shape;
        auto updates_shape = shape;
        auto output_shape = shape;
        auto param = gert::TilingData::CreateCap(4096);
        EXPECT_NE(param, nullptr);
        if (param == nullptr) {
            return std::make_pair(ge::GRAPH_FAILED, uint64_t{0});
        }
        auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
        auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
        auto holder = gert::TilingContextFaker()
                          .NodeIoNum(3, 1)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&shape, &indices_shape, &updates_shape})
                          .OutputShapes({&output_shape})
                          .CompileInfo(&compile_info)
                          .NodeAttrs(attrs)
                          .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(param.get())
                          .Workspace(ws_size)
                          .Build();
        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        EXPECT_NE(tiling_context, nullptr);
        if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
            return std::make_pair(ge::GRAPH_FAILED, uint64_t{0});
        }
        tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

        const auto status = tiling_func(tiling_context);
        uint64_t computeMode = 0;
        if (status == ge::GRAPH_SUCCESS) {
            auto* raw_tiling = tiling_context->GetRawTilingData();
            EXPECT_NE(raw_tiling, nullptr);
            if (raw_tiling != nullptr) {
                optiling::ScatterElementsV2TilingData tiling_data(raw_tiling->GetData());
                computeMode = tiling_data.get_computeMode();
            }
        }
        return std::make_pair(status, computeMode);
    };

    gert::StorageShape default_shape = {{8}, {8}};
    // 缺省属性：reduction 应回退 none，computeMode=0。
    auto default_result = run_310p_case({}, default_shape);
    EXPECT_EQ(default_result.first, ge::GRAPH_SUCCESS);
    EXPECT_EQ(default_result.second, 0U);

    // 显式 reduction=add：computeMode=1，确保测试能区分默认 none 与显式 add。
    auto add_result = run_310p_case({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                     {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("add")}},
                                    default_shape);
    EXPECT_EQ(add_result.first, ge::GRAPH_SUCCESS);
    EXPECT_EQ(add_result.second, 1U);

    // 缺省 axis 应回退为 0：2D 输入仅支持末轴，缺省 axis=0 会失败，显式 axis=1 成功。
    gert::StorageShape two_dim_shape = {{2, 4}, {2, 4}};
    auto default_axis_result = run_310p_case({}, two_dim_shape);
    EXPECT_EQ(default_axis_result.first, ge::GRAPH_FAILED);
    auto explicit_axis_result = run_310p_case({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}}, two_dim_shape);
    EXPECT_EQ(explicit_axis_result.first, ge::GRAPH_SUCCESS);
    EXPECT_EQ(explicit_axis_result.second, 0U);
}

TEST_F(ScatterElementsV2Tiling, optional_attrs_default_to_op_def_arch22)
{
    // 910B 通用路径缺省属性：axis=0 / reduction="none" / include_self=true。
    gert::StorageShape input_shape = {{8}, {8}};
    gert::StorageShape indic_shape = {{8}, {8}};
    gert::StorageShape src_shape = {{8}, {8}};
    auto regular = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, input_shape, indic_shape,
                                                  src_shape, 0, "none", 0, Arch22Workspace::Ready, true, true);
    ASSERT_EQ(regular.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(regular.mode, 1U);
    EXPECT_EQ(regular.includeSelf, 1U);

    // 缺省 axis=0 在通用路径生效：2D 大首维输入绕过 cache-op 后，缺省 axis=0 失败，显式 axis=1 成功。
    gert::StorageShape axis_input_shape = {{40001, 4}, {40001, 4}};
    auto default_axis = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, axis_input_shape,
                                                       axis_input_shape, axis_input_shape, 0, "none", 0,
                                                       Arch22Workspace::Ready, true, true);
    EXPECT_EQ(default_axis.status, ge::GRAPH_FAILED);
    auto explicit_axis = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, axis_input_shape,
                                                        axis_input_shape, axis_input_shape, 1, "none", 0);
    ASSERT_EQ(explicit_axis.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(explicit_axis.includeSelf, 1U);
    EXPECT_EQ(explicit_axis.mode, 1U);

    // 910B cache-op 路径缺省属性：应同样回退默认值并走 cache-op 调度。
    gert::StorageShape cache_input_shape = {{2, 4}, {2, 4}};
    gert::StorageShape cache_indic_shape = {{2, 4}, {2, 4}};
    gert::StorageShape cache_src_shape = {{2, 4}, {2, 4}};
    auto cache = ExecuteArch22DeterministicCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, cache_input_shape,
                                                cache_indic_shape, cache_src_shape, 0, "none", 0,
                                                Arch22Workspace::Ready, true, true);
    ASSERT_EQ(cache.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(cache.mode, 1U);
    EXPECT_EQ(cache.includeSelf, 1U);
    EXPECT_EQ(cache.realDim, 1U);
    EXPECT_EQ(cache.xDim0, 2U);
    EXPECT_EQ(cache.xDim1, 4U);
    EXPECT_EQ(cache.tilingKey, 120U);
    EXPECT_EQ(cache.scheduleMode, 1U);
}
