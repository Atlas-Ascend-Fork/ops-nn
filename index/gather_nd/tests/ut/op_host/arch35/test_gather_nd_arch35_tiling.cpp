/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_nd_simt_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <vector>

#include "log/log.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/gather_nd_tiling.h"
#include "../../../../op_host/arch35/gather_nd_tiling_arch35.h"

class AscendGatherNdTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendGatherNdTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendGatherNdTest TearDown" << std::endl; }
};

TEST_F(AscendGatherNdTest, test_tiling_1)
{
    string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 48,
                                            "version": "Ascend950"
                                        }
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1000, 1000, 1}, {1000, 1000, 1}};
    gert::StorageShape indices = {{1039, 2}, {1039, 2}};
    gert::StorageShape y = {{1039, 1}, {1039, 1}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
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
    ASSERT_EQ(tiling_key, 240);
}

TEST_F(AscendGatherNdTest, test_tiling_2)
{
    string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 48,
                                            "version": "Ascend910B"
                                        }
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1000, 1000, 1}, {1000, 1000, 1}};
    gert::StorageShape indices = {{1039, 2}, {1039, 2}};
    gert::StorageShape y = {{1039, 1}, {1039, 1}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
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
    ASSERT_EQ(tiling_key, 440);
}

// --------------

struct GatherNdParam {
    ge::DataType xDtype;
    ge::DataType indicesDtype;
    gert::StorageShape xShape;
    gert::StorageShape indicesShape;
    gert::StorageShape yShape;
    bool negativeIndexSupport;
};

static void ExecuteTestCase(const GatherNdParam& opsParamInfos, uint64_t expectTilingKey,
                            ge::graphStatus status = ge::GRAPH_SUCCESS, const std::string& npuArch = "",
                            const std::string& socVersion = "Ascend950",
                            const std::vector<uint64_t>* expectXShape = nullptr,
                            const std::vector<uint64_t>* expectStrideShape = nullptr)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version_infos = {{"Short_SoC_version", socVersion}};
    // GetCurNpuArch 读取 version res 中的 NpuArch 键，非空时用于模拟指定平台（如 960DT 取值 9201）
    if (!npuArch.empty()) {
        soc_version_infos["NpuArch"] = npuArch;
    }
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    // compile info
    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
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
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape xShape = opsParamInfos.xShape;
    gert::StorageShape indicesShape = opsParamInfos.indicesShape;
    gert::StorageShape yShape = opsParamInfos.yShape;

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &indicesShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, opsParamInfos.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, opsParamInfos.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, opsParamInfos.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"negative_index_support",
                                   Ops::NN::AnyValue::CreateFrom<bool>(opsParamInfos.negativeIndexSupport)}})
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
    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, expectTilingKey);
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    if (expectXShape != nullptr || expectStrideShape != nullptr) {
        // mix/flat路径均落盘GatherNdTilingData，校验2^31量级shape经tiling无损下发至kernel侧
        optiling::GatherNdTilingData tilingData(raw_tiling_data->GetData());
        if (expectXShape != nullptr) {
            const uint64_t* xShape = tilingData.get_xShape();
            for (size_t i = 0; i < expectXShape->size(); i++) {
                ASSERT_EQ(xShape[i], (*expectXShape)[i]);
            }
        }
        if (expectStrideShape != nullptr) {
            const uint64_t* strideShape = tilingData.get_strideShape();
            for (size_t i = 0; i < expectStrideShape->size(); i++) {
                ASSERT_EQ(strideShape[i], (*expectStrideShape)[i]);
            }
        }
    }
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_indices64_noneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 881;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_indices64_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 4, 2}, {8, 4, 2}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 2}, {4, 2}};
    uint64_t expectTilingKey = 10000000001231100033;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_indices32_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 4, 2}, {8, 4, 2}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 2}, {4, 2}};
    uint64_t expectTilingKey = 10000000001231100032;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B32_indices64_noneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 481;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B32_indices64_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 4, 1}, {8, 4, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 1}, {4, 1}};
    uint64_t expectTilingKey = 10000000001231100023;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_inddices32_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.xShape = {{8, 4, 1}, {8, 4, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{2, 2}, {2, 2}};
    opsParamInfos.yShape = {{2, 1}, {2, 1}};
    uint64_t expectTilingKey = 10000000001231100032;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B16_indices64_noneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    uint64_t expectTilingKey = 281;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B16_indices64_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{8, 4, 1}, {8, 4, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{2, 2}, {2, 2}};
    opsParamInfos.yShape = {{2, 1}, {2, 1}};
    uint64_t expectTilingKey = 10000000001231100013;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_indices64_noneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 4, 127}, {8, 4, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 181;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_indices64_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 4, 1}, {8, 4, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{2, 2}, {2, 2}};
    opsParamInfos.yShape = {{2, 1}, {2, 1}};
    uint64_t expectTilingKey = 10000000001231100003;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_indices32_noneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 4, 1}, {8, 4, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{2, 2}, {2, 2}};
    opsParamInfos.yShape = {{2, 1}, {2, 1}};
    uint64_t expectTilingKey = 10000000001231100002;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_inddices64_supportneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 881;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_inddices64_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100133;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B64_inddices32_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT64;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100132;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B32_inddices64_supportneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 481;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B32_inddices64_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100123;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B32_inddices32_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT32;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100122;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B16_inddices64_supportneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 281;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B16_inddices64_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100113;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B16_inddices32_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100112;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_indices64_supportneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{10000, 1700, 2}, {10000, 1700, 2}};
    opsParamInfos.yShape = {{10000, 1700, 127}, {10000, 1700, 127}};
    uint64_t expectTilingKey = 181;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_indices64_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100103;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_B8_inddices32_supportneg_size32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 4, 32}, {8, 4, 32}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{4, 2}, {4, 2}};
    opsParamInfos.yShape = {{4, 32}, {4, 32}};
    uint64_t expectTilingKey = 10000000001231100102;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_indices_zero)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{0, 1700, 2}, {0, 1700, 2}};
    opsParamInfos.yShape = {{0, 1700, 127}, {0, 1700, 127}};
    uint64_t expectTilingKey = 10000000000231110000;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_simd_inddices32_supportneg_size64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_INT8;
    opsParamInfos.xShape = {{8, 127, 127}, {8, 127, 127}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{128, 12, 1}, {128, 12, 1}};
    opsParamInfos.yShape = {{128, 12, 127, 127}, {128, 12, 127, 127}};
    uint64_t expectTilingKey = 3100;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_simd_all_load)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{64, 6, 49}, {64, 6, 49}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{10, 33, 24, 1}, {10, 33, 24, 1}};
    opsParamInfos.yShape = {{10, 33, 24, 6, 49}, {10, 33, 24, 6, 49}};
    uint64_t expectTilingKey = 3000;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

TEST_F(AscendGatherNdTest, GatherNd_tiling_ascendc_simd_all_load_vgather)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{64, 6, 41}, {64, 6, 41}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{10, 33, 24, 1}, {10, 33, 24, 1}};
    opsParamInfos.yShape = {{10, 33, 24, 6, 41}, {10, 33, 24, 6, 41}};
    uint64_t expectTilingKey = 4000;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// 960DT 命中 GatherDMA：尾轴字节 2048（[SIMD_THRES, DMA_THRES] 区间下边界）、indicesNum/gatherDimSize<=1
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend960dt_dma_indices32_noneg)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 1024}, {1024, 1024}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{40, 1}, {40, 1}};
    opsParamInfos.yShape = {{40, 1024}, {40, 1024}};
    uint64_t expectTilingKey = 50000000;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "9201", "Ascend960DT");
}

// 960DT 命中 GatherDMA 且支持负索引，tiling key 尾位为 1
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend960dt_dma_indices32_supportneg)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 1024}, {1024, 1024}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{40, 1}, {40, 1}};
    opsParamInfos.yShape = {{40, 1024}, {40, 1024}};
    uint64_t expectTilingKey = 50000001;
    opsParamInfos.negativeIndexSupport = true;
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "9201", "Ascend960DT");
}

// 960DT 尾轴字节超过 DMA_THRES(32K)，不命中 DMA 回落 SIMD
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend960dt_dma_over_thres_fallback_simd)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 20480}, {1024, 20480}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{40, 1}, {40, 1}};
    opsParamInfos.yShape = {{40, 20480}, {40, 20480}};
    uint64_t expectTilingKey = 11111111;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "9201", "Ascend960DT");
}

// 960DT 命中 GatherDMA 且 gatherDimSize*gatherSize*xDtypeSize 超过 INT32_MAX，indices 为 int32 时触发 cast，key 十位为
// 1
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend960dt_dma_indices32_cast)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{65536, 16384}, {65536, 16384}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{40, 1}, {40, 1}};
    opsParamInfos.yShape = {{40, 16384}, {40, 16384}};
    uint64_t expectTilingKey = 50000010;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "9201", "Ascend960DT");
}

// 相同 shape 在 950 上不使能 DMA，走 SIMD 路径，验证 arch 门控不影响 950 行为
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend950_dma_shape_fallback_simd)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 1024}, {1024, 1024}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{40, 1}, {40, 1}};
    opsParamInfos.yShape = {{40, 1024}, {40, 1024}};
    uint64_t expectTilingKey = 11111111;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// 960DT 尾轴字节 512 且 16 字节对齐，XDtypeImproveB128 将 x 提升至 16 字节，tiling key 中 xKey 为 B128
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend960dt_b128_improve)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 256}, {1024, 256}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{640, 1}, {640, 1}};
    opsParamInfos.yShape = {{640, 256}, {640, 256}};
    uint64_t expectTilingKey = 10000000001231100042;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "9201", "Ascend960DT");
}

// 相同 shape 在 950 上仅提升到 B64，tiling key 中 xKey 为 B64，验证 B128 仅在 960 生效
TEST_F(AscendGatherNdTest, GatherNd_tiling_ascend950_b128_shape_keep_b64)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1024, 256}, {1024, 256}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{640, 1}, {640, 1}};
    opsParamInfos.yShape = {{640, 256}, {640, 256}};
    uint64_t expectTilingKey = 10000000001231100032;
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// ---------------------------------------------------------------------------
// issue 12091：x 含 2^31 元素维度 + 多维索引（c > 1）时 MixKernel 路径 int32 截断。
// 修复口径：MixKernel 的 INDEX 位宽判定纳入 x 侧规模（任一维或总元素超过 INT32_MAX 强制
// INDEX_64 实例）；int32 索引无 INDEX_64 实例，回退 flat 路径（kernel 侧 int64 累加偏移）。
// ---------------------------------------------------------------------------

// bound_055 复刻：x=(1,1,1,1,1,1,1,2147483648) uint16、indices=(984,12,2,25,7,4,8) int64。
// 修复前 units 仅看 indicesNum/outputSize（均 < 2^31）错误选择 INDEX_32（key 280），
// kernel 侧 (int32_t)2^31 回绕为 INT32_MIN，越界判定恒真导致输出全 0；修复后强制 INDEX_64（key 281）。
TEST_F(AscendGatherNdTest, GatherNd_tiling_mix_indices64_x_dim_over_int32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_UINT16;
    opsParamInfos.xShape = {{1, 1, 1, 1, 1, 1, 1, 2147483648}, {1, 1, 1, 1, 1, 1, 1, 2147483648}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{984, 12, 2, 25, 7, 4, 8}, {984, 12, 2, 25, 7, 4, 8}};
    opsParamInfos.yShape = {{984, 12, 2, 25, 7, 4}, {984, 12, 2, 25, 7, 4}};
    uint64_t expectTilingKey = 281; // MIX_KERNEL_X_B16_INDICES_64_INDEX_64
    opsParamInfos.negativeIndexSupport = false;
    const std::vector<uint64_t> expectXShape = {1, 1, 1, 1, 1, 1, 1, 2147483648};
    const std::vector<uint64_t> expectStrideShape = {2147483648, 2147483648, 2147483648, 2147483648,
                                                     2147483648, 2147483648, 2147483648, 1};
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "", "Ascend950", &expectXShape,
                    &expectStrideShape);
}

// bound_053 复刻：x=(1,1,1,1,2147483648) uint32、indices=(8,916,5) int32。
// int32 索引的 MixKernel 无 INDEX_64 实例，x 侧超 INT32_MAX 时回退 flat 路径
// （flat 模板 inputShape 为 uint32 可无损存 2^31，kernel 侧偏移 int64 累加）。
TEST_F(AscendGatherNdTest, GatherNd_tiling_mix_indices32_x_dim_over_int32_fallback_flat)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_UINT32;
    opsParamInfos.xShape = {{1, 1, 1, 1, 2147483648}, {1, 1, 1, 1, 2147483648}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{8, 916, 5}, {8, 916, 5}};
    opsParamInfos.yShape = {{8, 916}, {8, 916}};
    uint64_t expectTilingKey = 10000000001231100022; // SIMT_NOSUPPORT_NEGATIVE_X_B32_INDICES_32_INDEX_32
    opsParamInfos.negativeIndexSupport = false;
    const std::vector<uint64_t> expectXShape = {1, 1, 1, 1, 2147483648, 1, 1, 1};
    ExecuteTestCase(opsParamInfos, expectTilingKey, ge::GRAPH_SUCCESS, "", "Ascend950", &expectXShape);
}

// 回归：int64 索引 + x 侧各维及总元素均未超 INT32_MAX，MixKernel 仍选 INDEX_32（key 280），行为不变
TEST_F(AscendGatherNdTest, GatherNd_tiling_mix_indices64_x_side_small)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{1000, 1000, 1}, {1000, 1000, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{1039, 2}, {1039, 2}};
    opsParamInfos.yShape = {{1039, 1}, {1039, 1}};
    uint64_t expectTilingKey = 280; // MIX_KERNEL_X_B16_INDICES_64_INDEX_32
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// x 各维均未超 INT32_MAX 但前缀维乘积（总元素 65536*32768=2^31）超 INT32_MAX：
// 聚合偏移无法用 int32 表示，MixKernel 强制 INDEX_64（覆盖修复建议中"x 前缀维乘积"条件）
TEST_F(AscendGatherNdTest, GatherNd_tiling_mix_indices64_x_total_over_int32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{65536, 32768, 1}, {65536, 32768, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{1039, 2}, {1039, 2}};
    opsParamInfos.yShape = {{1039, 1}, {1039, 1}};
    uint64_t expectTilingKey = 281; // MIX_KERNEL_X_B16_INDICES_64_INDEX_64
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// int32 索引 + x 总元素超 INT32_MAX：同样回退 flat 路径（flat key，xKey=B16）
TEST_F(AscendGatherNdTest, GatherNd_tiling_mix_indices32_x_total_over_int32_fallback_flat)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{65536, 32768, 1}, {65536, 32768, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT32;
    opsParamInfos.indicesShape = {{1039, 2}, {1039, 2}};
    opsParamInfos.yShape = {{1039, 1}, {1039, 1}};
    uint64_t expectTilingKey = 10000000001231100012; // SIMT_NOSUPPORT_NEGATIVE_X_B16_INDICES_32_INDEX_32
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

// flat 路径 x 任一维超过 UINT32_MAX：选择 INDEX_64 实例，避免 (uint32)inputShape 截断
// （x 尾轴取 1，规避 XDtypeImprove 提升改变 xKey）
TEST_F(AscendGatherNdTest, GatherNd_tiling_flat_x_dim_over_uint32)
{
    GatherNdParam opsParamInfos;
    opsParamInfos.xDtype = ge::DT_FLOAT16;
    opsParamInfos.xShape = {{4294967296, 1}, {4294967296, 1}};
    opsParamInfos.indicesDtype = ge::DT_INT64;
    opsParamInfos.indicesShape = {{1024, 1}, {1024, 1}};
    opsParamInfos.yShape = {{1024, 1}, {1024, 1}};
    uint64_t expectTilingKey = 10000000001231101013; // SIMT_NOSUPPORT_NEGATIVE_X_B16_INDICES_64_INDEX_64
    opsParamInfos.negativeIndexSupport = false;
    ExecuteTestCase(opsParamInfos, expectTilingKey);
}

using namespace ge;

static void runCase(gert::StorageShape x, gert::StorageShape indices, gert::StorageShape y)
{
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};
    std::string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    std::string op_type("GatherNd");

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::GatherNdCompileInfo compile_info;
    compile_info.ub_size = 262144;
    compile_info.core_num = 32;
    compile_info.l1_size = 2097152;
    compile_info.indices_dsize = 4;
    compile_info.params_dsize = 2;
    compile_info.is_tik = true;

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd")->tiling_parse;
    auto gen_simplifiedkey_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd")->gen_simplifiedkey;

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

    // // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .NodeAttrs({{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_0)
{
    gert::StorageShape x = {{87552}, {87552}};
    gert::StorageShape indices = {{174, 1}, {174, 1}};
    gert::StorageShape y = {{174}, {174}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_1)
{
    gert::StorageShape x = {{5, 10, 13, 31}, {5, 10, 13, 31}};
    gert::StorageShape indices = {{2, 4}, {2, 4}};
    gert::StorageShape y = {{2}, {2}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_2)
{
    gert::StorageShape x = {{7, 6, 81, 6, 32}, {7, 6, 81, 6, 32}};
    gert::StorageShape indices = {{2, 6, 3}, {2, 6, 3}};
    gert::StorageShape y = {{2, 6, 6, 32}, {2, 6, 6, 32}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_3)
{
    gert::StorageShape x = {{81, 6, 32}, {81, 6, 32}};
    gert::StorageShape indices = {{1}, {1}};
    gert::StorageShape y = {{6, 32}, {6, 32}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_4)
{
    gert::StorageShape x = {{81, 600, 310}, {81, 600, 310}};
    gert::StorageShape indices = {{1}, {1}};
    gert::StorageShape y = {{600, 310}, {600, 310}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_5)
{
    gert::StorageShape x = {{800, 600, 320}, {800, 600, 320}};
    gert::StorageShape indices = {{4, 2}, {4, 2}};
    gert::StorageShape y = {{4, 320}, {4, 320}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_6)
{
    gert::StorageShape x = {{800, 611, 1111}, {800, 611, 1111}};
    gert::StorageShape indices = {{2, 2}, {2, 2}};
    gert::StorageShape y = {{2, 1111}, {2, 1111}};

    runCase(x, indices, y);
}

TEST_F(AscendGatherNdTest, gather_nd_tiling_7)
{
    gert::StorageShape x = {{800, 611, 1111}, {800, 611, 1111}};
    gert::StorageShape indices = {{2, 0}, {2, 0}};
    gert::StorageShape y = {{2, 0}, {2, 0}};

    runCase(x, indices, y);
}

// ---------------------------------------------------------------------------
// 错误码负向UT：覆盖平台资源异常的内部首报及 MixKernel 容量校验。
// 断言口径：公开返回值 GRAPH_FAILED + ErrorManager 正式首报（GetRawErrorMessages）
//          + 消息关键内容 + 同一路径首错唯一（仅 1 条上报）。
// ---------------------------------------------------------------------------
static std::vector<error_message::ErrorItem> PopRawErrorMessages()
{
    return ErrorManager::GetInstance().GetRawErrorMessages();
}

static void ClearRawErrorMessages() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

static void DumpRawErrorMessages(const std::vector<error_message::ErrorItem>& items)
{
    for (const auto& item : items) {
        std::cout << "[ut-dump] error_id=" << item.error_id << " message=" << item.error_message << std::endl;
    }
}

// TilingParse 平台 AIV 核数为 0：EZ9999。
TEST_F(AscendGatherNdTest, test_tiling_parse_core_num_zero)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    char compile_json[] = "{}";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("positive platform AIV core count, but got 0"), string::npos);
}

// TilingParse 平台 UB 大小为 0：EZ9999。
TEST_F(AscendGatherNdTest, test_tiling_parse_ub_size_zero)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    char compile_json[] = "{}";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_json), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("positive platform UB size, but got 0 bytes"), string::npos);
}

// MixKernel 单缓冲区可用 UB 放不下一组数据及其索引：EZ9999（DoMixKernelOpTiling）。
// 路由条件：rank(=2)>1、indicesNum(=1039)>=640、gatherSize*xDtypeSize(=2) <= SIMD_THRES(2048)、
//          UB_SIZE=34816 -> ubSize_=2048 -> availableSingleBuf=(2048-2048)/2=0 -> singleUbProNum=0
TEST_F(AscendGatherNdTest, test_tiling_mix_single_ub_pro_num_zero)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 34816, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48, "version": "Ascend950"}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::GatherNdCompileInfo compile_info;

    std::string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1000, 1000, 1}, {1000, 1000, 1}};
    gert::StorageShape indices = {{1039, 2}, {1039, 2}};
    gert::StorageShape y = {{1039, 1}, {1039, 1}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ClearRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_EQ(errs[0].error_id, "EZ9999");
    EXPECT_NE(errs[0].error_message.find("available UB size per mixed-kernel buffer is 0 bytes"), string::npos);
    EXPECT_NE(errs[0].error_message.find("need 10 bytes"), string::npos);

    aicore_spec["ub_size"] = "34832";
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ClearRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    errs = PopRawErrorMessages();
    ASSERT_EQ(errs.size(), 1U);
    EXPECT_EQ(errs[0].error_id, "EZ0027");
    EXPECT_NE(errs[0].error_message.find("require 10 bytes"), string::npos);
    EXPECT_NE(errs[0].error_message.find("holds 8 bytes"), string::npos);
}
