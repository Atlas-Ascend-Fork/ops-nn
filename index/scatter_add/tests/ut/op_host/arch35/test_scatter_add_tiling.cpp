/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_scatter_add_tiling.cpp
 * \brief the ut of scatter_add_tiling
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
#include "../../../../op_host/arch35/scatter_add_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class ScatterAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterAddTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterAddTiling TearDown" << std::endl; }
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

struct ScatterAddOpsParamInfos {
    ge::DataType indiceDtype;
    ge::DataType varDtype;
    gert::StorageShape indiceShape;
    gert::StorageShape updateShape;
    gert::StorageShape varShape;
    ge::DataType updatesDtype = ge::DT_UNDEFINED;
};

static void ExecuteTestCase(const ScatterAddOpsParamInfos& scatterAddOpsParamInfos, int32_t deterministic,
                            ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // compile info
    optiling::ScatterAddCompileInfo compileInfo;
    compileInfo.core_num = 64;
    compileInfo.ub_size = 253952;

    std::string opType("ScatterAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    gert::StorageShape indiceShape = scatterAddOpsParamInfos.indiceShape;
    gert::StorageShape updateShape = scatterAddOpsParamInfos.updateShape;
    gert::StorageShape varShape = scatterAddOpsParamInfos.varShape;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indiceShape, &updateShape})
                      .OutputShapes({&varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, scatterAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scatterAddOpsParamInfos.indiceDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2,
                                   scatterAddOpsParamInfos.updatesDtype == ge::DT_UNDEFINED ?
                                       scatterAddOpsParamInfos.varDtype :
                                       scatterAddOpsParamInfos.updatesDtype,
                                   ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, scatterAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto infos = tilingContext->GetPlatformInfo();
    ASSERT_NE(infos, nullptr);
    infos->SetPlatformRes("SoCInfo", socInfos);
    infos->SetPlatformRes("AICoreSpec", aicoreSpec);
    infos->SetCoreNumByCoreType("AICore");
    infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), status);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varUint8_indiceInt32_simd_notSupportAtomicAdd)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT32;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    scatterAddOpsParamInfos.updateShape = {{65, 133, 1, 130}, {65, 133, 1, 130}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 130}, {191, 1, 130}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varUint8_indiceInt64_simd_notSupportAtomicAdd)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT64;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    scatterAddOpsParamInfos.updateShape = {{65, 133, 1, 130}, {65, 133, 1, 130}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 130}, {191, 1, 130}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varUint8_indiceInt64_simd_exceed_ubBoundary)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT64;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{6}, {6}};
    scatterAddOpsParamInfos.updateShape = {{6, 3, 3, 3, 3, 3, 3, 137}, {6, 3, 3, 3, 3, 3, 3, 137}};
    scatterAddOpsParamInfos.varShape = {{3, 3, 3, 3, 3, 3, 3, 137}, {3, 3, 3, 3, 3, 3, 3, 137}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varUint8_indiceInt32_simt_notSupportAtomicAdd)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT32;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    scatterAddOpsParamInfos.updateShape = {{}, {}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 2}, {191, 1, 2}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varUint8_indiceInt64_simt_notSupportAtomicAdd)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT64;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    scatterAddOpsParamInfos.updateShape = {{}, {}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 2}, {191, 1, 2}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_varFp32_indiceInt32_deterministic)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT32;
    scatterAddOpsParamInfos.varDtype = ge::DT_FLOAT;
    scatterAddOpsParamInfos.indiceShape = {{19, 31}, {19, 31}};
    scatterAddOpsParamInfos.updateShape = {{19, 31, 2, 9}, {19, 31, 2, 9}};
    scatterAddOpsParamInfos.varShape = {{129, 2, 9}, {129, 2, 9}};

    ExecuteTestCase(scatterAddOpsParamInfos, 1);
}

// updates维度数不满足"indicesDimNum + varDimNum - 1"约束，触发CheckUpdatesShape上报与外层透传日志
TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_updates_dimnum_invalid_failed)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT32;
    scatterAddOpsParamInfos.varDtype = ge::DT_UINT8;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    // updates应为4维(2+3-1)，构造5维触发形状约束检查
    scatterAddOpsParamInfos.updateShape = {{65, 133, 1, 130, 2}, {65, 133, 1, 130, 2}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 130}, {191, 1, 130}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0, ge::GRAPH_FAILED);
}

// var使用白名单外dtype(DT_DOUBLE)，触发CheckInputDtype上报与外层透传日志
TEST_F(ScatterAddTiling, ScatterAdd_tiling_ascendc_var_dtype_invalid_failed)
{
    ScatterAddOpsParamInfos scatterAddOpsParamInfos;
    scatterAddOpsParamInfos.indiceDtype = ge::DT_INT32;
    scatterAddOpsParamInfos.varDtype = ge::DT_DOUBLE;
    scatterAddOpsParamInfos.indiceShape = {{65, 133}, {65, 133}};
    scatterAddOpsParamInfos.updateShape = {{65, 133, 1, 130}, {65, 133, 1, 130}};
    scatterAddOpsParamInfos.varShape = {{191, 1, 130}, {191, 1, 130}};

    ExecuteTestCase(scatterAddOpsParamInfos, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_float_indice_int64)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_float16_indice_int32)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT16;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_bf16_indice_int64_deterministic)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_BF16;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 1);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_int32_indice_int32)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_INT32;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_int8_small_block)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_INT8;
    caseCfg.indiceShape = {{8, 1}, {8, 1}};
    caseCfg.updateShape = {{8, 1, 32}, {8, 1, 32}};
    caseCfg.varShape = {{16, 32}, {16, 32}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_small_shape)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{1}, {1}};
    caseCfg.updateShape = {{1, 1}, {1, 1}};
    caseCfg.varShape = {{1, 1}, {1, 1}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_rank3_var)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{1}, {1}};
    caseCfg.updateShape = {{1, 5, 6}, {1, 5, 6}};
    caseCfg.varShape = {{4, 5, 6}, {4, 5, 6}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_tiling_large_deterministic)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{64, 1}, {64, 1}};
    caseCfg.updateShape = {{64, 1, 128}, {64, 1, 128}};
    caseCfg.varShape = {{512, 128}, {512, 128}};
    ExecuteTestCase(caseCfg, 1);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simd_sort_path)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{1024, 1}, {1024, 1}};
    caseCfg.updateShape = {{1024, 1, 256}, {1024, 1, 256}};
    caseCfg.varShape = {{4, 256}, {4, 256}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simd_sort_path_int64)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT16;
    caseCfg.indiceShape = {{1024, 1}, {1024, 1}};
    caseCfg.updateShape = {{1024, 1, 256}, {1024, 1, 256}};
    caseCfg.varShape = {{4, 256}, {4, 256}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simt_sort_path)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{1024, 1}, {1024, 1}};
    caseCfg.updateShape = {{1024, 1, 8}, {1024, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simt_sort_path_int64)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{1024, 1}, {1024, 1}};
    caseCfg.updateShape = {{1024, 1, 8}, {1024, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simd_atomic_compute_path)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{64, 1}, {64, 1}};
    caseCfg.updateShape = {{64, 1, 64}, {64, 1, 64}};
    caseCfg.varShape = {{64, 64}, {64, 64}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_simd_atomic_compute_path_large_tail)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT16;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 4096}, {2, 1, 4096}};
    caseCfg.varShape = {{4, 4096}, {4, 4096}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_deterministic_quant_branch1)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{4096, 1}, {4096, 1}};
    caseCfg.updateShape = {{4096, 1, 16}, {4096, 1, 16}};
    caseCfg.varShape = {{8192, 16}, {8192, 16}};
    ExecuteTestCase(caseCfg, 1);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_deterministic_quant_branch2)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{4096, 1}, {4096, 1}};
    caseCfg.updateShape = {{4096, 1, 16}, {4096, 1, 16}};
    caseCfg.varShape = {{100, 16}, {100, 16}};
    ExecuteTestCase(caseCfg, 1);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_deterministic_quant_branch2_int64)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT64;
    caseCfg.varDtype = ge::DT_FLOAT16;
    caseCfg.indiceShape = {{4096, 1}, {4096, 1}};
    caseCfg.updateShape = {{4096, 1, 16}, {4096, 1, 16}};
    caseCfg.varShape = {{100, 16}, {100, 16}};
    ExecuteTestCase(caseCfg, 1);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_indices_dtype_invalid)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_FLOAT;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_updates_dtype_mismatch)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.updatesDtype = ge::DT_FLOAT16;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_updates_shape_invalid)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{3, 1}, {3, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_updates_shape_invalid2)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 7}, {2, 1, 7}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_updates_dtype_invalid)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.updatesDtype = ge::DT_DOUBLE;
    caseCfg.indiceShape = {{2, 1}, {2, 1}};
    caseCfg.updateShape = {{2, 1, 8}, {2, 1, 8}};
    caseCfg.varShape = {{4, 8}, {4, 8}};
    ExecuteTestCase(caseCfg, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_large_tail_sort_ratio)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{200, 1}, {200, 1}};
    caseCfg.updateShape = {{200, 1, 100000}, {200, 1, 100000}};
    caseCfg.varShape = {{4, 100000}, {4, 100000}};
    ExecuteTestCase(caseCfg, 0);
}

TEST_F(ScatterAddTiling, ScatterAdd_extra_zero_shape)
{
    ScatterAddOpsParamInfos caseCfg;
    caseCfg.indiceDtype = ge::DT_INT32;
    caseCfg.varDtype = ge::DT_FLOAT;
    caseCfg.indiceShape = {{0, 1}, {0, 1}};
    caseCfg.updateShape = {{0, 1, 8}, {0, 1, 8}};
    caseCfg.varShape = {{0, 8}, {0, 8}};
    ExecuteTestCase(caseCfg, 0);
}
