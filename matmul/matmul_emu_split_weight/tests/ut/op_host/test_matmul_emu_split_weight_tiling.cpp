/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include <limits>
#include "log/log.h"
#include "ut_op_common.h"
#include "../../../op_host/op_tiling/arch35/matmul_emu_split_weight_compile_info.h"
#include "../../../op_host/op_tiling/arch35/matmul_emu_split_weight_tiling.h"
#include "../../../op_kernel/matmul_emu_split_weight_tiling_data.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"

using namespace std;

struct MatmulEmuSplitWeightTilingDataParam {
    string case_name;
    string compile_info;

    // inputs
    gert::StorageShape x_shape;
    gert::StorageShape wHigh_shape;
    gert::StorageShape wLow_shape;

    // outputs
    gert::StorageShape y_shape;

    // data type
    ge::DataType xDataType{ge::DT_BF16};
    ge::DataType yDataType{ge::DT_FLOAT};

    // attrs
    float wLowScale{0.00390625f};
    bool transX{false};
    bool transW{false};
    int64_t yDtype{0};

    // expect
    ge::graphStatus expect_status{ge::GRAPH_SUCCESS};

    // 均分切分期望值, 0表示不校验
    uint32_t expect_baseM{0};
    uint32_t expect_baseN{0};
    uint32_t expect_baseK{0};
    uint32_t expect_kL1{0};
    uint32_t expect_usedCoreNum{0};
};

class TilingMatmulEmuSplitWeight : public ::testing::TestWithParam<MatmulEmuSplitWeightTilingDataParam> {
protected:
    void SetUp() override { std::cout << "TilingMatmulEmuSplitWeight SetUp" << std::endl; }

    void TearDown() override { std::cout << "TilingMatmulEmuSplitWeight TearDown" << std::endl; }
};

static bool IsDav3510CompileInfo(const string& compileInfo)
{
    return compileInfo.find(R"("npuArch": "dav3510")") != string::npos ||
           compileInfo.find(R"("npuArch":"dav3510")") != string::npos;
}

static void GetPlatFormInfosDavAware(const string& compileInfo, map<string, string>& socInfos,
                                     map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                                     map<string, string>& socVersion)
{
    GetPlatFormInfos(compileInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    if (IsDav3510CompileInfo(compileInfo)) {
        socVersion.clear();
        socVersion["NpuArch"] = "3510";
    } else if (compileInfo.find(R"("npuArch": "dav9201")") != string::npos ||
               compileInfo.find(R"("npuArch":"dav9201")") != string::npos) {
        socVersion["NpuArch"] = "9201";
    } else if (compileInfo.find(R"("npuArch": "dav9202")") != string::npos ||
               compileInfo.find(R"("npuArch":"dav9202")") != string::npos) {
        socVersion["NpuArch"] = "9202";
    }
}

static string get_map_string(const std::map<string, string>& m, const string& key)
{
    auto it = m.find(key);
    return (it != m.end()) ? it->second : "0";
}

TEST_P(TilingMatmulEmuSplitWeight, matmul_emu_split_weight_tiling)
{
    auto param = GetParam();

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::MatmulEmuSplitWeightCompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfosDavAware(param.compile_info, soc_infos, aicore_spec, intrinsics, soc_version);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulEmuSplitWeight"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulEmuSplitWeight")->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulEmuSplitWeight")->tiling_parse;

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(8192);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tiling_data, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("MatmulEmuSplitWeight")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&param.x_shape, &param.wHigh_shape, &param.wLow_shape})
                      .OutputShapes({&param.y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.xDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.xDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, param.xDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.yDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"w_low_scale", Ops::NN::AnyValue::CreateFrom<float>(param.wLowScale)},
                                  {"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(param.transX)},
                                  {"transpose_w", Ops::NN::AnyValue::CreateFrom<bool>(param.transW)},
                                  {"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(param.yDtype)}})
                      .TilingData(tiling_data.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus actual_status = tiling_func(tiling_context);
    EXPECT_EQ(actual_status, param.expect_status) << param.case_name;

    if (param.expect_status == ge::GRAPH_SUCCESS) {
        auto raw_tiling_data = tiling_context->GetRawTilingData();
        ASSERT_NE(raw_tiling_data, nullptr);
        auto tilingDataPtr = static_cast<MatmulEmuSplitWeightTilingData*>(raw_tiling_data->GetData());
        ASSERT_NE(tilingDataPtr, nullptr);
        EXPECT_EQ(tilingDataPtr->m, static_cast<uint32_t>(param.x_shape.GetOriginShape().GetDim(param.transX ? 1 : 0)));
        EXPECT_EQ(tilingDataPtr->n,
                  static_cast<uint32_t>(param.wHigh_shape.GetOriginShape().GetDim(param.transW ? 0 : 1)));
        EXPECT_EQ(tilingDataPtr->k, static_cast<uint32_t>(param.x_shape.GetOriginShape().GetDim(param.transX ? 0 : 1)));
        const bool isA2A3 = (param.compile_info.find("Ascend910B") != string::npos) ||
                            (param.compile_info.find("ASCEND910_93") != string::npos);
        if (!isA2A3) {
            EXPECT_GT(tilingDataPtr->baseM, 0U);
            EXPECT_GT(tilingDataPtr->baseN, 0U);
            EXPECT_GT(tilingDataPtr->baseK, 0U);
            if (param.expect_baseM != 0U) {
                EXPECT_EQ(tilingDataPtr->baseM, param.expect_baseM) << param.case_name;
            }
            if (param.expect_baseN != 0U) {
                EXPECT_EQ(tilingDataPtr->baseN, param.expect_baseN) << param.case_name;
            }
            if (param.expect_baseK != 0U) {
                EXPECT_EQ(tilingDataPtr->baseK, param.expect_baseK) << param.case_name;
            }
            if (param.expect_kL1 != 0U) {
                EXPECT_EQ(tilingDataPtr->kL1, param.expect_kL1) << param.case_name;
            }
            if (param.expect_usedCoreNum != 0U) {
                EXPECT_EQ(tilingDataPtr->usedCoreNum, param.expect_usedCoreNum) << param.case_name;
            }
        }
        EXPECT_GT(tilingDataPtr->usedCoreNum, 0U);
        EXPECT_EQ(tiling_context->GetBlockDim(), tilingDataPtr->usedCoreNum);
    }
}

static const string COMPILE_INFO_DAV_3510 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "npuArch": "dav3510",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 64}
})";

// DAV_3510 with non-1:2 aic:aiv ratio (cube=32, vector=48), used to verify the 控核 restriction
static const string COMPILE_INFO_DAV_3510_BAD_RATIO = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "npuArch": "dav3510",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 48}
})";

// 9201/9202: AIC:AIV = 1:1, UB 384KB; buffer规格除UB外暂按Arch3510占位
static const string COMPILE_INFO_DAV_9201 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 393216, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "npuArch": "dav9201",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 32}
})";

static const string COMPILE_INFO_DAV_9202 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 393216, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "npuArch": "dav9202",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 32}
})";

// 9201 with non-1:1 aic:aiv ratio (cube=32, vector=48), used to verify the 控核 restriction
static const string COMPILE_INFO_DAV_9201_BAD_RATIO = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 393216, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "npuArch": "dav9201",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 48}
})";

static const string COMPILE_INFO_910B = R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 24, "socVersion": "Ascend910B"}
})";

static const string COMPILE_INFO_910_93 = R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 24, "socVersion": "ASCEND910_93"}
})";

static MatmulEmuSplitWeightTilingDataParam tiling_cases[] = {
    // 0: BF16 input + FP32 output, normal shape
    {"bf16_fp32_128_256_128",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS},
    // 1: small shape
    {"bf16_fp32_small_16_64",
     COMPILE_INFO_DAV_3510,
     {{16, 64}, {16, 64}},
     {{64, 64}, {64, 64}},
     {{64, 64}, {64, 64}},
     {{16, 64}, {16, 64}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS},
    // 2: large shape
    {"bf16_fp32_large_1024",
     COMPILE_INFO_DAV_3510,
     {{1024, 1024}, {1024, 1024}},
     {{1024, 1024}, {1024, 1024}},
     {{1024, 1024}, {1024, 1024}},
     {{1024, 1024}, {1024, 1024}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS},
    // 3: K mismatch (should fail)
    {"k_mismatch_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{255, 128}, {255, 128}},
     {{255, 128}, {255, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 4: wLow shape mismatch (should fail)
    {"wlow_shape_mismatch_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 127}, {256, 127}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 5: invalid scale (should fail)
    {"invalid_scale_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.01f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 6: unsupported yDtype (should fail)
    {"invalid_ydtype_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     1,
     ge::GRAPH_FAILED},
    // 7: unsupported dtype FP16 (should fail)
    {"fp16_unsupported_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 8: 3D shape (should fail)
    {"3d_shape_fail",
     COMPILE_INFO_DAV_3510,
     {{2, 128, 256}, {2, 128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{2, 128, 128}, {2, 128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 9: aicNum:aivNum not 1:2 (cube=32, vector=48) -> 控核校验失败 (IsCapable returns false)
    {"core_ratio_not_1to2_fail",
     COMPILE_INFO_DAV_3510_BAD_RATIO,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_PARAM_INVALID},
    // 10: Atlas A2 / 910B success
    {"a2_bf16_fp32_128_256_128",
     COMPILE_INFO_910B,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS},
    // 11: Atlas A3 / 910_93 success
    {"a3_bf16_fp32_128_256_128",
     COMPILE_INFO_910_93,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS},
    // 12: Atlas A2 invalid scale
    {"a2_invalid_scale_fail",
     COMPILE_INFO_910B,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.01f,
     false,
     false,
     0,
     ge::GRAPH_FAILED},
    // 13: Arch3510 n=192 均分为 2x96 (单条带 192 会把 baseK 压到 32, 实测更慢), perf case 8000x192x4096
    {"dav3510_n192_equal_split",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 192}, {4096, 192}},
     {{4096, 192}, {4096, 192}},
     {{8000, 192}, {8000, 192}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     96,
     64,
     256,
     32},
    // 14: 9201 n=192 均分为 2x96
    {"dav9201_n192_equal_split",
     COMPILE_INFO_DAV_9201,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 192}, {4096, 192}},
     {{4096, 192}, {4096, 192}},
     {{8000, 192}, {8000, 192}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     96,
     64,
     256,
     32},
    // 15: Arch3510 n=256 均分为 2 tile (128+128), baseM 按代价模型取 176
    {"dav3510_n256_equal_split",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 256}, {4096, 256}},
     {{4096, 256}, {4096, 256}},
     {{8000, 256}, {8000, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     176,
     128,
     64,
     256,
     32},
    // 16: 9201 n=256 均分为 2 tile (128+128)
    {"dav9201_n256_equal_split",
     COMPILE_INFO_DAV_9201,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 256}, {4096, 256}},
     {{4096, 256}, {4096, 256}},
     {{8000, 256}, {8000, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     128,
     64,
     256,
     32},
    // 17: Arch3510 n=112 单条带 (非 64 的倍数, 整条 N)
    {"dav3510_n112_single_strip",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 112}, {4096, 112}},
     {{4096, 112}, {4096, 112}},
     {{8000, 112}, {8000, 112}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     112,
     64,
     256,
     32},
    // 18: 9202 n=128 单条带, 验证 9202 fixture
    {"dav9202_n128_single_strip",
     COMPILE_INFO_DAV_9202,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 128}, {4096, 128}},
     {{4096, 128}, {4096, 128}},
     {{8000, 128}, {8000, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     128,
     64,
     256,
     32},
    // 19: Arch3510 n=113 (非16对齐) 单 tile, 名义 128 尾tile有效列收缩为 113
    {"dav3510_n113_tail_shrink",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 113}, {4096, 113}},
     {{4096, 113}, {4096, 113}},
     {{8000, 113}, {8000, 113}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     128,
     128,
     64,
     320,
     32},
    // 20: 9201 aic:aiv not 1:1 (cube=32, vector=48) -> 控核校验失败 (IsCapable returns false)
    {"dav9201_core_ratio_not_1to1_fail",
     COMPILE_INFO_DAV_9201_BAD_RATIO,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_PARAM_INVALID},
    {"dav3510_m4096_k6144_n256_nt_nt",
     COMPILE_INFO_DAV_3510,
     {{4096, 6144}, {4096, 6144}},
     {{6144, 256}, {6144, 256}},
     {{6144, 256}, {6144, 256}},
     {{4096, 256}, {4096, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     128,
     128,
     64,
     320,
     32},
    {"dav3510_m4096_k6144_n256_t_nt",
     COMPILE_INFO_DAV_3510,
     {{6144, 4096}, {6144, 4096}},
     {{6144, 256}, {6144, 256}},
     {{6144, 256}, {6144, 256}},
     {{4096, 256}, {4096, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     false,
     0,
     ge::GRAPH_SUCCESS,
     128,
     128,
     64,
     320,
     32},
    {"dav3510_m4096_k6144_n256_nt_t",
     COMPILE_INFO_DAV_3510,
     {{4096, 6144}, {4096, 6144}},
     {{256, 6144}, {256, 6144}},
     {{256, 6144}, {256, 6144}},
     {{4096, 256}, {4096, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     true,
     0,
     ge::GRAPH_SUCCESS,
     128,
     128,
     64,
     320,
     32},
    {"dav3510_m4096_k6144_n256_t_t",
     COMPILE_INFO_DAV_3510,
     {{6144, 4096}, {6144, 4096}},
     {{256, 6144}, {256, 6144}},
     {{256, 6144}, {256, 6144}},
     {{4096, 256}, {4096, 256}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     true,
     0,
     ge::GRAPH_SUCCESS,
     128,
     128,
     64,
     320,
     32},
    {"dav3510_m8000_k4096_n192_t_nt",
     COMPILE_INFO_DAV_3510,
     {{4096, 8000}, {4096, 8000}},
     {{4096, 192}, {4096, 192}},
     {{4096, 192}, {4096, 192}},
     {{8000, 192}, {8000, 192}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     96,
     64,
     256,
     32},
    {"dav3510_m8000_k4096_n192_nt_t",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{192, 4096}, {192, 4096}},
     {{192, 4096}, {192, 4096}},
     {{8000, 192}, {8000, 192}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     true,
     0,
     ge::GRAPH_SUCCESS,
     256,
     96,
     64,
     256,
     32},
    {"dav3510_m8000_k4096_n200_nt_nt",
     COMPILE_INFO_DAV_3510,
     {{8000, 4096}, {8000, 4096}},
     {{4096, 200}, {4096, 200}},
     {{4096, 200}, {4096, 200}},
     {{8000, 200}, {8000, 200}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     112,
     64,
     256,
     32},
    {"dav3510_m32_k256_n32_nt_nt",
     COMPILE_INFO_DAV_3510,
     {{32, 256}, {32, 256}},
     {{256, 32}, {256, 32}},
     {{256, 32}, {256, 32}},
     {{32, 32}, {32, 32}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     32,
     32,
     256,
     256,
     1},
    // 29: Arch3510 M2434_N323: 原均分 3 条带共 30 tile, 循环平衡时 nCore 会降到 1 使 baseN=336, 128x336 的 fp32
    // 结果超出 L0C/UB 半区触发 AIC ERROR, 应保持 256x112
    {"dav3510_m2434_k209_n323_basic_block_cap",
     COMPILE_INFO_DAV_3510,
     {{2434, 209}, {2434, 209}},
     {{209, 323}, {209, 323}},
     {{209, 323}, {209, 323}},
     {{2434, 323}, {2434, 323}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     256,
     112,
     64,
     192,
     30},
    // 30: Arch3510 M1536_N512: 代价模型选 192x128 (32 tile) 不进 CalcBasicBlock; 若进入, 循环平衡得到的 128x256 会超出
    // 950 的 UB 半区
    {"dav3510_m1536_k1024_n512_basic_block_cap",
     COMPILE_INFO_DAV_3510,
     {{1536, 1024}, {1536, 1024}},
     {{1024, 512}, {1024, 512}},
     {{1024, 512}, {1024, 512}},
     {{1536, 512}, {1536, 512}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0,
     ge::GRAPH_SUCCESS,
     192,
     128,
     64,
     256,
     32},
    // 31~34: transX 且 M 很小: baseM 取对齐 16 的 M (单条带) 而不是 64 的倍数, 否则 M 被拆成两条带使权重重复读取
    {"dav3510_m92_k578_n4392_t_nt",
     COMPILE_INFO_DAV_3510,
     {{578, 92}, {578, 92}},
     {{578, 4392}, {578, 4392}},
     {{578, 4392}, {578, 4392}},
     {{92, 4392}, {92, 4392}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     false,
     0,
     ge::GRAPH_SUCCESS,
     96,
     112,
     64,
     384,
     32},
    {"dav3510_m69_k2135_n6646_t_t",
     COMPILE_INFO_DAV_3510,
     {{2135, 69}, {2135, 69}},
     {{6646, 2135}, {6646, 2135}},
     {{6646, 2135}, {6646, 2135}},
     {{69, 6646}, {69, 6646}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     true,
     0,
     ge::GRAPH_SUCCESS,
     80,
     112,
     64,
     384,
     32},
    {"dav3510_m134_k2040_n2606_t_t",
     COMPILE_INFO_DAV_3510,
     {{2040, 134}, {2040, 134}},
     {{2606, 2040}, {2606, 2040}},
     {{2606, 2040}, {2606, 2040}},
     {{134, 2606}, {134, 2606}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     true,
     0,
     ge::GRAPH_SUCCESS,
     144,
     96,
     80,
     320,
     28},
    {"dav3510_m89_k4420_n1902_t_t",
     COMPILE_INFO_DAV_3510,
     {{4420, 89}, {4420, 89}},
     {{1902, 4420}, {1902, 4420}},
     {{1902, 4420}, {1902, 4420}},
     {{89, 1902}, {89, 1902}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     true,
     0,
     ge::GRAPH_SUCCESS,
     96,
     64,
     128,
     512,
     30},
    // 35: transX 且 M 较大: 192x112 与 256x112 代价相近 (差 1%), 取面积更大的 256x112, 实测 192x112 慢约 13us
    {"dav3510_m3199_k3091_n999_t_t",
     COMPILE_INFO_DAV_3510,
     {{3091, 3199}, {3091, 3199}},
     {{999, 3091}, {999, 3091}},
     {{999, 3091}, {999, 3091}},
     {{3199, 999}, {3199, 999}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     true,
     true,
     0,
     ge::GRAPH_SUCCESS,
     256,
     112,
     64,
     256,
     32},
    // 36: Int属性按int64存储, y_dtype=2^32时低32位为0, 不能被当作FP32放行
    {"dav3510_invalid_ydtype_high32_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     0.00390625f,
     false,
     false,
     0x100000000LL,
     ge::GRAPH_FAILED},
    // 37: w_low_scale为NaN时fabs比较恒为false, 精确比较!=应判为不等并报错
    {"dav3510_invalid_scale_nan_fail",
     COMPILE_INFO_DAV_3510,
     {{128, 256}, {128, 256}},
     {{256, 128}, {256, 128}},
     {{256, 128}, {256, 128}},
     {{128, 128}, {128, 128}},
     ge::DT_BF16,
     ge::DT_FLOAT,
     std::numeric_limits<float>::quiet_NaN(),
     false,
     false,
     0,
     ge::GRAPH_FAILED},
};

INSTANTIATE_TEST_SUITE_P(MatmulEmuSplitWeightTilingCases, TilingMatmulEmuSplitWeight, testing::ValuesIn(tiling_cases));
