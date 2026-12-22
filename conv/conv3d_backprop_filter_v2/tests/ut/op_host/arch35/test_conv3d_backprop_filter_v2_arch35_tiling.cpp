/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>
#include <vector>

#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "../../../../op_host/op_tiling/arch35/conv3d_backprop_filter_v2_stream_k_tiling.h"
#include "../../../../op_host/op_tiling/common/conv_backprop_filter_tuning_tiling.h"

using namespace std;
using namespace ge;
namespace {
struct Conv3DBpFilterV2TilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string compile_info;

    std::initializer_list<int64_t> fmap_ori_shape;
    std::initializer_list<int64_t> fmap_shape;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> out_backprop_ori_shape;
    std::initializer_list<int64_t> out_backprop_shape;

    ge::Format fmap_ori_format;
    ge::Format fmap_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format out_backprop_ori_format;
    ge::Format out_backprop_format;
    ge::DataType dtype;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    std::string padding;

    int32_t deterministic;

    bool parse_result;
    bool tiling_result;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    // 转置卷积 output_padding（origin format 顺序，NCDHW 下 index 4 为 W）；默认全 0
    std::vector<int64_t> output_padding = {0, 0, 0, 0, 0};
};

class Conv3DBackpropFilterV2TilingRunTime3 : public testing::TestWithParam<Conv3DBpFilterV2TilingTestParam> {};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

static void TestOneParamCase(const Conv3DBpFilterV2TilingTestParam& param)
{
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape filter_sizes = {param.filter_shape, param.filter_shape};
    gert::StorageShape out_backprop_shape = {param.out_backprop_ori_shape, param.out_backprop_shape};
    gert::StorageShape fmap_shape = {param.fmap_ori_shape, param.fmap_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.filter_ori_shape, param.filter_shape});
    std::vector<void*> output_shapes_ref(1);

    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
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
    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    map<string, string> soc_version_infos = {{"SoC_version", param.soc_version},
                                             {"Short_SoC_version", param.short_soc_version}};

    map<string, string> npuarchs = {{"SoC_version", param.soc_version},
                                    {"Short_SoC_version", param.short_soc_version},
                                    {"NpuArch", param.short_soc_version}};

    std::string op_type("Conv3DBackpropFilterV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_FAILED);
        return;
    }

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto tiling_data = gert::TilingData::CreateCap(2048);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&fmap_shape, &filter_sizes, &out_backprop_shape})
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"output_padding",
                                   Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.output_padding)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)}})
                      .NodeInputTd(0, param.dtype, param.fmap_ori_format, param.fmap_format)
                      .NodeInputTd(1, ge::DT_INT32, param.filter_ori_format, param.filter_format)
                      .NodeInputTd(2, param.dtype, param.out_backprop_ori_format, param.out_backprop_format)
                      .NodeOutputTd(0, ge::DT_FLOAT, param.filter_ori_format, param.filter_format)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(param.deterministic))
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
    auto tiling_key = tiling_context->GetOutputPointer<uint64_t>(0);
    auto block_dim = tiling_context->GetOutputPointer<uint32_t>(1);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    // 实际值诊断输出（期望值过期时据此更新param）
    printf("[ACTUAL] %s tiling_key=%lu block_dim=%u\n", param.case_name.c_str(), *tiling_key, *block_dim);
    printf("[ACTUAL] tiling_data=%s\n", tiling_data_result.c_str());
    ASSERT_EQ(*tiling_key, param.tiling_key);
    ASSERT_EQ(*block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

TEST_P(Conv3DBackpropFilterV2TilingRunTime3, general_cases) { TestOneParamCase(GetParam()); }

const string COMPILE_INFO_STR_950 = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";

const string COMPILE_INFO_STR_960 = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 64,
                          "cube_core_cnt": 64, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";

const string COMPILE_INFO_STR_950_36_CORE = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 36,
                          "cube_core_cnt": 36, "vector_core_cnt": 72, "core_type_list": "CubeCore,VectorCore"}
                          })";

// CV核配比为1:1的compile info，CheckVectorCoreNum应允许tiling
const string COMPILE_INFO_STR_950_CV_1_TO_1 = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "cube_core_cnt": 32, "vector_core_cnt": 32, "core_type_list": "CubeCore,VectorCore"}
                          })";

// CV核配比小于1:1的compile info，CheckVectorCoreNum应返回不支持tiling
const string COMPILE_INFO_STR_950_CV_BAD = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "cube_core_cnt": 32, "vector_core_cnt": 16, "core_type_list": "CubeCore,VectorCore"}
                          })";

Conv3DBpFilterV2TilingTestParam cases_params_950[] = {
    {"conv_stdit_01_fp16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {33, 4, 1, 32, 32},
     {33, 4, 1, 32, 32},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {33, 1152, 1, 16, 16},
     {33, 1152, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     0,
     "9 0 33 4 1152 4 1152 1 16 16 1 32 32 1 2 2 1 2 2 0 0 0 0 1 1 1 21504 48384 16 16 64 256 65537 7340176 9437248 "
     "1048720 34603040 33686018 51384336 16777475 0 0 "},

    {"conv_stdit_01_fp16_cv_ratio_1_to_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_CV_1_TO_1,
     {33, 4, 1, 32, 32},
     {33, 4, 1, 32, 32},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {33, 1152, 1, 16, 16},
     {33, 1152, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     0,
     "9 0 33 4 1152 4 1152 1 16 16 1 32 32 1 2 2 1 2 2 0 0 0 0 1 1 1 21504 48384 16 16 64 256 65537 7340176 9437248 "
     "1048720 34603040 33686018 51384336 16777475 0 0 "},

    {"conv_stdit_01_fp16_cv_ratio_bad",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_CV_BAD,
     {33, 4, 1, 32, 32},
     {33, 4, 1, 32, 32},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {33, 1152, 1, 16, 16},
     {33, 1152, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     false,
     32,
     0,
     ""},

    {"conv_stdit_01_hifp8",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 4, 1, 32, 32},
     {16, 4, 1, 32, 32},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {16, 1152, 1, 16, 16},
     {16, 1152, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_HIFLOAT8,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     false,
     32,
     0,
     ""},

    {"conv_stdit_01_depthwise",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 512, 1, 32, 32},
     {1, 512, 1, 32, 32},
     {512, 1, 1, 2, 2},
     {512, 1, 1, 2, 2},
     {1, 512, 1, 16, 16},
     {1, 512, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     512,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     512,
     "1 0 1 512 512 16 16 1 16 16 1 32 32 1 2 2 1 2 2 0 0 0 0 1 1 1 16384 4096 16 16 64 256 2097664 16777232 "
     "1048640 1048592 34603040 33686018 17829904 1 0 0 "},

    {"conv_stdit_01_group",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 4, 1, 32, 32},
     {1, 4, 1, 32, 32},
     {1152, 1, 1, 2, 2},
     {1152, 1, 1, 2, 2},
     {1, 1152, 1, 16, 16},
     {1, 1152, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     4,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     0,
     "1 0 1 4 1152 1 288 1 16 16 1 32 32 1 2 2 1 2 2 0 0 0 0 1 1 1 4096 9216 4 16 64 64 262148 4194448 9437248 "
     "1048720 34603040 33686018 17829904 33554689 0 0 "},

    {"magvit_07_b16_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 256, 22, 34, 34},
     {16, 256, 22, 34, 34},
     {256, 256, 3, 3, 3},
     {256, 256, 3, 3, 3},
     {16, 256, 20, 32, 32},
     {16, 256, 20, 32, 32},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "160 0 16 256 256 256 256 20 32 32 22 34 34 3 3 3 1 1 1 0 0 0 0 1 1 1 8704 114688 32 32 144 1024 65537 4194560 "
     "16777360 1048832 34603040 33685762 118493200 16777223 0 0 "},

    {"conv_NCDHW_vqvae_net_ID_1_modified_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 128, 17, 129, 129},
     {1, 128, 17, 129, 129},
     {128, 128, 1, 3, 3},
     {128, 128, 1, 3, 3},
     {1, 128, 17, 64, 64},
     {1, 128, 17, 64, 64},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "5 0 1 128 128 128 128 17 64 64 17 129 129 1 3 3 1 2 2 0 0 0 0 1 1 1 35088 65536 64 64 144 4096 65537 4194432 "
     "8388752 1048704 34603040 33686018 135270416 16777224 0 0 "},

    {"aclnnConvolutionBackward_bf16_NCDHW_convPlan1_000001_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 256, 8, 128, 128},
     {1, 256, 8, 128, 128},
     {256, 256, 4, 4, 4},
     {256, 256, 4, 4, 4},
     {1, 256, 6, 66, 66},
     {1, 256, 6, 66, 66},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 2, 2, 2},
     {3, 3, 3, 3, 3, 3},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "6 0 1 256 256 256 256 6 66 66 8 128 128 4 4 4 2 2 2 3 3 3 3 1 1 1 32768 98304 66 66 256 4356 65537 4194560 "
     "16777472 1048832 34603040 33685762 101715984 6 0 0 "},

    {"aclnnConvolutionBackward_bf16_NCDHW_convPlan1_000002_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 128, 4, 64, 64},
     {1, 128, 4, 64, 64},
     {256, 128, 1, 1, 1},
     {256, 128, 1, 1, 1},
     {1, 256, 4, 64, 64},
     {1, 256, 4, 64, 64},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "4 0 1 128 256 128 256 4 64 64 4 64 64 1 1 1 1 1 1 0 0 0 0 1 1 1 16384 32768 2 64 128 128 65537 4194560 "
     "16777344 8388864 34603040 33686018 34607120 33554690 0 0 "},

    {"aclnnConvolutionBackward_3DDW_conv_bfloat16_NCDHW_net_ID4403_0002_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {2, 4, 16, 34, 46},
     {2, 4, 16, 34, 46},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {2, 1152, 16, 17, 23},
     {2, 1152, 16, 17, 23},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "8 0 2 4 1152 4 1152 16 17 23 16 34 46 1 2 2 1 2 2 0 0 0 0 1 1 1 30912 64512 17 23 64 391 65537 7340176 "
     "9437248 1048720 34603040 33686018 68161552 16777476 0 0 "},

    {"aclnnConvolutionBackward_3DDW_SplitW_001",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 4, 15, 4, 539},
     {1, 4, 15, 4, 539},
     {2, 4, 12, 3, 3},
     {2, 4, 12, 3, 3},
     {1, 2, 5, 4, 539},
     {1, 2, 5, 4, 539},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 3, 1, 1},
     {4, 5, 6, 6, 6, 6},
     {1, 1, 1, 6, 6},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     24,
     0,
     "3 0 1 4 2 4 2 5 4 539 15 4 539 12 3 3 3 1 1 4 6 6 6 1 6 6 42560 15360 4 128 144 2156 65537 7340048 1048720 "
     "1048592 34603040 33686018 135270416 16777224 0 0 "},

    // NDHWC key=1
    {"3DDW_bfloat16_NDHWC_1_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {2, 1, 28, 28, 224},
     {2, 1, 28, 28, 224},
     {128, 1, 1, 1, 224},
     {128, 1, 1, 1, 224},
     {2, 1, 28, 28, 128},
     {2, 1, 28, 28, 128},
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     "VALID",
     1,
     true,
     true,
     28,
     0,
     "2 0 2 224 128 224 128 1 28 28 1 28 28 1 1 1 1 1 1 0 0 0 0 1 1 1 18816 4096 1 28 224 28 65537 2097280 8388832 "
     "14680192 34603040 33686018 17829904 33554433 0 0 "},

    // NDHWC KEY=3
    {"3DDW_bfloat16_NDHWC_2_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 16, 16, 256},
     {1, 1, 16, 16, 256},
     {512, 1, 3, 3, 256},
     {512, 1, 3, 3, 256},
     {1, 1, 16, 16, 512},
     {1, 1, 16, 16, 512},
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "1 0 1 256 512 256 512 1 16 16 1 16 16 1 3 3 1 1 1 0 1 1 1 1 1 1 4608 65536 16 16 144 256 65537 4194560 "
     "16777360 1048832 34603040 33685762 68161552 4 0 0 "},

    // NDHWC FP32
    {"3DDW_float32_NDHWC_1_deterministic",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {2, 1, 28, 28, 224},
     {2, 1, 28, 28, 224},
     {128, 1, 1, 1, 224},
     {128, 1, 1, 1, 224},
     {2, 1, 28, 28, 128},
     {2, 1, 28, 28, 128},
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     "VALID",
     1,
     true,
     true,
     28,
     0,
     "2 0 2 224 128 224 128 1 28 28 1 28 28 1 1 1 1 1 1 0 0 0 0 1 1 1 18816 4096 1 28 224 28 65537 2097280 8388832 "
     "14680192 34078752 33686018 17827856 33554433 0 0 "},

    // NDHWC group
    {"3DDW_bfloat16_NDHWC_1_deterministic_group",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 16, 16, 720},
     {1, 1, 16, 16, 720},
     {720, 1, 1, 1, 120},
     {720, 1, 1, 1, 120},
     {1, 1, 16, 16, 720},
     {1, 1, 16, 16, 720},
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     6,
     "NDHWC",
     "VALID",
     1,
     true,
     true,
     24,
     0,
     "1 0 1 720 720 120 120 1 16 16 1 16 16 1 1 1 1 1 1 0 0 0 0 1 1 1 8192 8192 4 16 128 64 393222 4194432 8388736 "
     "8388736 34603040 33686018 17829904 33554433 0 0 "},

    // groupEnlarge does not allow to adjust baseBlock
    {"3DDW_group_enlarge_baseM80",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {17, 14, 1, 1, 240},
     {17, 14, 1, 1, 240},
     {78, 7, 1, 1, 1},
     {78, 7, 1, 1, 1},
     {17, 78, 1, 1, 240},
     {17, 78, 1, 1, 240},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     2,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     17,
     512,
     "1 0 17 14 78 14 78 1 1 240 1 1 240 1 1 1 1 1 1 0 0 0 0 1 1 1 11520 30720 1 240 16 240 65538 12582992 5242896 "
     "1048656 34603040 33686018 34607120 16777474 0 0 "},

    // when batchdout=1 or howo=1, streamkType will set 0; after streamK template merge,
    // host uniformly emits TPL_STREAM_K (template id 0), no standalone MN_STREAM_K key
    {"3DDW_all_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     1,
     0,
     "1 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 1 1 1 256 256 1 1 16 1 65537 1048592 1048592 1048592 34603040 "
     "33686018 17829904 1 0 0 "},

    {"aclnnConvolutionBackward_3DDW_DilationMin",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 12, 12},
     {1, 1, 1, 12, 12},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 11, 11},
     {1, 1, 1, 11, 11},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     11,
     0,
     "1 0 1 1 1 1 1 1 11 11 1 12 12 1 2 2 1 1 1 0 0 0 0 1 1 1 768 256 1 11 64 11 65537 1048592 1048640 1048592 "
     "34603040 33686018 17829904 33554433 0 0 "},

    {"aclnnConvolutionBackward_3DDW_DilationMax",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 12, 12},
     {1, 1, 1, 12, 12},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 11, 11},
     {1, 1, 1, 11, 11},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 2147483646, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     11,
     0,
     "1 0 1 1 1 1 1 1 11 11 1 12 12 1 2 2 1 1 1 0 0 0 0 1 1 1 768 256 1 11 64 11 65537 1048592 1048640 1048592 "
     "34603040 33686018 17829904 33554433 0 0 "},

    {"aclnnConvolutionBackward_3DDW_DilationOver",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 12, 12},
     {1, 1, 1, 12, 12},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 11, 11},
     {1, 1, 1, 11, 11},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 2147483647, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     false,
     32,
     1,
     ""},

    {"aclnnConvolutionBackward_3DDW_StrideMin",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 3, 301},
     {1, 1, 1, 3, 301},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 300},
     {1, 1, 1, 2, 300},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     2,
     0,
     "1 0 1 1 1 1 1 1 2 300 1 3 301 1 2 2 1 1 1 0 0 0 0 1 1 1 19264 8192 1 300 64 300 65537 16777232 1048640 "
     "1048592 34603040 33686018 34607120 33554434 0 0 "},

    {"aclnnConvolutionBackward_3DDW_StrideHMax",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 2147483646, 1},
     {1, 1, 1, 2147483646, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 2147483646, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     1,
     256,
     "1 0 1 1 1 1 1 1 1 1 1 2147483646 1 1 1 1 1 2147483646 1 0 0 0 0 1 1 1 256 256 1 1 16 1 65537 1048592 1048592 "
     "1048592 34603040 33686018 17829904 1 0 0 "},

    {"aclnnConvolutionBackward_3DDW_StrideWMax",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 1, 2147483646},
     {1, 1, 1, 1, 2147483646},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 2147483646},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     1,
     256,
     "1 0 1 1 1 1 1 1 1 1 1 1 2147483646 1 1 1 1 1 2147483646 0 0 0 0 1 1 1 256 256 1 1 16 1 65537 1048592 1048592 "
     "1048592 34603040 33686018 17829904 1 0 0 "},

    {"aclnnConvolutionBackward_3DDW_StrideWMax_NDHWC",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 2147483646, 1},
     {1, 1, 1, 2147483646, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::DT_BF16,
     {1, 1, 1, 2147483646, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     "VALID",
     1,
     true,
     true,
     1,
     256,
     "1 0 1 1 1 1 1 1 1 1 1 1 2147483646 1 1 1 1 1 2147483646 0 0 0 0 1 1 1 256 256 1 1 16 1 65537 1048592 1048592 "
     "1048592 34603040 33686018 17829904 1 0 0 "},

    {"aclnnConvolutionBackward_3DDW_SplitW0",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 1, 1, 962, 32770},
     {16, 1, 1, 962, 32770},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {16, 1, 1, 16, 513},
     {16, 1, 1, 16, 513},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 64, 64},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     16,
     256,
     "1 0 16 1 1 1 1 1 16 513 1 962 32770 1 2 2 1 64 64 0 0 0 0 1 1 1 32768 32768 16 128 64 8208 65537 16777232 "
     "1048640 1048592 34603040 33686018 135270416 16777224 0 0 "},

    {"aclnnConvolutionBackward_3DDW_ShrinkBaseBlock",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 3, 1, 54, 142},
     {1, 3, 1, 54, 142},
     {3, 3, 1, 1, 40},
     {3, 3, 1, 1, 40},
     {1, 3, 1, 1, 3},
     {1, 3, 1, 1, 3},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 61, 57},
     {0, 0, 0, 0, 25, 26},
     {1, 1, 1, 8, 2},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     1,
     256,
     "1 0 1 3 3 3 3 1 1 3 1 54 142 1 1 40 1 61 57 0 0 25 26 1 1 2 336 512 1 16 640 3 65537 1048592 1048800 1048592 "
     "34603040 33686018 17829904 1 0 0 "},

    {"aclnnConvolutionBackward_3DDW_CheckHoShapeErr",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_36_CORE,
     {32, 16, 1, 1, 1},
     {32, 16, 1, 1, 1},
     {16, 16, 1, 1, 3},
     {16, 16, 1, 1, 3},
     {32, 16, 1, 1, 751},
     {32, 16, 1, 1, 751},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     false,
     36,
     1,
     ""},

    {"aclnnConvolutionBackward_3DDW_CheckWoShapeErr",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_36_CORE,
     {32, 16, 1, 3, 1},
     {32, 16, 1, 3, 1},
     {16, 16, 1, 1, 3},
     {16, 16, 1, 1, 3},
     {32, 16, 1, 1, 1},
     {32, 16, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     false,
     36,
     1,
     ""},

    {"aclnnConvolutionBackward_3DDW_CheckDoShapeErr",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_36_CORE,
     {32, 16, 3, 1, 1},
     {32, 16, 3, 1, 1},
     {16, 16, 1, 1, 3},
     {16, 16, 1, 1, 3},
     {32, 16, 1, 1, 1},
     {32, 16, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     false,
     36,
     1,
     ""},

    {"aclnnConvolutionBackward_3DDW_padW256",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 16, 5, 9, 38},
     {16, 16, 5, 9, 38},
     {16, 16, 4, 5, 10},
     {16, 16, 4, 5, 10},
     {16, 16, 2, 5, 10},
     {16, 16, 2, 5, 10},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 60},
     {0, 0, 0, 0, 256, 256},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     256,
     "4 0 16 16 16 16 16 2 5 10 5 9 38 4 5 10 1 1 60 0 0 256 256 1 1 1 1280 1024 5 10 800 50 65537 4194320 1048784 "
     "1048592 34603040 33686018 17829904 16777217 0 0 "},

    {"aclnnConvolutionBackward_3DDW_padH256",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 16, 5, 443, 518},
     {16, 16, 5, 443, 518},
     {16, 16, 4, 5, 10},
     {16, 16, 4, 5, 10},
     {16, 16, 2, 20, 10},
     {16, 16, 2, 20, 10},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 50, 60},
     {0, 0, 256, 256, 16, 16},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     256,
     "4 0 16 16 16 16 16 2 20 10 5 443 518 4 5 10 1 50 60 0 256 16 16 1 1 1 4320 4096 20 10 800 200 65537 4194320 "
     "1048784 1048592 34603040 33686018 68161552 16777220 0 0 "},

    {"aclnnConvolutionBackward_3DDW_AdjustSmallBlock",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_36_CORE,
     {32, 1024, 1, 14, 14},
     {32, 1024, 1, 14, 14},
     {1024, 1024, 1, 1, 1},
     {1024, 1024, 1, 1, 1},
     {32, 1024, 1, 14, 14},
     {32, 1024, 1, 14, 14},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     0,
     "16 0 32 1024 1024 1024 1024 1 14 14 1 14 14 1 1 1 1 1 1 0 0 0 0 1 1 1 28672 24576 14 14 256 196 65537 2097408 "
     "16777472 16777472 34078756 33685762 51382288 16777219 0 0 "},

    {"aclnnConvolutionBackward_2DDW_SplitKernelOnKStartPtExceedLimit",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 625, 1},
     {1, 1, 1, 625, 1},
     {1, 1, 1, 172, 142},
     {1, 1, 1, 172, 142},
     {1, 1, 1, 192, 43},
     {1, 1, 1, 192, 43},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 3, 3},
     {0, 0, 60, 60, 134, 134},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     256,
     "1 0 1 1 1 1 1 1 192 43 1 625 1 1 172 142 1 3 3 0 60 134 134 1 1 1 4816 4096 6 43 390784 258 65537 2097168 "
     "1048832 1048592 34078752 33686018 135268368 33554440 0 0 "},

    {"aclnnConvolutionBackward_2DDW_AdjustSmallCaseBaseBlockForSingleCoreN",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {21, 18, 1, 570, 4155},
     {21, 18, 1, 570, 4155},
     {18, 18, 1, 15, 15},
     {18, 18, 1, 15, 15},
     {21, 18, 1, 38, 277},
     {21, 18, 1, 38, 277},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 15, 15},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     26,
     0,
     "21 0 21 18 18 18 18 1 38 277 1 570 4155 1 15 15 1 15 15 0 0 0 0 1 1 1 90000 1024 3 16 3600 831 65537 1048608 "
     "2097408 1048608 34078752 16843266 17827856 33554433 0 0 "},
    {"conv3d_bp_filter_wino_fp32_3x3",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 256, 1, 16, 16},
     {1, 256, 1, 16, 16},
     {256, 256, 1, 3, 3},
     {256, 256, 1, 3, 3},
     {1, 256, 1, 16, 16},
     {1, 256, 1, 16, 16},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "",
     0,
     true,
     true,
     32,
     1024,
     "1 0 1 256 256 256 256 1 16 16 1 16 16 1 3 3 1 1 1 0 1 1 1 1 1 1 48 65536 8 512 128 128 65537 8388736 8388736 "
     "1048704 34078752 16843010 17827856 16777217 0 0 "},
    // A5(3510) 2D pad_w=5不小于kernel, 但有效tile比例≈0.93达标(阈值0.5), 放通winograd
    {"conv3d_bp_filter_wino_fp32_2d_pad_w5_ratio_pass",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {16, 320, 1, 227, 178},
     {16, 320, 1, 227, 178},
     {256, 320, 1, 3, 3},
     {256, 320, 1, 3, 3},
     {16, 256, 1, 229, 186},
     {16, 256, 1, 229, 186},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 2, 2, 5, 5},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "",
     0,
     true,
     true,
     32,
     264192,
     "1 0 16 320 256 320 256 1 229 186 1 227 178 1 3 3 1 1 1 0 2 5 5 1 1 1 48 65536 0 512 128 128 65537 8388736 "
     "8388736 1048704 34078752 16843010 17827856 16777217 0 0 "},
    // A5(3510) 2D pad=6时有效tile比例196/400=0.49低于阈值0.5, winograd阻止退回stream_k
    {"conv3d_bp_filter_wino_fp32_2d_ratio_reject",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 64, 1, 30, 30},
     {1, 64, 1, 30, 30},
     {64, 64, 1, 3, 3},
     {64, 64, 1, 3, 3},
     {1, 64, 1, 40, 40},
     {1, 64, 1, 40, 40},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 6, 6, 6, 6},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "",
     0,
     true,
     true,
     32,
     0,
     "1 0 1 64 64 64 64 1 40 40 1 30 30 1 3 3 1 1 1 0 6 6 6 1 1 1 3840 15360 5 40 144 200 65537 3145792 4194448 "
     "1048640 34078752 33686018 84936720 33554437 0 0 "},
    // A5(3510) 2D fmap H=2时有效高ho_valid=hi-kh+1=0, winograd阻止退回stream_k
    {"conv3d_bp_filter_wino_fp32_2d_valid_area_small_reject",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 64, 1, 2, 40},
     {1, 64, 1, 2, 40},
     {64, 64, 1, 3, 3},
     {64, 64, 1, 3, 3},
     {1, 64, 1, 2, 40},
     {1, 64, 1, 2, 40},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "",
     0,
     true,
     true,
     8,
     0,
     "1 0 1 64 64 64 64 1 2 40 1 2 40 1 3 3 1 1 1 0 1 1 1 1 1 1 3200 3072 1 40 144 40 65537 3145792 4194448 1048640 "
     "34078752 33686018 17827856 33554433 0 0 "},
    // A6(9201) 2D pad_w=5不小于kernel(3), pad<kernel判据阻止winograd退回stream_k
    {"conv3d_bp_filter_wino_960_pad_w5_below_kernel_reject",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {16, 320, 1, 227, 178},
     {16, 320, 1, 227, 178},
     {256, 320, 1, 3, 3},
     {256, 320, 1, 3, 3},
     {16, 256, 1, 229, 186},
     {16, 256, 1, 229, 186},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT,
     {1, 1, 1, 1, 1},
     {0, 0, 2, 2, 5, 5},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "",
     0,
     true,
     true,
     20,
     0,
     "16 0 16 320 256 320 256 1 229 186 1 227 178 1 3 3 1 1 1 0 2 5 5 1 1 1 14240 49152 229 186 144 42594 65537 "
     "2097408 16777360 1048832 34078752 33685762 101713936 6 0 0 "},

    // 门禁1：out_backprop的N维(1)与x的batch(2)不一致，tiling侧SetGradOutputDesc阻止
    {"aclnnConvolutionBackward_3DDW_CheckBatchMismatch",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {2, 1, 1, 1, 1},
     {2, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     false,
     32,
     0,
     ""},

    // 门禁2：out_backprop的C维(1)与filter输出推导的cout(2)不一致，tiling侧SetOutputDesc阻止
    {"aclnnConvolutionBackward_3DDW_CheckOutBackpropCWithCoutMismatch",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {2, 1, 1, 1, 1},
     {2, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     false,
     32,
     0,
     ""},

    // DLoad fp16：SwinUnetr 0042 档（dy[4,384,6,6,6] fmap[4,768,6,6,6] f[384,768,3,3,3]），
    // fp16 仅在 960 上放通，命中DLoad模板白名单，期望tiling_key=2（TPL_DLOAD列表索引）
    {"conv_swinunetr_0042_dload_fp16_960_pass",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     {4, 768, 6, 6, 6},
     {4, 768, 6, 6, 6},
     {384, 768, 3, 3, 3},
     {384, 768, 3, 3, 3},
     {4, 384, 6, 6, 6},
     {4, 384, 6, 6, 6},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     64,
     2,
     "1 0 4 768 384 48 24 6 6 6 6 6 6 3 3 3 1 1 1 1 1 1 1 1 1 1 96 1536 2 6 144 16 65537 1048672 6291600 "
     "1048672 34603072 16843010 17829904 1 0 0 "},

    // DLoad dtype门禁负向：fp16 在 950 上不放通，回退STREAM_K（tiling_key=0，与960放通的DLoad key=2区分）
    {"conv_swinunetr_0042_dload_fp16_950_gate",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {4, 768, 6, 6, 6},
     {4, 768, 6, 6, 6},
     {384, 768, 3, 3, 3},
     {384, 768, 3, 3, 3},
     {4, 384, 6, 6, 6},
     {4, 384, 6, 6, 6},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_FLOAT16,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     0,
     "24 0 4 768 384 768 384 6 6 6 6 6 6 3 3 3 1 1 1 1 1 1 1 1 1 1 960 9216 6 6 144 36 65537 3145920 "
     "12583056 1048768 34603040 33686018 17829904 1 0 0 "},

    // DLoad dtype门禁负向：同shape bf16不放通，回退STREAM_K（tiling_key=0，与fp16用例的DLoad key=2不同）
    {"conv_swinunetr_0042_dload_bf16_gate",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     {4, 768, 6, 6, 6},
     {4, 768, 6, 6, 6},
     {384, 768, 3, 3, 3},
     {384, 768, 3, 3, 3},
     {4, 384, 6, 6, 6},
     {4, 384, 6, 6, 6},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     0,
     true,
     true,
     32,
     0,
     "24 0 4 768 384 768 384 6 6 6 6 6 6 3 3 3 1 1 1 1 1 1 1 1 1 1 960 9216 6 6 144 36 65537 3145920 "
     "12583056 1048768 34603040 33686018 17829904 1 0 0 "}};

static void ThreadFunc(const Conv3DBpFilterV2TilingTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const Conv3DBpFilterV2TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(Conv3DBackpropFilterV2TilingRunTime3, cases_params_950_thread)
{
    TestMultiThread(cases_params_950, sizeof(cases_params_950) / sizeof(Conv3DBpFilterV2TilingTestParam), 1);
}

TEST_F(Conv3DBackpropFilterV2TilingRunTime3, tf_padding_same_recal_when_pads_negative)
{
    Conv3DBpFilterV2TilingTestParam tfSameParam = {
        "tf_padding_same_recal_when_pads_negative",
        "3510",
        "3510",
        COMPILE_INFO_STR_950,
        {1, 256, 1, 16, 16},
        {1, 256, 1, 16, 16},
        {256, 256, 1, 3, 3},
        {256, 256, 1, 3, 3},
        {1, 256, 1, 16, 16},
        {1, 256, 1, 16, 16},
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::DT_FLOAT,
        {1, 1, 1, 1, 1},
        {0, 0, -1, -1, -1, -1},
        {1, 1, 1, 1, 1},
        1,
        "NCDHW",
        "SAME",
        0,
        true,
        true,
        32,
        1024,
        "1 0 1 256 256 256 256 1 16 16 1 16 16 1 3 3 1 1 1 0 1 1 1 1 1 1 48 65536 8 512 128 128 65537 8388736 8388736 "
        "1048704 34078752 16843010 17827856 16777217 0 0 "};
    TestOneParamCase(tfSameParam);
}

TEST_F(Conv3DBackpropFilterV2TilingRunTime3, needWWindow_true)
{
    // 转置卷积 dw：output_padding_w=1 且 dilation_w=2 > stride_w=1。
    // host 形状校验按 (wi - op_w) 反推 wo=2；kernel 侧自然反推 b1NaturalW=3 != wo，
    // 非切分路径应置 needWWindow=1 并走 B1 W 窗口修正。
    Conv3DBpFilterV2TilingTestParam needWWindowParam = {
        "needWWindow_true",
        "3510",
        "3510",
        COMPILE_INFO_STR_950,
        {1, 16, 1, 1, 7},
        {1, 16, 1, 1, 7},
        {16, 16, 1, 1, 3},
        {16, 16, 1, 1, 3},
        {1, 16, 1, 1, 2},
        {1, 16, 1, 1, 2},
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::DT_FLOAT16,
        {1, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 2},
        1,
        "NCDHW",
        "VALID",
        1,
        true,
        true,
        1,
        0,
        // 末尾两个 int32 为 needWWindow(uint64) 的低/高 32 位：1 0
        "1 0 1 16 16 16 16 1 1 2 1 1 7 1 1 3 1 1 1 0 0 0 0 1 1 2 896 256 1 2 48 2 65537 1048592 1048624 1048592 "
        "34603040 33686018 17829904 1 1 0 ",
        {0, 0, 0, 0, 1}};
    TestOneParamCase(needWWindowParam);
}

TEST(Conv3DBackpropFilterV2StreamKUnitTest, adjustStepKForL1FallbackWhenL1AlwaysInvalid)
{
    gert::StorageShape filter_sizes = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    gert::StorageShape out_backprop_shape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    gert::StorageShape fmap_shape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    std::vector<gert::StorageShape> output_shapes(1, {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}});
    std::vector<void*> output_shapes_ref(1, &output_shapes[0]);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(COMPILE_INFO_STR_950.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(COMPILE_INFO_STR_950.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    map<string, string> soc_version_infos = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}};
    map<string, string> npuarchs = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}, {"NpuArch", "3510"}};
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DBackpropFilterV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&fmap_shape, &filter_sizes, &out_backprop_shape})
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(0))
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();
    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);

    Ops::NN::Conv::Conv3DBackpropFilterV2StreamKTiling tiling(tiling_context);
    tiling.platformInfo_.l1_size = 0;
    tiling.dtypeByte_ = 2;
    tiling.blockTiling_.streamkType = 2;
    tiling.blockTiling_.coreStreamK = 8;
    tiling.blockTiling_.coreBindDirection = 1;
    tiling.blockTiling_.stepKa = 2;
    tiling.blockTiling_.stepKb = 2;
    tiling.blockTiling_.dbL1A = 1;
    tiling.blockTiling_.dbL1B = 1;
    tiling.blockTiling_.blockBaseM = 128;
    tiling.blockTiling_.blockBaseN = 128;
    tiling.blockTiling_.blockBaseK = 128;
    tiling.blockTiling_.splitWo = 64;
    tiling.blockTiling_.splitWi = 64;
    tiling.runInfo_.wo = 64;
    tiling.runInfo_.kh = 1;
    tiling.runInfo_.kw = 1;
    tiling.runInfo_.stride_h = 1;
    tiling.runInfo_.stride_w = 1;
    tiling.runInfo_.dilation_h = 1;
    tiling.runInfo_.dilation_w = 1;

    tiling.AdjustStepKForL1(2048, 64, 3, 4);

    EXPECT_EQ(tiling.blockTiling_.streamkType, 0U);
    EXPECT_EQ(tiling.blockTiling_.coreStreamK, 0U);
    EXPECT_EQ(tiling.blockTiling_.coreBindDirection, 1U);
    EXPECT_EQ(tiling.blockTiling_.singleCoreK, 2048U);
    EXPECT_EQ(tiling.blockTiling_.blockBaseK, 64U);
    EXPECT_EQ(tiling.blockTiling_.stepKa, 3U);
    EXPECT_EQ(tiling.blockTiling_.stepKb, 4U);
}

// 知识库命中路径。UT 环境没有 runtime_kb，QueryBank 不会成功，TranslateTunerTiling 无法经正常的 tiling 入口进入，
// 这里直接构造知识库的 tiling 结构体来驱动转换函数。
TEST(Conv3DBackpropFilterV2StreamKUnitTest, translateTunerTilingWhenKnowledgeBankHit)
{
    gert::StorageShape filterSizes = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    gert::StorageShape outBackpropShape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    gert::StorageShape fmapShape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    std::vector<gert::StorageShape> outputShapes(1, {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}});
    std::vector<void*> outputShapesRef(1, &outputShapes[0]);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STR_950.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(COMPILE_INFO_STR_950.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    map<string, string> socVersionInfos = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}};
    map<string, string> npuarchs = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}, {"NpuArch", "3510"}};
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingDataCap = gert::TilingData::CreateCap(2048);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DBackpropFilterV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&fmapShape, &filterSizes, &outBackpropShape})
                      .OutputShapes(outputShapesRef)
                      .PlatformInfo(reinterpret_cast<void*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(0))
                      .CompileInfo(&compileInfo)
                      .Workspace(workspace)
                      .TilingData(tilingDataCap.get())
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);

    Ops::NN::Conv::Conv3DBackpropFilterV2StreamKTiling tiling(tilingContext);
    tiling.platformInfo_.core_num = 32;
    // runInfo_：TranslateRunInfoData 读取的形状与属性（成员没有默认值，逐个赋值）
    tiling.runInfo_.batch = 2;
    tiling.runInfo_.co = 8;
    tiling.runInfo_.ci = 4;
    tiling.runInfo_.dout = 1;
    tiling.runInfo_.wo = 4;
    tiling.runInfo_.ho = 4;
    tiling.runInfo_.wi = 6;
    tiling.runInfo_.hi = 6;
    tiling.runInfo_.di = 1;
    tiling.runInfo_.kw = 3;
    tiling.runInfo_.kh = 3;
    tiling.runInfo_.kd = 1;
    tiling.runInfo_.stride_w = 1;
    tiling.runInfo_.stride_h = 1;
    tiling.runInfo_.stride_d = 1;
    tiling.runInfo_.pad_l = 1;
    tiling.runInfo_.pad_r = 1;
    tiling.runInfo_.pad_u = 1;
    tiling.runInfo_.pad_d = 1;
    tiling.runInfo_.pad_f = 1;
    tiling.runInfo_.pad_b = 1;
    tiling.runInfo_.dilation_w = 1;
    tiling.runInfo_.dilation_h = 1;
    tiling.runInfo_.dilation_d = 1;
    tiling.runInfo_.groups = 1;
    tiling.runInfo_.hf32Flag = 0;

    // 知识库里的 tiling 结果（成员没有默认值，逐个赋值）
    auto tuner = std::make_shared<tuningtiling::Conv3DBackpropFilterTunerTiling>();
    tuner->cin1G = 1;
    tuner->cout1G = 1;
    tuner->realGroup = 1;
    tuner->channelSize = 16;
    tuner->al0Pbuffer = 2;
    tuner->bl0Pbuffer = 2;
    tuner->cl0Pbuffer = 1;
    tuner->al1Pbuffer = 2;
    tuner->bl1Pbuffer = 2;
    tuner->baseM = 144;
    tuner->baseK = 32;
    tuner->baseN = 64;
    tuner->m0 = 16;
    tuner->k0 = 16;
    tuner->n0 = 16;
    tuner->stepKa = 3;
    tuner->stepKb = 4;
    tuner->iterateOrder = 0;
    tuner->bl1Bound = 21504;
    tuner->al1Bound = 48384;
    tuner->singleCoreCout = 144;
    tuner->singleCoreHo = 4;
    tuner->splitWo = 4;
    tuner->singleCoreCin = 16;
    tuner->singleCoreBatchDout = 2;
    tuner->streamkType = 1;
    tuner->coreNum = 0;
    tuner->singleCoreM = 144;
    tuner->singleCoreN = 64;
    tuner->singleCoreK = 16;
    tuner->isSplitKernelHW = false;
    tuner->groupEnlarge = false;
    tuner->coreBindDirection = 1;
    tuningtiling::TuningTilingDefPtr tuningTiling = tuner;

    ASSERT_TRUE(tiling.TranslateTunerTiling(tuningTiling));
    const auto& dwt = tiling.tilingData_.dwTiling;
    // 形状与属性来自 runInfo_
    EXPECT_EQ(dwt.batch, 2U);
    EXPECT_EQ(dwt.cout, 8U);
    EXPECT_EQ(dwt.cin, 4U);
    EXPECT_EQ(dwt.hi, 6U);
    EXPECT_EQ(dwt.wi, 6U);
    EXPECT_EQ(dwt.ho, 4U);
    EXPECT_EQ(dwt.wo, 4U);
    EXPECT_EQ(dwt.hk, 3U);
    EXPECT_EQ(dwt.wk, 3U);
    EXPECT_EQ(dwt.padLeft, 1U);
    EXPECT_EQ(dwt.padFront, 1U);
    EXPECT_EQ(dwt.strideH, 1U);
    EXPECT_EQ(dwt.dilationW, 1U);
    EXPECT_EQ(dwt.group, 1);
    EXPECT_EQ(dwt.hf32Flag, 0);
    // 基本块与缓冲参数来自知识库
    EXPECT_EQ(dwt.cin1G, 1U);
    EXPECT_EQ(dwt.bl1Bound, 21504U);
    EXPECT_EQ(dwt.al1Bound, 48384U);
    EXPECT_EQ(dwt.channelSize, 16);
    EXPECT_EQ(dwt.al0Pbuffer, 2);
    EXPECT_EQ(dwt.bl0Pbuffer, 2);
    EXPECT_EQ(dwt.cl0Pbuffer, 1);
    EXPECT_EQ(dwt.al1Pbuffer, 2);
    EXPECT_EQ(dwt.bl1Pbuffer, 2);
    EXPECT_EQ(dwt.baseM, 144);
    EXPECT_EQ(dwt.baseK, 32);
    EXPECT_EQ(dwt.baseN, 64);
    EXPECT_EQ(dwt.m0, 16);
    EXPECT_EQ(dwt.k0, 16);
    EXPECT_EQ(dwt.n0, 16);
    EXPECT_EQ(dwt.stepKa, 3);
    EXPECT_EQ(dwt.stepKb, 4);
    EXPECT_EQ(dwt.iterateOrder, 0);
    EXPECT_EQ(dwt.singleCoreCout, 144);
    EXPECT_EQ(dwt.singleCoreHo, 4U);
    EXPECT_EQ(dwt.splitWo, 4U);
    EXPECT_EQ(dwt.singleCoreCin, 16);
    EXPECT_EQ(dwt.singleCoreBatchDout, 2U);
    EXPECT_EQ(dwt.streamkType, 1);
    EXPECT_EQ(dwt.singleCoreM, 144);
    EXPECT_EQ(dwt.singleCoreN, 64U);
    EXPECT_EQ(dwt.singleCoreK, 16U);
    // 知识库里的 coreNum 为 0 时，取平台核数
    EXPECT_EQ(dwt.coreNum, 32);
    EXPECT_EQ(tiling.blockTiling_.coreBindDirection, 1U);
    EXPECT_FALSE(tiling.blockTiling_.isSplitKernelHW);
    EXPECT_FALSE(tiling.blockTiling_.groupEnlarge);

    // 知识库里的 coreNum 非 0 时直接使用
    tuner->coreNum = 24;
    ASSERT_TRUE(tiling.TranslateTunerTiling(tuningTiling));
    EXPECT_EQ(tiling.tilingData_.dwTiling.coreNum, 24);

    // 空指针
    tuningtiling::TuningTilingDefPtr nullTiling = nullptr;
    EXPECT_FALSE(tiling.TranslateTunerTiling(nullTiling));
}

// 构造 kernel 侧单元测试使用的 TilingContext (950 平台, NCDHW) 并执行回调; 各 holder 在本函数作用域内保持有效
template <typename Func>
static void WithStreamKUnitTestContext(std::initializer_list<int64_t> fmapShape,
                                       std::initializer_list<int64_t> dedyShape,
                                       std::initializer_list<int64_t> filterShape, ge::DataType dtype, Func&& callback)
{
    gert::StorageShape filterSizes = {filterShape, filterShape};
    gert::StorageShape outBackpropShape = {dedyShape, dedyShape};
    gert::StorageShape fmapStorage = {fmapShape, fmapShape};
    std::vector<gert::StorageShape> outputShapes(1, {filterShape, filterShape});
    std::vector<void*> outputShapesRef(1, &outputShapes[0]);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STR_950.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(COMPILE_INFO_STR_950.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    map<string, string> socVersionInfos = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}};
    map<string, string> npuArchs = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}, {"NpuArch", "3510"}};
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuArchs);
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DBackpropFilterV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingDataCap = gert::TilingData::CreateCap(2048);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DBackpropFilterV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&fmapStorage, &filterSizes, &outBackpropShape})
                      .OutputShapes(outputShapesRef)
                      .PlatformInfo(reinterpret_cast<void*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, dtype, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")}})
                      .DeterministicInfo(reinterpret_cast<int32_t*>(0))
                      .CompileInfo(&compileInfo)
                      .Workspace(workspace)
                      .TilingData(tilingDataCap.get())
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    callback(tilingContext);
}

// batch * dout 方向的单核分块数可达 2^32：32 个核、16 个尾块时每个尾块分到 2 个核，
// batch = 131072、dout = 65536 时每核分块为 2^33 / 2 = 2^32。
// dwTiling.singleCoreBatchDout 若收窄为 32 位会变成 0，而 kernel 的 CalcStreamK 会用它作除数。
TEST(Conv3DBackpropFilterV2StreamKUnitTest, singleCoreBatchDoutKeepsUint64Range)
{
    WithStreamKUnitTestContext(
        {131072, 16, 65536, 16, 16}, {131072, 4096, 65536, 14, 14}, {4096, 16, 1, 3, 3}, ge::DT_FLOAT,
        [&](gert::TilingContext* tilingContext) {
            auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DBackpropFilterV2");
            ASSERT_NE(opImpl, nullptr);
            ASSERT_EQ(opImpl->tiling(tilingContext), ge::GRAPH_SUCCESS);
            const auto* tilingData = tilingContext->GetRawTilingData();
            ASSERT_EQ(tilingData->GetDataSize(), sizeof(AscendC::conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData));
            const auto& dwt = reinterpret_cast<const AscendC::conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData*>(
                                  tilingData->GetData())
                                  ->dwTiling;
            // M = 4096 分成 16 个基本块，每个尾块分到 2 个核，按 batch * dout 方向切分
            EXPECT_EQ(dwt.coreNum, 32);
            EXPECT_EQ(dwt.streamkType, 1);
            EXPECT_EQ(dwt.singleCoreBatchDout, static_cast<uint64_t>(1) << 32);
        });
}

INSTANTIATE_TEST_CASE_P(CONV3DDW950, Conv3DBackpropFilterV2TilingRunTime3, testing::ValuesIn(cases_params_950));

} // namespace
