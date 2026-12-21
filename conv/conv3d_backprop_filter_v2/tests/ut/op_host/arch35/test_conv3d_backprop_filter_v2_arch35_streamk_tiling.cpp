/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_filter_v2_arch35_streamk_tiling.cpp
 * \brief 小shape通用核间切K模板（TPL_SMALL_SHAPE_STREAMK）tiling UT：覆盖大K满核切K、
 *        960准入翻转与知识库命中三场景。harness与小shape模板UT（#19435）同构复制（小shape模板UT零改动）。
 */
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/stat.h>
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
#include "../../../../../../common/src/op_host/bank_mgr/configuration.h"
#include "../../../../../../common/src/op_host/bank_mgr/runtime_bank_manager.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "../../../../op_host/op_tiling/arch35/conv3d_backprop_filter_v2_stream_k_tiling.h"
#include "../../../../op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.h"
#include "../../../../op_host/op_tiling/common/conv_backprop_filter_tuning_tiling.h"
#include "../../../../op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h"

using namespace std;
using namespace ge;
namespace {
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

const string COMPILE_INFO_STR_120_CORE = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 120,
                          "cube_core_cnt": 120, "vector_core_cnt": 240, "core_type_list": "CubeCore,VectorCore"}
                          })";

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
    // enable_hf32属性（fp32输入+enable_hf32=hf32路径）；默认false
    bool enable_hf32 = false;
};

class Conv3DBpFilterV2StreamKTilingRunTime : public testing::TestWithParam<Conv3DBpFilterV2TilingTestParam> {};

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
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enable_hf32)},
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

TEST_P(Conv3DBpFilterV2StreamKTilingRunTime, streamk_general_cases) { TestOneParamCase(GetParam()); }

// 960（DAV_9201）小shape准入用例（与小shape模板#19435同名用例同shape、soc切换9201）：
// 大K准入按每核份额泛化后按HWOUT/BATCHDOUT切K进通用切K模板（N>2）
Conv3DBpFilterV2TilingTestParam streamk_cases_params_950[] = {
    // Magvit2 bs16 大K单基本块（totalCnt=1, K=bd*howo=262144>65536）：大K准入泛化后按
    // HWOUT切K进小shape通用切K模板（每核累加bd*singleCoreK<=阈值），32核下N=32分满核
    {"magvit2_bs16_c64_ci3_k3x3_s1p1_fullcore_k_deterministic",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {16, 3, 1, 128, 128},
     {16, 3, 1, 128, 128},
     {64, 3, 1, 3, 3},
     {64, 3, 1, 3, 3},
     {16, 64, 1, 128, 128},
     {16, 64, 1, 128, 128},
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::DT_BF16,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     "VALID",
     1,
     true,
     true,
     32,
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2）
     "16 0 16 3 64 3 64 1 128 128 1 128 128 1 3 3 1 1 1 0 1 1 1 1 1 1 16384 35840 4 128 144 "
     "512 65537 7340096 4194448 1048640 34603040 33686018 84938768 33554437 0 0 "},

    // 960准入变体（与小shape模板#19435同名用例同shape/期望tiling_data，soc由3510切9201）：
    // 大K准入按每核份额泛化后自然翻转进通用切K模板，tiling_data与stream_k口径一致仅key刷新
    {"conv_stdit_01_fp16_streamk",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "9 0 33 4 1152 4 1152 1 16 16 1 32 32 1 2 2 1 2 2 0 0 0 0 1 1 1 21504 48384 16 16 64 "
     "256 65537 7340176 9437248 1048720 34603040 33686018 51384336 16777475 0 0 "},
    {"conv_NCDHW_vqvae_streamk_deterministic",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "5 0 1 128 128 128 128 17 64 64 17 129 129 1 3 3 1 2 2 0 0 0 0 1 1 1 35088 65536 64 64 "
     "144 4096 65537 4194432 8388752 1048704 34603040 33686018 135270416 16777224 0 0 "},
    {"aclnnConvolutionBackward_bf16_NCDHW_convPlan1_000002_streamk_deterministic",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "4 0 1 128 256 128 256 4 64 64 4 64 64 1 1 1 1 1 1 0 0 0 0 1 1 1 16384 32768 2 64 128 "
     "128 65537 4194560 16777344 8388864 34603040 33686018 34607120 33554690 0 0 "},
    {"aclnnConvolutionBackward_3DDW_conv_bfloat16_NCDHW_net_ID4403_0002_streamk_deterministic",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "8 0 2 4 1152 4 1152 16 17 23 16 34 46 1 2 2 1 2 2 0 0 0 0 1 1 1 30912 64512 17 23 64 "
     "391 65537 7340176 9437248 1048720 34603040 33686018 68161552 16777476 0 0 "},
    {"aclnnConvolutionBackward_3DDW_DilationMin_streamk",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "1 0 1 1 1 1 1 1 11 11 1 12 12 1 2 2 1 1 1 0 0 0 0 1 1 1 768 256 1 11 64 11 65537 "
     "1048592 1048640 1048592 34603040 33686018 17829904 33554433 0 0 "},
    {"aclnnConvolutionBackward_3DDW_DilationMax_streamk",
     "9201",
     "9201",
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
     3, // 大K准入泛化：切K进小shape通用切K模板（N>2），key=TPL_SMALL_SHAPE_STREAMK槽位,
     "1 0 1 1 1 1 1 1 11 11 1 12 12 1 2 2 1 1 1 0 0 0 0 1 1 1 768 256 1 11 64 11 65537 "
     "1048592 1048640 1048592 34603040 33686018 17829904 33554433 0 0 "},
    {"aclnnConvolutionBackward_3DDW_AdjustSmallBlock_streamk",
     "9201",
     "9201",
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
     0, // fp32不切K路径被拒（该shape无切K），回退stream_k
     "16 0 32 1024 1024 1024 1024 1 14 14 1 14 14 1 1 1 1 1 1 0 0 0 0 1 1 1 28672 24576 14 "
     "14 256 196 65537 2097408 16777472 16777472 34078756 33685762 51382288 16777219 0 0 "},

    // fp32准入（仅N>2通用切K模板承接）：非3x3核（2x2）+N>2，预期进通用切K模板
    {"aclnnConvolutionBackward_3DDW_DilationMin_fp32_streamk",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 1, 1, 12, 12},
     {1, 1, 1, 12, 12},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 2, 2},
     {1, 1, 1, 6, 6},
     {1, 1, 1, 6, 6},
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
     false, // fp32小shape在优先级0基本块模板即L1超限失败，整链tiling FAILED（小shape模板既有行为）
     0,
     0,
     ""},

    // 纯fp32+3x3门禁（kh=kw=3且非hf32）：拦截回退（tiling_data与小shape模板同名用例的stream_k口径同构）
    {"ss_fp32_stepk7_pads0_3x3_gate_fallback",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 128, 2, 42, 18},
     {1, 128, 2, 42, 18},
     {512, 128, 2, 3, 3},
     {512, 128, 2, 3, 3},
     {1, 512, 1, 40, 16},
     {1, 512, 1, 40, 16},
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
     0,
     true,
     true,
     32,
     0, // 纯fp32+3x3门禁拦截（shape无切K，fp32在不切K分支被拒）→stream_k
     "1 0 1 128 512 128 512 1 40 16 2 42 18 2 3 3 1 1 1 0 0 0 0 1 1 1 4608 57344 40 16 144 "
     "640 65537 2097408 16777360 1048832 34078752 33685762 118491152 7 0 0 "},
};

// hf32准入（fp32输入+enable_hf32，3x3不受门禁）：切K shape（magvit2，totalCnt=1/N=32）进通用切K模板
TEST_F(Conv3DBpFilterV2StreamKTilingRunTime, magvit2_fp32_hf32_streamk)
{
    static Conv3DBpFilterV2TilingTestParam param = {
        "magvit2_fp32_hf32_streamk",
        "9201",
        "9201",
        COMPILE_INFO_STR_950,
        {16, 3, 1, 128, 128},
        {16, 3, 1, 128, 128},
        {64, 3, 1, 3, 3},
        {64, 3, 1, 3, 3},
        {16, 64, 1, 128, 128},
        {16, 64, 1, 128, 128},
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
        "VALID",
        1,
        true,
        true,
        32,
        3, // hf32豁免3x3门禁：N=32切K进通用切K模板（fp32 b32口径tiling参数）
        "16 0 16 3 64 3 64 1 128 128 1 128 128 1 3 3 1 1 1 0 1 1 1 1 1 1 10240 24576 4 128 "
        "144 512 65537 3145792 4194448 1048640 34078752 33686018 135268368 33619976 0 0 "};
    param.enable_hf32 = true;
    TestOneParamCase(param);
}

// 纯fp32+3x3门禁（切K shape，magvit2 3x3）：N>2分支内3x3门禁拦截→stream_k
TEST_F(Conv3DBpFilterV2StreamKTilingRunTime, magvit2_fp32_3x3_gate_fallback)
{
    static Conv3DBpFilterV2TilingTestParam param = {
        "magvit2_fp32_3x3_gate_fallback",
        "9201",
        "9201",
        COMPILE_INFO_STR_950,
        {16, 3, 1, 128, 128},
        {16, 3, 1, 128, 128},
        {64, 3, 1, 3, 3},
        {64, 3, 1, 3, 3},
        {16, 64, 1, 128, 128},
        {16, 64, 1, 128, 128},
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
        "VALID",
        1,
        true,
        true,
        32,
        2048, // 纯fp32+3x3门禁拦截：N>2分支拒绝后由winograd承接（优先级9）
        "1 0 16 3 64 3 64 1 128 128 1 128 128 1 3 3 1 1 1 0 1 1 1 1 1 1 48 65536 1 512 128 "
        "128 65537 8388736 8388736 1048704 34078752 16843010 17827856 16777217 0 0 "};
    TestOneParamCase(param);
}

INSTANTIATE_TEST_CASE_P(CONV3DDW950STREAMK, Conv3DBpFilterV2StreamKTilingRunTime,
                        testing::ValuesIn(streamk_cases_params_950));

// 120核（TTK仿真上报环境）：Magvit2 bs16大K单基本块（totalCnt=1, K=262144）按HWOUT切K
// singleCoreK=Ceil(128/120)*128=256分满可用切分N=64，blockDim=N*totalCnt=64且每核累加
// bd*singleCoreK=16*256=4096<=65536，key锁定小shape通用切K模板满核行为
TEST_F(Conv3DBpFilterV2StreamKTilingRunTime, magvit2_fullcore_k_120core)
{
    static const Conv3DBpFilterV2TilingTestParam param = {
        "magvit2_fullcore_k_120core",
        "9201",
        "9201",
        COMPILE_INFO_STR_120_CORE,
        {16, 3, 1, 128, 128},
        {16, 3, 1, 128, 128},
        {64, 3, 1, 3, 3},
        {64, 3, 1, 3, 3},
        {16, 64, 1, 128, 128},
        {16, 64, 1, 128, 128},
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::DT_BF16,
        {1, 1, 1, 1, 1},
        {0, 0, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        1,
        "NCDHW",
        "VALID",
        1,
        true,
        true,
        64,
        3, // 大K准入泛化：切K进小shape通用切K模板（N>2）
        "16 0 16 3 64 3 64 1 128 128 1 128 128 1 3 3 1 1 1 0 1 1 1 1 1 1 12288 21504 2 128 "
        "144 256 65537 7340096 4194448 1048640 34603128 33686018 51384336 33554435 0 0 "};
    TestOneParamCase(param);
}

// 小shape模板知识库支持（含通用切K）：命中KB后tiling与kernel模板完全由KB条目决定，
// GetTilingKey/GetWorkspaceSize须与stream_k模板口径一致（UT环境无bank，直接驱动知识库翻译与命中态）
TEST(Conv3DBackpropFilterV2StreamKUnitTest, smallShapeStreamKTilingFollowKnowledgeBank)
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

    Ops::NN::Conv::Conv3DBackpropFilterV2SmallShapeTiling tiling(tiling_context);
    tiling.runInfo_.batch = 4;
    tiling.runInfo_.co = 384;
    tiling.runInfo_.ci = 768;
    tiling.runInfo_.wo = 6;
    tiling.runInfo_.ho = 6;
    tiling.runInfo_.kw = 3;
    tiling.runInfo_.kh = 3;
    tiling.runInfo_.kd = 3;
    tiling.platformInfo_.npuArch = NpuArch::DAV_3510;
    tiling.platformInfo_.core_num = 32;
    tiling.platformInfo_.l0c_size = 262144;

    auto tuningTiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance("Conv3DBackpropFilterV2");
    ASSERT_NE(tuningTiling, nullptr);
    auto tuner = std::static_pointer_cast<tuningtiling::Conv3DBackpropFilterTunerTiling>(tuningTiling);
    ASSERT_NE(tuner, nullptr);
    tuner->coreNum = 0;
    tuner->baseM = 384;
    tuner->baseK = 16;
    tuner->baseN = 144;
    tuner->singleCoreM = 384;
    tuner->singleCoreN = 144;
    tuner->singleCoreK = 36;
    tuner->singleCoreBatchDout = 24;
    tuner->streamkType = 1;

    // 场景1：KB条目指向streamk kernel（coreBindDirection=TPL_STREAM_K且isSplitKernelHW=true）
    tuner->coreBindDirection = TPL_STREAM_K;
    tuner->isSplitKernelHW = true;
    tuner->groupEnlarge = false;
    ASSERT_TRUE(tiling.TranslateTunerTiling(tuningTiling));
    EXPECT_EQ(tiling.tilingData_.dwTiling.baseM, 384U);
    EXPECT_EQ(tiling.tilingData_.dwTiling.coreNum, 32U); // KB条目coreNum=0时回退平台核数
    EXPECT_EQ(tiling.tilingData_.dwTiling.streamkType, 1U);
    EXPECT_EQ(tiling.blockTiling_.coreBindDirection, static_cast<uint32_t>(TPL_STREAM_K));
    EXPECT_EQ(tiling.blockTiling_.isSplitKernelHW, true);
    tiling.blockTiling_.coreNum = 32; // DoOpTiling知识库命中分支的收尾状态
    tiling.isGetTilingFromRepo = true;
    EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(TPL_STREAM_K, 1, 0, TPL_WINOGRAD_DISABLE, 0));
    ASSERT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.context_->GetWorkspaceSizes(1)[0], 2UL * 32 * 262144);

    // 场景2：KB条目指向小shape模板kernel（coreBindDirection=TPL_SMALL_SHAPE且streamkType=0）
    tuner->coreBindDirection = TPL_SMALL_SHAPE;
    tuner->isSplitKernelHW = false;
    tuner->streamkType = 0;
    ASSERT_TRUE(tiling.TranslateTunerTiling(tuningTiling));
    EXPECT_EQ(tiling.blockTiling_.coreBindDirection, static_cast<uint32_t>(TPL_SMALL_SHAPE));
    EXPECT_EQ(tiling.blockTiling_.isSplitKernelHW, false);
    EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(TPL_SMALL_SHAPE, 0, 0, TPL_WINOGRAD_DISABLE, 0));
    // KB命中路径TranslateTuningData不回填blockTiling_.streamkType（保持成员默认值1），
    // workspace与stream_k模板KB命中行为一致：恒按streamk尾轮分配
    ASSERT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.context_->GetWorkspaceSizes(1)[0], 2UL * 32 * 262144);

    // 场景3：KB条目指向小shape通用切K模板（老STREAMK条目，HWOUT切K，N=Ceil(howo/singleCoreK)=3）
    tuner->coreBindDirection = TPL_SMALL_SHAPE_STREAMK;
    tuner->isSplitKernelHW = false;
    tuner->streamkType = 2;  // STREAMK_HWOUT
    tuner->singleCoreK = 12; // N = Ceil(6*6/12) = 3 >= SS_DET_WS_CORE_MIN，走workspace确定性归约
    ASSERT_TRUE(tiling.TranslateTunerTiling(tuningTiling));
    EXPECT_EQ(tiling.blockTiling_.coreBindDirection, static_cast<uint32_t>(TPL_SMALL_SHAPE_STREAMK));
    EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(TPL_SMALL_SHAPE_STREAMK, 0, 0, TPL_WINOGRAD_DISABLE, 0));
    ASSERT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.context_->GetWorkspaceSizes(1)[0], 2UL * 32 * 262144);

    // 场景4：非知识库路径N>2切K的workspace按l0c_size分配，l0c_size为0时拦截并返回失败
    tiling.isGetTilingFromRepo = false;
    tiling.blockTiling_.streamkType = Ops::NN::Conv::STREAMK_BATCHDOUT;
    tiling.blockTiling_.coreStreamK = 3;
    tiling.platformInfo_.l0c_size = 0;
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_FAILED);
}

// 知识库命中分支（DoOpTiling）：UT环境默认无bank，DoOpTiling的知识库命中分支无法进入。这里把
// TUNE_BANK_PATH指向临时仓库，让真实的Ops::NN::QueryBank按参数哈希命中，覆盖usedCoreNum回填
// （HWOUT/BATCHDOUT/小shape模板）与fp32小shape模板条目忽略。Configuration为进程级单例且仅在Initialize时
// 读取环境变量，设置与复原环境变量后各Finalize一次，保证本用例前后其他用例行为不变。
struct Conv3DBpFilterV2KbHitCase {
    const char* case_name;
    ge::DataType dtype;
    int64_t batch;
    int64_t ci;
    int64_t di;
    int64_t hi;
    int64_t wi;
    int64_t co;
    uint32_t coreBindDirection;
    uint32_t streamkType;
    uint64_t singleCoreBatchDout;
    uint64_t singleCoreK;
    uint64_t singleCoreM = 256; // 条目的singleCoreM/N，缺省与baseM/baseN一致
    uint64_t singleCoreN = 144;
};

// 均为3x3核、kd=1、VALID、stride 1、groups 1；知识库条目统一baseM=256/baseN=144/baseK=16
// streamkType: 0=NO_STREAMK_CALC, 1=STREAMK_BATCHDOUT, 2=STREAMK_HWOUT
static const Conv3DBpFilterV2KbHitCase kb_hit_cases[] = {
    {"kb960_streamk_hwout_restore", ge::DT_FLOAT16, 1, 64, 1, 5, 5, 16, TPL_SMALL_SHAPE_STREAMK, 2, 1, 3},
    {"kb960_streamk_batchdout_restore", ge::DT_FLOAT16, 8, 32, 1, 5, 5, 16, TPL_SMALL_SHAPE_STREAMK, 1, 2, 36},
    {"kb960_small_shape_restore", ge::DT_FLOAT16, 1, 48, 1, 5, 5, 16, TPL_SMALL_SHAPE, 0, 1, 36},
    {"kb960_fp32_small_shape_ignored", ge::DT_FLOAT, 1, 64, 1, 5, 5, 16, TPL_SMALL_SHAPE, 0, 1, 36},
    {"kb960_small_shape_split2_restore", ge::DT_FLOAT16, 4, 64, 1, 5, 5, 16, TPL_SMALL_SHAPE, 1, 2, 36},
    {"kb960_streamk_degenerate_ignored", ge::DT_FLOAT16, 4, 32, 1, 5, 5, 16, TPL_SMALL_SHAPE_STREAMK, 2, 1, 0},
    {"kb960_fp32_streamk_3x3_ignored", ge::DT_FLOAT, 2, 32, 1, 5, 5, 16, TPL_SMALL_SHAPE_STREAMK, 1, 1, 36},
    // 所需核数超过coreNum（N=40*totalCnt=1>32）：不截断blockDim，视为未命中回退常规准入
    {"kb960_streamk_corenum_overflow_ignored", ge::DT_FLOAT16, 40, 16, 1, 5, 5, 16, TPL_SMALL_SHAPE_STREAMK, 1, 1, 36},
    // 条目singleCoreM为0：无法计算基本块数，视为未命中回退常规准入
    {"kb960_small_shape_singlecorem_zero_ignored", ge::DT_FLOAT16, 1, 24, 1, 5, 5, 16, TPL_SMALL_SHAPE, 0, 1, 36, 0,
     144},
};

static nlohmann::json MakeKbRecord(const Conv3DBpFilterV2KbHitCase& c)
{
    const int32_t fmt = static_cast<int32_t>(ge::FORMAT_NCDHW);
    const int32_t dtypeBytes = static_cast<int32_t>(ge::GetSizeByDataType(c.dtype));
    nlohmann::json info;
    info["batch"] = c.batch;
    info["groups"] = 1;
    info["co"] = c.co;
    info["ci"] = c.ci;
    info["dout"] = c.di;
    info["wo"] = c.wi - 2;
    info["ho"] = c.hi - 2;
    info["wi"] = c.wi;
    info["hi"] = c.hi;
    info["di"] = c.di;
    info["kw"] = 3;
    info["kh"] = 3;
    info["kd"] = 1;
    info["stride_w"] = 1;
    info["stride_h"] = 1;
    info["stride_d"] = 1;
    info["pad_l"] = 0;
    info["pad_r"] = 0;
    info["pad_u"] = 0;
    info["pad_d"] = 0;
    info["pad_f"] = 0;
    info["pad_b"] = 0;
    info["dilation_w"] = 1;
    info["dilation_h"] = 1;
    info["dilation_d"] = 1;
    info["hf32Flag"] = 0;
    info["a_dtype"] = static_cast<int32_t>(c.dtype);
    info["b_dtype"] = static_cast<int32_t>(c.dtype);
    info["c_dtype"] = static_cast<int32_t>(ge::DT_FLOAT);
    info["a_dtype_bytes"] = dtypeBytes;
    info["b_dtype_bytes"] = dtypeBytes;
    info["c_dtype_bytes"] = 4;
    info["fmapFormat"] = fmt;
    info["dedyFormat"] = fmt;
    info["filterFormat"] = fmt;

    nlohmann::json knowledge;
    knowledge["cin1G"] = c.ci;
    knowledge["cout1G"] = c.co;
    knowledge["realGroup"] = 1;
    knowledge["channelSize"] = 16;
    knowledge["al0Pbuffer"] = 2;
    knowledge["bl0Pbuffer"] = 2;
    knowledge["cl0Pbuffer"] = 2;
    knowledge["al1Pbuffer"] = 2;
    knowledge["bl1Pbuffer"] = 2;
    knowledge["baseM"] = 256;
    knowledge["baseK"] = 16;
    knowledge["baseN"] = 144;
    knowledge["m0"] = 16;
    knowledge["k0"] = 16;
    knowledge["n0"] = 16;
    knowledge["stepKa"] = 1;
    knowledge["stepKb"] = 1;
    knowledge["iterateOrder"] = 0;
    knowledge["bl1Bound"] = 2304;
    knowledge["al1Bound"] = 4096;
    knowledge["singleCoreCout"] = 16;
    knowledge["singleCoreHo"] = 1;
    knowledge["splitWo"] = c.wi - 2;
    knowledge["singleCoreCin"] = 16;
    knowledge["singleCoreBatchDout"] = c.singleCoreBatchDout;
    knowledge["streamkType"] = c.streamkType;
    knowledge["coreNum"] = 0;
    knowledge["singleCoreM"] = c.singleCoreM;
    knowledge["singleCoreN"] = c.singleCoreN;
    knowledge["singleCoreK"] = c.singleCoreK;
    knowledge["isSplitKernelHW"] = false;
    knowledge["groupEnlarge"] = false;
    knowledge["coreBindDirection"] = c.coreBindDirection;
    for (int32_t i = 1; i <= 8; i++) {
        knowledge["reservedParam" + std::to_string(i)] = 0;
    }

    nlohmann::json record;
    record["id"] = 0;
    record["info_dict"] = info;
    record["knowledge"] = knowledge;
    record["op"] = "Conv3DBackpropFilterV2";
    record["version"] = 0;
    return record;
}

// 与kb_hit_cases一一对应（形状/dtype须一致，知识库按参数哈希匹配）；
// 形状成员为initializer_list，须如既有用例以字面量静态聚合初始化
static const Conv3DBpFilterV2TilingTestParam kb_hit_params[] = {
    {"kb960_streamk_hwout_restore",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 64, 1, 5, 5},
     {1, 64, 1, 5, 5},
     {16, 64, 1, 3, 3},
     {16, 64, 1, 3, 3},
     {1, 16, 1, 3, 3},
     {1, 16, 1, 3, 3},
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
     true,
     12,
     3,
     "1 0 1 64 16 64 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 2304 4096 1 3 144 "
     "3 65537 1048832 1048720 1048832 34603040 33686018 17829904 33554433 0 0 "},
    {"kb960_streamk_batchdout_restore",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {8, 32, 1, 5, 5},
     {8, 32, 1, 5, 5},
     {16, 32, 1, 3, 3},
     {16, 32, 1, 3, 3},
     {8, 16, 1, 3, 3},
     {8, 16, 1, 3, 3},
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
     true,
     8,
     3,
     "2 0 8 32 16 32 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 2304 4096 1 3 144 "
     "36 65537 1048832 1048720 1048832 34603040 33686018 17829904 16777217 0 0 "},
    {"kb960_small_shape_restore",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 48, 1, 5, 5},
     {1, 48, 1, 5, 5},
     {16, 48, 1, 3, 3},
     {16, 48, 1, 3, 3},
     {1, 16, 1, 3, 3},
     {1, 16, 1, 3, 3},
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
     true,
     3,
     1,
     "1 0 1 48 16 48 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 2304 4096 1 3 144 "
     "36 65537 1048832 1048720 1048832 34603040 33686018 17829904 1 0 0 "},
    {"kb960_fp32_small_shape_ignored",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 64, 1, 5, 5},
     {1, 64, 1, 5, 5},
     {16, 64, 1, 3, 3},
     {16, 64, 1, 3, 3},
     {1, 16, 1, 3, 3},
     {1, 16, 1, 3, 3},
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
     0,
     true,
     true,
     32,
     264192,
     "1 0 1 64 16 64 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 48 65536 42 512 "
     "128 128 65537 8388736 8388736 1048704 34078752 16843010 17827856 16777217 "
     "0 0 "},
    {"kb960_small_shape_split2_restore",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {4, 64, 1, 5, 5},
     {4, 64, 1, 5, 5},
     {16, 64, 1, 3, 3},
     {16, 64, 1, 3, 3},
     {4, 16, 1, 3, 3},
     {4, 16, 1, 3, 3},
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
     true,
     8,
     1,
     "2 0 4 64 16 64 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 2304 4096 1 3 144 "
     "36 65537 1048832 1048720 1048832 34603040 33686018 17829904 16777217 0 0 "},
    {"kb960_streamk_degenerate_ignored",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {4, 32, 1, 5, 5},
     {4, 32, 1, 5, 5},
     {16, 32, 1, 3, 3},
     {16, 32, 1, 3, 3},
     {4, 16, 1, 3, 3},
     {4, 16, 1, 3, 3},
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
     true,
     8,
     3,
     "1 0 4 32 16 32 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 720 256 3 3 144 "
     "9 65537 1048592 1048720 1048592 34603040 33686018 17829904 16777217 0 0 "},
    {"kb960_fp32_streamk_3x3_ignored",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {2, 32, 1, 5, 5},
     {2, 32, 1, 5, 5},
     {16, 32, 1, 3, 3},
     {16, 32, 1, 3, 3},
     {2, 16, 1, 3, 3},
     {2, 16, 1, 3, 3},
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
     0,
     true,
     true,
     32,
     264192,
     "1 0 2 32 16 32 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 48 65536 42 512 "
     "128 128 65537 8388736 8388736 1048704 34078752 16843010 17827856 16777217 "
     "0 0 "},
    {"kb960_streamk_corenum_overflow_ignored",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {40, 16, 1, 5, 5},
     {40, 16, 1, 5, 5},
     {16, 16, 1, 3, 3},
     {16, 16, 1, 3, 3},
     {40, 16, 1, 3, 3},
     {40, 16, 1, 3, 3},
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
     true,
     20,
     3,
     "2 0 40 16 16 16 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 720 256 3 3 144 "
     "9 65537 1048592 1048720 1048592 34603040 33686018 17829904 16777217 0 0 "},
    {"kb960_small_shape_singlecorem_zero_ignored",
     "9201",
     "9201",
     COMPILE_INFO_STR_950,
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {16, 24, 1, 3, 3},
     {16, 24, 1, 3, 3},
     {1, 16, 1, 3, 3},
     {1, 16, 1, 3, 3},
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
     true,
     6,
     3,
     "1 0 1 24 16 24 16 1 3 3 1 5 5 1 3 3 1 1 1 0 0 0 0 1 1 1 720 256 1 3 144 "
     "3 65537 1048592 1048720 1048592 34603040 33686018 17829904 33554433 0 0 "},
};

class Conv3DBpFilterV2KbHitTest : public testing::Test {
protected:
    static constexpr const char* KB_SOC = "9201";
    static constexpr uint32_t KB_CORE_NUM = 32; // 与kb_hit_params所用compile_info的CORE_NUM一致
    static std::string kb_root_;

    // RuntimeBankManager按“soc+core_num+算子”缓存库对象且无复位接口：其他用例可能已在默认路径下
    // 为同一key登记过（空）库，使后续查询不再重新加载；这里清除该登记，令下一次查询按
    // TUNE_BANK_PATH重新加载，用例结束后同样清除以恢复原状
    static void ForgetCachedBank()
    {
        RuntimeKb::RuntimeBankManager::Instance().bank_id_.erase(std::string(KB_SOC) + std::to_string(KB_CORE_NUM) +
                                                                 "Conv3DBackpropFilterV2");
    }

    static void SetUpTestSuite()
    {
        char root[] = "/tmp/conv3dbp_v2_kb_XXXXXX";
        ASSERT_NE(mkdtemp(root), nullptr);
        kb_root_ = root;
        const std::string soc_dir = kb_root_ + "/" + KB_SOC;
        const std::string bank_dir = soc_dir + "/unified_bank";
        ASSERT_EQ(mkdir(soc_dir.c_str(), 0750), 0);
        ASSERT_EQ(mkdir(bank_dir.c_str(), 0750), 0);
        const std::string bank_file = bank_dir + "/" + KB_SOC + "_" + std::to_string(KB_CORE_NUM) +
                                      "_AiCore_Conv3DBackpropFilterV2_runtime_kb.json";
        std::ofstream ofs(bank_file, std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        for (const Conv3DBpFilterV2KbHitCase& c : kb_hit_cases) {
            ofs << MakeKbRecord(c).dump() << std::endl;
        }
        ofs.close();
        ASSERT_EQ(chmod(bank_file.c_str(), 0640), 0);
        ASSERT_EQ(setenv("TUNE_BANK_PATH", kb_root_.c_str(), 1), 0);
        RuntimeKb::Configuration::Instance().Finalize();
        ForgetCachedBank();
    }

    static void TearDownTestSuite()
    {
        ASSERT_EQ(unsetenv("TUNE_BANK_PATH"), 0);
        RuntimeKb::Configuration::Instance().Finalize();
        ForgetCachedBank();
        std::error_code ec;
        std::filesystem::remove_all(kb_root_, ec);
    }
};

std::string Conv3DBpFilterV2KbHitTest::kb_root_;

TEST_F(Conv3DBpFilterV2KbHitTest, restoreUsedCoreNumFromKnowledgeBank)
{
    static_assert(sizeof(kb_hit_params) / sizeof(kb_hit_params[0]) == sizeof(kb_hit_cases) / sizeof(kb_hit_cases[0]),
                  "kb_hit_params and kb_hit_cases must stay aligned");
    for (const Conv3DBpFilterV2TilingTestParam& param : kb_hit_params) {
        TestOneParamCase(param);
    }
}

} // namespace
