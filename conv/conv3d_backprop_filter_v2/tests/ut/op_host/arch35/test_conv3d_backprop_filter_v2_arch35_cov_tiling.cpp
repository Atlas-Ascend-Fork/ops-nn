/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_filter_v2_arch35_tiling_cov.cpp
 * \brief coverage supplement cases for Conv3DBackpropFilterV2 arch35 tiling (stream_k / winograd /
 *        basic block shared branches)
 */
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "test_cube_util.h"
#include "../../../../op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.h"

using namespace std;
using namespace ge;

namespace {
struct Conv3DBpFilterV2CovParam {
    string case_name;
    string dtype; // "float16"/"bfloat16"/"float32"/"hifloat8"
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
    vector<int64_t> strides;
    vector<int64_t> pads;
    vector<int64_t> dilations;
    int64_t groups;
    string data_format;
    string padding;
    bool enable_hf32;
    bool tiling_result;
    std::vector<int64_t> output_padding{0, 0, 0, 0, 0};
    string soc_version = "3510"; // "3510" for 950, "9201" for 960
    ge::DataType xDtype = ge::DT_UNDEFINED;
    ge::DataType dedyDtype = ge::DT_UNDEFINED;
    ge::DataType yDtype = ge::DT_UNDEFINED;
    int64_t expect_tiling_key = -1;
    int64_t expect_block_dim = -1;
    string expect_tiling_data;
    int64_t expect_workspace = -1;
};

const string DW_COV_CI_950 = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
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

// 960 (DAV_9201/9202): 64 cube cores, C:V = 1:1
const string DW_COV_CI_960 = R"({"_pattern": "Conv3d_backprop_filter_v2", "tiling_type": "binary",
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

static ge::DataType DwCovDtype(const string& dtype)
{
    if (dtype == "bfloat16") {
        return ge::DT_BF16;
    }
    if (dtype == "float32") {
        return ge::DT_FLOAT;
    }
    if (dtype == "hifloat8") {
        return ge::DT_HIFLOAT8;
    }
    return ge::DT_FLOAT16;
}

static string DwCovTilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(data)[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

static void TestOneFilterCovCase(const Conv3DBpFilterV2CovParam& param)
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
    const string& compile_info_str = param.soc_version == "9201" || param.soc_version == "9202" ? DW_COV_CI_960 :
                                                                                                  DW_COV_CI_950;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    map<string, string> soc_version_infos = {{"SoC_version", param.soc_version},
                                             {"Short_SoC_version", param.soc_version}};
    map<string, string> npuarchs = {
        {"SoC_version", param.soc_version}, {"Short_SoC_version", param.soc_version}, {"NpuArch", param.soc_version}};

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
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto dtype = DwCovDtype(param.dtype);

    const ge::DataType xDtype = param.xDtype == ge::DT_UNDEFINED ? dtype : param.xDtype;
    const ge::DataType dedyDtype = param.dedyDtype == ge::DT_UNDEFINED ? dtype : param.dedyDtype;
    const ge::DataType yDtype = param.yDtype == ge::DT_UNDEFINED ? ge::DT_FLOAT : param.yDtype;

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
                      .NodeInputTd(0, xDtype, param.fmap_ori_format, param.fmap_format)
                      .NodeInputTd(1, ge::DT_INT32, param.filter_ori_format, param.filter_format)
                      .NodeInputTd(2, dedyDtype, param.out_backprop_ori_format, param.out_backprop_format)
                      .NodeOutputTd(0, yDtype, param.filter_ori_format, param.filter_format)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(0))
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
    std::cout << ">>>>>tilingKey=" << *tiling_key << " blockDim=" << *block_dim << std::endl;
    if (param.expect_tiling_key >= 0) {
        ASSERT_EQ(*tiling_key, static_cast<uint64_t>(param.expect_tiling_key));
    }
    if (param.expect_block_dim >= 0) {
        ASSERT_EQ(*block_dim, static_cast<uint32_t>(param.expect_block_dim));
    }
    if (!param.expect_tiling_data.empty()) {
        ASSERT_EQ(DwCovTilingData2Str(tiling_context->GetRawTilingData()), param.expect_tiling_data);
    }
    if (param.expect_workspace >= 0) {
        ASSERT_EQ(tiling_context->GetWorkspaceSizes(1)[0], static_cast<size_t>(param.expect_workspace));
    }
}

class Conv3DBpFilterV2CovSuite : public testing::TestWithParam<Conv3DBpFilterV2CovParam> {};

TEST_P(Conv3DBpFilterV2CovSuite, cov_cases) { TestOneFilterCovCase(GetParam()); }

static Conv3DBpFilterV2CovParam dw_cov_cases[] = {
    // exact replica of existing passing case conv_stdit_01_fp16 for infra sanity check
    Conv3DBpFilterV2CovParam{"cov_dw_replica_stdit01",
                             "float16",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true},
    // stream_k L91-L108: exceed L1 buffer size error path
    Conv3DBpFilterV2CovParam{"cov_dw_l1_exceed",
                             "float16",
                             {4, 512, 4, 128, 128},
                             {4, 512, 4, 128, 128},
                             {1024, 512, 4, 5, 5},
                             {1024, 512, 4, 5, 5},
                             {4, 1024, 4, 62, 62},
                             {4, 1024, 4, 62, 62},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 2, 2, 2, 2},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false},
    // kd=2: stream_k L72-L74 splitWo/splitWi + basic_block L267 nValue*=kd
    Conv3DBpFilterV2CovParam{"cov_dw_kd2",
                             "float16",
                             {4, 64, 6, 32, 32},
                             {4, 64, 6, 32, 32},
                             {128, 64, 2, 3, 3},
                             {128, 64, 2, 3, 3},
                             {4, 128, 3, 16, 16},
                             {4, 128, 3, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false},
    // small case baseN adjust: L163-L198 + L229-L231
    Conv3DBpFilterV2CovParam{"cov_dw_small_case_adjust",
                             "float16",
                             {1, 64, 1, 16, 16},
                             {1, 64, 1, 16, 16},
                             {2048, 64, 1, 3, 3},
                             {2048, 64, 1, 3, 3},
                             {1, 2048, 1, 8, 8},
                             {1, 2048, 1, 8, 8},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // batch dout select: L274-L276 BatchDout branch
    Conv3DBpFilterV2CovParam{"cov_dw_batch_dout",
                             "float16",
                             {32, 4, 8, 32, 32},
                             {32, 4, 8, 32, 32},
                             {1152, 4, 1, 2, 2},
                             {1152, 4, 1, 2, 2},
                             {32, 1152, 8, 16, 16},
                             {32, 1152, 8, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true},
    // stepK L1 adjust loop: L352-L378 (big cin forces stepK ladder)
    Conv3DBpFilterV2CovParam{"cov_dw_stepk_l1",
                             "float16",
                             {4, 512, 1, 64, 64},
                             {4, 512, 1, 64, 64},
                             {128, 512, 1, 3, 3},
                             {128, 512, 1, 3, 3},
                             {4, 128, 1, 64, 64},
                             {4, 128, 1, 64, 64},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // groups=2: basic_block L185-L186 disableGroupEnlarge branch
    Conv3DBpFilterV2CovParam{"cov_dw_groups2",
                             "float16",
                             {8, 64, 1, 32, 32},
                             {8, 64, 1, 32, 32},
                             {256, 64, 1, 3, 3},
                             {256, 64, 1, 3, 3},
                             {8, 128, 1, 16, 16},
                             {8, 128, 1, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             2,
                             "NCDHW",
                             "",
                             false,
                             false},
    // fp32 dtype: dtypeByte != FLOAT branches
    Conv3DBpFilterV2CovParam{"cov_dw_fp32",
                             "float32",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true},
    // bf16 dtype variant
    Conv3DBpFilterV2CovParam{"cov_dw_bf16",
                             "bfloat16",
                             {16, 32, 1, 64, 64},
                             {16, 32, 1, 64, 64},
                             {256, 32, 1, 3, 3},
                             {256, 32, 1, 3, 3},
                             {16, 256, 1, 32, 32},
                             {16, 256, 1, 32, 32},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // kernel 3x3 with odd alignment: basic_block L572-L573 bL1N % kernelHW branch
    Conv3DBpFilterV2CovParam{"cov_dw_k3_align",
                             "float16",
                             {16, 40, 1, 56, 56},
                             {16, 40, 1, 56, 56},
                             {200, 40, 1, 3, 3},
                             {200, 40, 1, 3, 3},
                             {16, 200, 1, 28, 28},
                             {16, 200, 1, 28, 28},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // large wo split: basic_block L601-L603 / L694-L695 / L712-L713 blockBaseK adjust branches
    Conv3DBpFilterV2CovParam{"cov_dw_big_wo",
                             "float16",
                             {2, 32, 1, 128, 512},
                             {2, 32, 1, 128, 512},
                             {64, 32, 1, 3, 3},
                             {64, 32, 1, 3, 3},
                             {2, 64, 1, 64, 256},
                             {2, 64, 1, 64, 256},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // L1 invalid shrink loops: basic_block L622-L668
    Conv3DBpFilterV2CovParam{"cov_dw_l1_shrink",
                             "float16",
                             {2, 256, 1, 128, 128},
                             {2, 256, 1, 128, 128},
                             {512, 256, 1, 5, 5},
                             {512, 256, 1, 5, 5},
                             {2, 512, 1, 62, 62},
                             {2, 512, 1, 62, 62},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false},
    // fmap NDHWC format: stream_k L404-L405 format reject -> NO_STREAMK
    Conv3DBpFilterV2CovParam{"cov_dw_fmap_ndhwc",
                             "float16",
                             {4, 64, 1, 32, 32},
                             {4, 64, 1, 32, 32},
                             {128, 64, 1, 3, 3},
                             {128, 64, 1, 3, 3},
                             {4, 128, 1, 16, 16},
                             {4, 128, 1, 16, 16},
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NDHWC",
                             "",
                             false,
                             false},
    // winograd: hf32 reject branch L47-L48 (2D, stride 1, kernel 3x3)
    Conv3DBpFilterV2CovParam{"cov_wg_hf32_reject",
                             "float16",
                             {4, 64, 1, 56, 56},
                             {4, 64, 1, 56, 56},
                             {64, 64, 1, 3, 3},
                             {64, 64, 1, 3, 3},
                             {4, 64, 1, 56, 56},
                             {4, 64, 1, 56, 56},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true},
    // winograd: kd=2 "only supported for 2d" reject branch L57-L58
    Conv3DBpFilterV2CovParam{"cov_wg_kd2_reject",
                             "float16",
                             {4, 64, 6, 56, 56},
                             {4, 64, 6, 56, 56},
                             {64, 64, 2, 3, 3},
                             {64, 64, 2, 3, 3},
                             {4, 64, 3, 28, 28},
                             {4, 64, 3, 28, 28},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false},
    // winograd: pad too large reject branch L74-L75
    Conv3DBpFilterV2CovParam{"cov_wg_padlarge_reject",
                             "float16",
                             {4, 64, 1, 56, 56},
                             {4, 64, 1, 56, 56},
                             {64, 64, 1, 3, 3},
                             {64, 64, 1, 3, 3},
                             {4, 64, 1, 24, 24},
                             {4, 64, 1, 24, 24},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 16, 16, 16, 16},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false},
    // winograd: cout/cin too small reject branch L90-L91
    Conv3DBpFilterV2CovParam{"cov_wg_smallc_reject",
                             "float16",
                             {4, 2, 1, 56, 56},
                             {4, 2, 1, 56, 56},
                             {2, 2, 1, 3, 3},
                             {2, 2, 1, 3, 3},
                             {4, 2, 1, 56, 56},
                             {4, 2, 1, 56, 56},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // winograd: fp32 2D valid case, L133 isFp32 branch + tile selection L210-L211
    Conv3DBpFilterV2CovParam{"cov_wg_fp32_2d",
                             "float32",
                             {4, 64, 1, 56, 56},
                             {4, 64, 1, 56, 56},
                             {64, 64, 1, 3, 3},
                             {64, 64, 1, 3, 3},
                             {4, 64, 1, 56, 56},
                             {4, 64, 1, 56, 56},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // winograd: fp16 2D valid case (B16H4W16 tile branch L210-L211)
    Conv3DBpFilterV2CovParam{"cov_wg_fp16_2d",
                             "float16",
                             {4, 128, 1, 56, 56},
                             {4, 128, 1, 56, 56},
                             {128, 128, 1, 3, 3},
                             {128, 128, 1, 3, 3},
                             {4, 128, 1, 56, 56},
                             {4, 128, 1, 56, 56},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // transposed conv (output_padding) valid: output_padding_w=1 < stride_w=2
    Conv3DBpFilterV2CovParam{"cov_dw_output_padding_valid",
                             "float16",
                             {1, 64, 1, 16, 16},
                             {1, 64, 1, 16, 16},
                             {2048, 64, 1, 3, 3},
                             {2048, 64, 1, 3, 3},
                             {1, 2048, 1, 8, 8},
                             {1, 2048, 1, 8, 8},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true,
                             {0, 0, 0, 0, 1}},
    // output_padding_w=2 >= stride_w=2 must be rejected
    Conv3DBpFilterV2CovParam{"cov_dw_output_padding_w_invalid",
                             "float16",
                             {1, 64, 1, 16, 16},
                             {1, 64, 1, 16, 16},
                             {2048, 64, 1, 3, 3},
                             {2048, 64, 1, 3, 3},
                             {1, 2048, 1, 8, 8},
                             {1, 2048, 1, 8, 8},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false,
                             {0, 0, 0, 0, 2}},
    // output_padding_d=1 >= stride_d=1 must be rejected
    Conv3DBpFilterV2CovParam{"cov_dw_output_padding_d_invalid",
                             "float16",
                             {1, 64, 1, 16, 16},
                             {1, 64, 1, 16, 16},
                             {2048, 64, 1, 3, 3},
                             {2048, 64, 1, 3, 3},
                             {1, 2048, 1, 8, 8},
                             {1, 2048, 1, 8, 8},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             false,
                             {0, 0, 1, 0, 0}},

    // ===== DLoad whitelist cases (float/hf32, kernel 3x3x3, stride/dilation 1, six pad values 1, groups 1) =====
    // 960 (9201, coreNum=64): cout/cin=384/384, dhw=6^3, baseM=96 new branch
    Conv3DBpFilterV2CovParam{"cov_dload_960_384_384_d6_b8",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 384, 3, 3, 3},
                             {384, 384, 3, 3, 3},
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    // 960 (9201, coreNum=64): cout/cin=384/768, dhw=6^3, baseM=96 new branch (192 blocks, 3 full rounds)
    Conv3DBpFilterV2CovParam{"cov_dload_960_384_768_d6_b8",
                             "float32",
                             {8, 768, 6, 6, 6},
                             {8, 768, 6, 6, 6},
                             {384, 768, 3, 3, 3},
                             {384, 768, 3, 3, 3},
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    // 960 (9201, coreNum=64): cout/cin=768/768, dhw=3^3, baseM=96 new branch
    Conv3DBpFilterV2CovParam{"cov_dload_960_768_768_d3_b8",
                             "float32",
                             {8, 768, 3, 3, 3},
                             {8, 768, 3, 3, 3},
                             {768, 768, 3, 3, 3},
                             {768, 768, 3, 3, 3},
                             {8, 768, 3, 3, 3},
                             {8, 768, 3, 3, 3},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    // 950 (3510, coreNum=32): whitelist shape still uses baseM=128, covers the 950 operand of the ternary
    Conv3DBpFilterV2CovParam{"cov_dload_950_384_384_d6_b8",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 384, 3, 3, 3},
                             {384, 384, 3, 3, 3},
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "3510"},
    Conv3DBpFilterV2CovParam{"cov_dload_attr_kd1_wino_padfb",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 384, 1, 3, 3},
                             {384, 384, 1, 3, 3},
                             {8, 384, 8, 6, 6},
                             {8, 384, 8, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    Conv3DBpFilterV2CovParam{"cov_dload_attr_stride_d2_wino_stride",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 384, 3, 3, 3},
                             {384, 384, 3, 3, 3},
                             {8, 384, 3, 6, 6},
                             {8, 384, 3, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 2, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    Conv3DBpFilterV2CovParam{"cov_dload_attr_pad0_wino_padfb",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 384, 3, 3, 3},
                             {384, 384, 3, 3, 3},
                             {8, 384, 4, 6, 6},
                             {8, 384, 4, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    Conv3DBpFilterV2CovParam{"cov_dload_attr_groups2",
                             "float32",
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             {384, 192, 3, 3, 3},
                             {384, 192, 3, 3, 3},
                             {8, 384, 6, 6, 6},
                             {8, 384, 6, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             2,
                             "NCDHW",
                             "",
                             true,
                             true,
                             {0, 0, 0, 0, 0},
                             "3510"},
    Conv3DBpFilterV2CovParam{"cov_wino_kd2_960",
                             "float32",
                             {4, 64, 6, 56, 56},
                             {4, 64, 6, 56, 56},
                             {64, 64, 2, 3, 3},
                             {64, 64, 2, 3, 3},
                             {4, 64, 5, 56, 56},
                             {4, 64, 5, 56, 56},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    Conv3DBpFilterV2CovParam{"cov_wino_kd3_small_spatial_960",
                             "float32",
                             {4, 64, 3, 3, 3},
                             {4, 64, 3, 3, 3},
                             {64, 64, 3, 3, 3},
                             {64, 64, 3, 3, 3},
                             {4, 64, 3, 3, 3},
                             {4, 64, 3, 3, 3},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201"},
    Conv3DBpFilterV2CovParam{"cov_hif8_groups2_checkattrs",
                             "hifloat8",
                             {16, 4, 1, 32, 32},
                             {16, 4, 1, 32, 32},
                             {1152, 2, 1, 2, 2},
                             {1152, 2, 1, 2, 2},
                             {16, 1152, 1, 16, 16},
                             {16, 1152, 1, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             2,
                             "NCDHW",
                             "VALID",
                             false,
                             false},
    Conv3DBpFilterV2CovParam{"cov_hif8_filter_ndhwc_3d_checkformat",
                             "hifloat8",
                             {16, 3, 32, 32, 4},
                             {16, 3, 32, 32, 4},
                             {1152, 3, 3, 3, 4},
                             {1152, 3, 3, 3, 4},
                             {16, 3, 32, 32, 1152},
                             {16, 3, 32, 32, 1152},
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NDHWC,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NDHWC",
                             "VALID",
                             false,
                             false},
    Conv3DBpFilterV2CovParam{"cov_output_dims4",
                             "float16",
                             {33, 4, 1, 32, 32},
                             {33, 4, 1, 32, 32},
                             {1152, 4, 2, 2},
                             {1152, 4, 1, 2, 2},
                             {33, 1152, 1, 16, 16},
                             {33, 1152, 1, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             false},
    // context_utils L292: output_padding attr has 4 elements, use default value 0
    Conv3DBpFilterV2CovParam{"cov_output_padding_size4",
                             "float16",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0}},
    // context_utils L516: x dtype size is -1
    Conv3DBpFilterV2CovParam{"cov_x_dtype_size_invalid",
                             "float16",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             false,
                             {0, 0, 0, 0, 0},
                             "3510",
                             ge::DT_STRING},
    // context_utils L599: out_backprop dtype size is -1
    Conv3DBpFilterV2CovParam{"cov_dedy_dtype_size_invalid",
                             "float16",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             false,
                             {0, 0, 0, 0, 0},
                             "3510",
                             ge::DT_UNDEFINED,
                             ge::DT_STRING},
    // context_utils L728: filter dtype size is -1
    Conv3DBpFilterV2CovParam{"cov_y_dtype_size_invalid",
                             "float16",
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
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             false,
                             {0, 0, 0, 0, 0},
                             "3510",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_STRING},
    // stream_k L423: tail block with unsupported format (filter NDHWC and D axis > 1), no streamk
    Conv3DBpFilterV2CovParam{"cov_streamk_tail_filter_ndhwc",
                             "float16",
                             {2, 4, 3, 32, 32},
                             {2, 4, 3, 32, 32},
                             {1152, 4, 1, 2, 2},
                             {1152, 4, 1, 2, 2},
                             {2, 1152, 3, 16, 16},
                             {2, 1152, 3, 16, 16},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NDHWC,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true},
    // stream_k L242: small case, tail blocks are more than half of the cores, adjust baseN
    Conv3DBpFilterV2CovParam{"cov_streamk_adjust_basen_small_case",
                             "float16",
                             {1, 560, 1, 18, 1025},
                             {1, 560, 1, 18, 1025},
                             {512, 560, 1, 2, 2},
                             {512, 560, 1, 2, 2},
                             {1, 512, 1, 17, 1024},
                             {1, 512, 1, 17, 1024},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true},
    // winograd L93: pad is greater than RECOMMEND_PAD_LIMIT
    Conv3DBpFilterV2CovParam{"cov_wg_pad_over_limit_fp32",
                             "float32",
                             {4, 64, 1, 65, 65},
                             {4, 64, 1, 65, 65},
                             {64, 64, 1, 3, 3},
                             {64, 64, 1, 3, 3},
                             {4, 64, 1, 81, 81},
                             {4, 64, 1, 81, 81},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 9, 9, 9, 9},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // winograd L127: reduce axis is greater than RECOMMEND_K_MAX_SIZE
    Conv3DBpFilterV2CovParam{"cov_wg_kaxis_too_large_fp32",
                             "float32",
                             {8, 64, 1, 512, 512},
                             {8, 64, 1, 512, 512},
                             {64, 64, 1, 3, 3},
                             {64, 64, 1, 3, 3},
                             {8, 64, 1, 512, 512},
                             {8, 64, 1, 512, 512},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             false,
                             true},
    // dload L134: shape is not in DLOAD_SUPPORT_SHAPE
    Conv3DBpFilterV2CovParam{"cov_dload_shape_mismatch",
                             "float32",
                             {2, 16, 6, 6, 6},
                             {2, 16, 6, 6, 6},
                             {32, 16, 3, 3, 3},
                             {32, 16, 3, 3, 3},
                             {2, 32, 6, 6, 6},
                             {2, 32, 6, 6, 6},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "",
                             true,
                             true},
};

INSTANTIATE_TEST_SUITE_P(Conv3DBpFilterV2Cov, Conv3DBpFilterV2CovSuite, testing::ValuesIn(dw_cov_cases));

// 小shape模板用例：同步自 cann/ops-nn PR #19845，并按本实现的准入规则调整
static Conv3DBpFilterV2CovParam dw_cov_small_shape_cases[] = {
    Conv3DBpFilterV2CovParam{"ss960_fp16_1x1_ho2",
                             "float16",
                             {1, 16, 1, 2, 4},
                             {1, 16, 1, 2, 4},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 2, 4},
                             {1, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 16 16 16 16 1 1 1 256 256 0 1 1 "
                             "16 2 4 0 64 16 16 8 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_bf16_1x1_ho2",
                             "bfloat16",
                             {1, 16, 1, 2, 4},
                             {1, 16, 1, 2, 4},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 2, 4},
                             {1, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 16 16 16 16 1 1 1 256 256 0 1 1 "
                             "16 2 4 0 64 16 16 8 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_kd2_3x2_ho2",
                             "float16",
                             {1, 2, 2, 4, 5},
                             {1, 2, 2, 4, 5},
                             {2, 2, 2, 3, 2},
                             {2, 2, 2, 3, 2},
                             {1, 2, 1, 2, 4},
                             {1, 2, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 2 2 2 2 1 2 4 2 4 5 2 3 2 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 96 16 16 16 1 1 0 480 256 0 1 1 "
                             "16 2 4 0 64 16 96 8 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_bf16_kd4_ho2",
                             "bfloat16",
                             {1, 32, 4, 2, 4},
                             {1, 32, 4, 2, 4},
                             {64, 32, 4, 1, 1},
                             {64, 32, 4, 1, 1},
                             {1, 64, 1, 2, 4},
                             {1, 64, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             32,
                             "1 32 64 32 64 1 2 4 4 2 4 4 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 16 16 16 16 1 1 1 256 256 0 1 1 "
                             "16 2 4 0 64 16 16 8 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_3x3_ho2",
                             "float16",
                             {1, 16, 1, 4, 4},
                             {1, 16, 1, 4, 4},
                             {32, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {1, 32, 1, 2, 2},
                             {1, 32, 1, 2, 2},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 2 2 1 4 4 1 3 3 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 144 16 16 16 1 1 0 640 256 0 1 1 "
                             "16 2 2 0 64 16 144 4 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_all1",
                             "float16",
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
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             1,
                             "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 16 16 16 16 1 1 0 256 256 0 1 1 "
                             "16 1 1 0 64 16 16 1 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_batch4",
                             "float16",
                             {4, 16, 1, 2, 4},
                             {4, 16, 1, 2, 4},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {4, 32, 1, 2, 4},
                             {4, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "4 16 32 16 32 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 16 16 16 16 1 1 1 256 256 0 1 1 "
                             "16 2 4 0 64 16 16 8 1 0 16 0 4 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_addaxis1024",
                             "float16",
                             {1, 16, 1, 8, 128},
                             {1, 16, 1, 8, 128},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 8, 128},
                             {1, 32, 1, 8, 128},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 8 128 1 8 128 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 1024 16 16 16 16 1 1 1 16384 16384 0 1 1 "
                             "16 8 128 0 64 16 16 1024 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_bf16_3x3_batch2",
                             "bfloat16",
                             {2, 32, 1, 4, 4},
                             {2, 32, 1, 4, 4},
                             {32, 32, 1, 3, 3},
                             {32, 32, 1, 3, 3},
                             {2, 32, 1, 2, 2},
                             {2, 32, 1, 2, 2},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             4,
                             "2 32 32 32 32 1 2 2 1 4 4 1 3 3 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 16 144 16 16 16 1 1 0 640 256 0 1 1 "
                             "16 2 2 0 64 16 144 4 1 0 16 0 2 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_3x3_m288",
                             "float16",
                             {1, 16, 1, 8, 7},
                             {1, 16, 1, 8, 7},
                             {32, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {1, 32, 1, 6, 5},
                             {1, 32, 1, 6, 5},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 6 5 1 8 7 1 3 3 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 32 144 16 16 16 1 1 0 1120 512 0 1 1 "
                             "16 6 5 0 64 16 144 30 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_3x3_c224",
                             "float16",
                             {1, 224, 1, 4, 4},
                             {1, 224, 1, 4, 4},
                             {224, 224, 1, 3, 3},
                             {224, 224, 1, 3, 3},
                             {1, 224, 1, 2, 2},
                             {1, 224, 1, 2, 2},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             56,
                             "1 224 224 224 224 1 2 2 1 4 4 1 3 3 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 64 16 144 16 16 16 1 1 0 640 1024 0 1 1 "
                             "64 2 2 0 64 64 144 4 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss950_fallback_small_shape_not_admitted",
                             "float16",
                             {1, 16, 1, 2, 4},
                             {1, 16, 1, 2, 4},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 2, 4},
                             {1, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "3510",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             2,
                             "1 16 32 16 32 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 32 16 16 16 16 16 1 1 1 256 512 0 1 1 "
                             "32 1 4 2 32 32 16 4 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fallback_groups2",
                             "float16",
                             {1, 16, 1, 2, 4},
                             {1, 16, 1, 2, 4},
                             {32, 8, 1, 1, 1},
                             {32, 8, 1, 1, 1},
                             {1, 32, 1, 2, 4},
                             {1, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             2,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             512,
                             2,
                             "1 16 32 16 32 1 2 4 1 2 4 1 1 1 2 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 32 16 16 16 16 16 1 1 1 256 512 0 1 1 "
                             "32 1 4 2 64 32 16 4 1 0 16 0 1 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fallback_fp32",
                             "float32",
                             {1, 16, 1, 2, 4},
                             {1, 16, 1, 2, 4},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 2, 4},
                             {1, 32, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             2,
                             "1 16 32 16 32 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 8 2 2 2 "
                             "2 2 32 16 16 16 8 16 1 1 1 256 512 0 1 1 "
                             "32 1 4 2 64 32 16 4 1 0 16 0 1 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fallback_ndhwc",
                             "bfloat16",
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
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NDHWC",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             28,
                             "2 224 128 224 128 1 28 28 1 28 28 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 128 32 224 16 16 16 1 1 0 18816 4096 0 1 1 "
                             "128 1 28 2 64 128 224 28 1 0 224 0 2 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fallback_pad1",
                             "float16",
                             {1, 16, 1, 4, 4},
                             {1, 16, 1, 4, 4},
                             {32, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {1, 32, 1, 4, 4},
                             {1, 32, 1, 4, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 1, 1, 1, 1},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             4,
                             "1 16 32 16 32 1 4 4 1 4 4 1 3 3 1 1 "
                             "1 1 1 0 0 1 1 1 1 1 1 1 16 2 2 2 "
                             "2 2 32 16 144 16 16 16 1 1 0 384 512 0 1 1 "
                             "32 1 4 2 64 32 144 4 1 0 16 0 1 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fallback_stride2",
                             "float16",
                             {1, 16, 1, 3, 3},
                             {1, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {1, 32, 1, 1, 1},
                             {1, 32, 1, 1, 1},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 2, 2},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             1,
                             "1 16 32 16 32 1 1 1 1 3 3 1 3 3 1 1 "
                             "1 2 2 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 32 16 144 16 16 16 1 1 0 1584 512 0 1 1 "
                             "32 1 1 0 64 32 144 1 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fallback_dilation2",
                             "float16",
                             {1, 16, 1, 5, 5},
                             {1, 16, 1, 5, 5},
                             {32, 16, 1, 3, 3},
                             {32, 16, 1, 3, 3},
                             {1, 32, 1, 1, 1},
                             {1, 32, 1, 1, 1},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 2, 2},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             1,
                             "1 16 32 16 32 1 1 1 1 5 5 1 3 3 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 2 2 16 2 2 2 "
                             "2 2 32 16 144 16 16 16 1 1 0 1600 512 0 1 1 "
                             "32 1 1 0 64 32 144 1 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fallback_addaxis_gt1024",
                             "float16",
                             {1, 16, 1, 8, 130},
                             {1, 16, 1, 8, 130},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 8, 130},
                             {1, 32, 1, 8, 130},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             8,
                             "1 16 32 16 32 1 8 130 1 8 130 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 32 144 16 16 16 16 1 1 1 6240 4608 0 1 1 "
                             "32 1 130 2 64 32 16 130 1 0 16 0 1 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fallback_totalcnt_gt_corenum",
                             "float16",
                             {1, 16, 1000, 1, 1},
                             {1, 16, 1000, 1, 1},
                             {32, 16, 1000, 1, 1},
                             {32, 16, 1000, 1, 1},
                             {1, 32, 1, 1, 1},
                             {1, 32, 1, 1, 1},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             64,
                             "1 16 32 16 32 1 1 1 1000 1 1 1000 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 32 16 16 16 16 16 1 1 1 256 512 0 1 1 "
                             "32 1 1 0 64 32 16 1 1 0 16 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fallback_splitkernel_16x16",
                             "float16",
                             {1, 2, 1, 32, 32},
                             {1, 2, 1, 32, 32},
                             {2, 2, 1, 16, 16},
                             {2, 2, 1, 16, 16},
                             {1, 2, 1, 17, 17},
                             {1, 2, 1, 17, 17},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             0,
                             17,
                             "1 2 2 2 2 1 17 17 1 32 32 1 16 16 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 32 256 16 16 16 1 1 0 9216 512 0 1 1 "
                             "16 1 17 2 64 16 4096 17 1 0 16 0 1 0 0 0 ",
                             50331648},
    Conv3DBpFilterV2CovParam{"ss960_fp16_1x1_c16384_core64",
                             "float16",
                             {1, 192, 1, 2, 4},
                             {1, 192, 1, 2, 4},
                             {16384, 192, 1, 1, 1},
                             {16384, 192, 1, 1, 1},
                             {1, 16384, 1, 2, 4},
                             {1, 16384, 1, 2, 4},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             64,
                             "1 192 16384 192 16384 1 2 4 1 2 4 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 1 "
                             "2 2 256 16 192 16 16 16 1 1 1 3072 4096 0 1 1 "
                             "256 2 4 0 64 256 192 8 1 0 192 0 1 0 0 0 ",
                             16777216},
    Conv3DBpFilterV2CovParam{"ss960_fp16_wo512",
                             "float16",
                             {1, 16, 1, 1, 512},
                             {1, 16, 1, 1, 512},
                             {32, 16, 1, 1, 1},
                             {32, 16, 1, 1, 1},
                             {1, 32, 1, 1, 512},
                             {1, 32, 1, 1, 512},
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             ge::FORMAT_NCDHW,
                             {1, 1, 1, 1, 1},
                             {0, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1},
                             1,
                             "NCDHW",
                             "VALID",
                             false,
                             true,
                             {0, 0, 0, 0, 0},
                             "9201",
                             ge::DT_UNDEFINED,
                             ge::DT_UNDEFINED,
                             ge::DT_FLOAT,
                             3,
                             2,
                             "1 16 32 16 32 1 1 512 1 1 512 1 1 1 1 1 "
                             "1 1 1 0 0 0 0 0 0 1 1 1 16 2 2 2 "
                             "2 2 16 512 16 16 16 16 1 1 1 8192 8192 0 1 1 "
                             "16 1 512 0 64 16 16 512 1 0 16 0 1 0 0 0 ",
                             16777216}};

INSTANTIATE_TEST_SUITE_P(Conv3DBpFilterV2CovSmallShape, Conv3DBpFilterV2CovSuite,
                         testing::ValuesIn(dw_cov_small_shape_cases));

TEST(Conv3DBackpropFilterV2SmallShapeUnitTest, checkSmallShapeAttrsSizeAndCapable)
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
                             .Inputs(
                                 {const_cast<char*>(DW_COV_CI_960.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(DW_COV_CI_960.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    map<string, string> soc_version_infos = {{"SoC_version", "9201"}, {"Short_SoC_version", "9201"}};
    map<string, string> npuarchs = {{"SoC_version", "9201"}, {"Short_SoC_version", "9201"}, {"NpuArch", "9201"}};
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

    using SmallShapeTiling = Ops::NN::Conv::Conv3DBackpropFilterV2SmallShapeTiling;
    SmallShapeTiling tiling(tiling_context);
    auto checkAttrs = [&tiling](auto mutate) -> bool {
        Ops::NN::Conv::Conv3dBpFilterV2RunInfo& r = tiling.runInfo_;
        r = Ops::NN::Conv::Conv3dBpFilterV2RunInfo{};
        r.batch = 1;
        r.dout = 1;
        r.ho = 1;
        r.wo = 4;
        r.kh = 3;
        r.kw = 3;
        r.stride_d = 1;
        r.stride_h = 1;
        r.stride_w = 1;
        r.dilation_d = 1;
        r.dilation_h = 1;
        r.dilation_w = 1;
        r.groups = 1;
        tiling.dtypeByte_ = 2;
        tiling.format_ = {ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW};
        mutate(tiling);
        return tiling.CheckSmallShapeAttrs();
    };

    EXPECT_TRUE(checkAttrs([](SmallShapeTiling&) {}));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.groups = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_f = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_b = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_u = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_d = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_l = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.pad_r = 1; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.stride_d = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.stride_h = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.stride_w = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.dilation_d = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.dilation_h = 2; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.dilation_w = 2; }));
    // 累加轴阈值：batch*dout*ho*wo 恰为 1024 时准入，超过则拒绝
    EXPECT_TRUE(checkAttrs([](SmallShapeTiling& t) {
        t.runInfo_.ho = 2;
        t.runInfo_.wo = 512;
    }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) {
        t.runInfo_.batch = 2;
        t.runInfo_.ho = 2;
        t.runInfo_.wo = 512;
    }));
    EXPECT_TRUE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.wo = 512; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.runInfo_.wo = 513; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.dtypeByte_ = 4; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.format_.fmapFormat = ge::FORMAT_NDHWC; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.format_.dedyFormat = ge::FORMAT_NDHWC; }));
    EXPECT_FALSE(checkAttrs([](SmallShapeTiling& t) { t.format_.filterFormat = ge::FORMAT_DHWCN; }));

    auto checkSize = [&tiling](uint64_t mValue, uint32_t coreNum) -> bool {
        tiling.mmInfo_.mValue = mValue;
        tiling.mmInfo_.nValue = 256;
        tiling.runInfo_.kd = 1;
        tiling.runInfo_.real_g = 1;
        tiling.platformInfo_.core_num = coreNum;
        return tiling.CheckSmallShapeSize();
    };
    EXPECT_TRUE(checkSize(256, 1));
    EXPECT_FALSE(checkSize(257, 1));
    EXPECT_TRUE(checkSize(16384, 64));
    EXPECT_FALSE(checkSize(16640, 64));

    auto checkCapable = [&tiling, &checkAttrs, &checkSize](NpuArch npuArch) -> bool {
        checkSize(256, 64);
        checkAttrs([](SmallShapeTiling&) {});
        tiling.platformInfo_.npuArch = npuArch;
        return tiling.IsCapable();
    };
    EXPECT_TRUE(checkCapable(NpuArch::DAV_9201));
    EXPECT_TRUE(checkCapable(NpuArch::DAV_9202));
    EXPECT_FALSE(checkCapable(NpuArch::DAV_3510));
}

} // namespace
