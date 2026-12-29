/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <limits>
#include <vector>
#include <thread>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"
#include "../../../op_kernel/gemm_v3_tiling_data.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"

using namespace std;
using namespace ge;

namespace {
bool IsDisplayTilingdata(const string& case_name, size_t index)
{
    if (index <= 18 || (index >= 22 && index <= 27) || (index >= 30 && index <= 32) || index >= 48) {
        return true;
    }
    return false;
}

bool IsDav3510CompileInfo(const string& compileInfo)
{
    return compileInfo.find(R"("npuArch": "dav3510")") != string::npos ||
           compileInfo.find(R"("npuArch":"dav3510")") != string::npos;
}

void GetPlatFormInfosDavAware(const string& compileInfo, map<string, string>& socInfos, map<string, string>& aicoreSpec,
                              map<string, string>& intrinsics, map<string, string>& socVersion)
{
    GetPlatFormInfos(compileInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    if (IsDav3510CompileInfo(compileInfo)) {
        socVersion.clear();
        socVersion["NpuArch"] = "3510";
    }
}

static string TilingData2Str(const gert::TilingData* tiling_data, const string& case_name)
{
    if (tiling_data == nullptr) {
        return "";
    }
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        if (IsDisplayTilingdata(case_name, i / sizeof(int32_t))) {
            result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
            result += " ";
        }
    }
    return result;
}

static string GenGoldenTilingData(const string& tiling_data, const string& case_name)
{
    istringstream iss(tiling_data);
    vector<string> data_list;
    string tmp;
    while (iss >> tmp) {
        data_list.push_back(tmp);
    }
    string golden_tiling_data;
    for (size_t i = 0; i < data_list.size(); i++) {
        if (IsDisplayTilingdata(case_name, i)) {
            golden_tiling_data += data_list[i];
            golden_tiling_data += " ";
        }
    }
    return golden_tiling_data;
}

struct TilingTestParam {
    string case_name;
    string op_type;
    string compile_info;

    // input
    ge::Format x1_format;
    ge::Format x1_ori_format;
    ge::Format x2_format;
    ge::Format x2_ori_format;
    ge::Format y_format;
    ge::Format y_ori_format;
    bool trans_a;
    bool trans_b;
    int32_t offset_x;
    bool enable_hf32;
    std::initializer_list<int64_t> x1_shape;
    std::initializer_list<int64_t> x2_shape;
    std::initializer_list<int64_t> y_shape;

    bool private_attr;
    int32_t input_size;
    int32_t hidden_size;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    string tiling_data;

    ge::DataType input_dtype = DT_FLOAT16;
    ge::DataType y_dtype = DT_FLOAT;
    std::initializer_list<int64_t> c_shape = {};
    int32_t expected_bias_broadcast_type = -1;
    uint64_t expected_c_batch_stride = 0;
    uint64_t expected_c_m_stride = 0;
    uint64_t expected_c_n_stride = 0;
    ge::graphStatus expected_tiling_status = ge::GRAPH_SUCCESS;
};

class GemmV3TilingRuntime : public testing::TestWithParam<TilingTestParam> {
    virtual void SetUp() {}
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

TEST_P(GemmV3TilingRuntime, general_cases)
{
    TilingTestParam param = GetParam();
    gert::StorageShape x1_shape = {param.x1_shape, param.x1_shape};
    gert::StorageShape x2_shape = {param.x2_shape, param.x2_shape};
    auto c_shape = param.c_shape.size() == 0 ? param.y_shape : param.c_shape;
    gert::StorageShape x3_shape = {c_shape, c_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::MatmulV3CompileInfo compile_info;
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
    aicore_spec["cube_freq"] = "1650";

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(param.op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::KernelRunContextHolder holder;
    holder = gert::TilingContextFaker()
                 .SetOpType(param.op_type.c_str())
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1}) // 必须和输入个数强相关，此处必须设置3个
                 .InputShapes({&x1_shape, &x2_shape, &x3_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({
                     {"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                     {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                     {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_a)},
                     {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(param.trans_b)},
                     {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset_x)},
                     {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enable_hf32)},
                 })
                 .NodeInputTd(0, param.input_dtype, param.x1_ori_format, param.x1_format)
                 .NodeInputTd(1, param.input_dtype, param.x2_ori_format, param.x2_format)
                 .NodeInputTd(2, param.y_dtype, param.y_ori_format, param.y_format)
                 .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                 .CompileInfo(&compile_info)
                 .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    auto tiling_status = tiling_func(tiling_context);
    ASSERT_EQ(tiling_status, param.expected_tiling_status);
    if (tiling_status != ge::GRAPH_SUCCESS) {
        return;
    }
    uint64_t tiling_key = tiling_context->GetTilingKey();
    uint32_t block_dim = tiling_context->GetBlockDim();
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData(), param.case_name);
    auto golden_tiling_data = GenGoldenTilingData(param.tiling_data, param.case_name);
    cout << "===== " << tiling_key << " === " << tiling_data_result << std::endl;
    if (param.tiling_key != UINT64_MAX) {
        ASSERT_EQ(tiling_key, param.tiling_key);
    }
    if (param.block_dim != 0) {
        ASSERT_EQ(block_dim, param.block_dim);
    }
    if (param.expected_bias_broadcast_type >= 0) {
        ASSERT_EQ(tiling_context->GetRawTilingData()->GetDataSize(), sizeof(GemmV3TilingData));
        auto result = reinterpret_cast<const GemmV3TilingData*>(tiling_context->GetRawTilingData()->GetData());
        EXPECT_EQ(result->biasBroadcastType, static_cast<uint32_t>(param.expected_bias_broadcast_type));
        EXPECT_EQ(result->cBatchStride, param.expected_c_batch_stride);
        EXPECT_EQ(result->cMStride, param.expected_c_m_stride);
        EXPECT_EQ(result->cNStride, param.expected_c_n_stride);
    }
    // ASSERT_EQ(tiling_data_result, golden_tiling_data);
}

static const string kAscend910bCompileInfo =
    R"({"_pattern": "GemmV3", "attrs":{"alpha":1.0, "beta":1.0, "transpose_a":false,"transpose_b":false, "enable_hf32":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":201326592},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num":0,
      "hardware_info":{"BT_SIZE":1024, "load3d_constraints":"unknown", "Intrinsic_fix_pipe_l0c2out":true, "Intrinsic_data_move_l12ub":false, "Intrinsic_data_move_l0c2ub":false, "Intrinsic_data_move_out2l1_nd2nz":true, "UB_SIZE":196608, "L2_SIZE":201326592, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":131072, "CORE_NUM":24, "vector_core_cnt":48, "socVersion":"Ascend910B"},
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

static const string kDav3510CompileInfo =
    R"({"_pattern": "GemmV3", "attrs":{"alpha":1.0, "beta":1.0, "transpose_a":false,"transpose_b":false, "enable_hf32":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num":0,
      "hardware_info":{"BT_SIZE":4096, "load3d_constraints":"unknown", "Intrinsic_fix_pipe_l0c2out":true, "Intrinsic_data_move_l12ub":false, "Intrinsic_data_move_l0c2ub":false, "Intrinsic_data_move_l12bt":true, "Intrinsic_data_move_out2l1_nd2nz":true, "UB_SIZE":253952, "L2_SIZE":134217728, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":262144, "CORE_NUM":32, "npuArch": "dav3510"},
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

static const string kAscend960dtCompileInfo =
    R"({"_pattern": "GemmV3", "attrs":{"alpha":1.0, "beta":1.0, "transpose_a":false,"transpose_b":false, "enable_hf32":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num":0,
      "hardware_info":{"BT_SIZE":4096, "load3d_constraints":"unknown", "Intrinsic_fix_pipe_l0c2out":true, "Intrinsic_data_move_l12ub":false, "Intrinsic_data_move_l0c2ub":false, "Intrinsic_data_move_l12bt":true, "Intrinsic_data_move_out2l1_nd2nz":true, "UB_SIZE":253952, "L2_SIZE":134217728, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":262144, "CORE_NUM":32, "vector_core_cnt":32, "socVersion":"Ascend960DT"},
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

static const string kAscend960prCompileInfo =
    R"({"_pattern": "GemmV3", "attrs":{"alpha":1.0, "beta":1.0, "transpose_a":false,"transpose_b":false, "enable_hf32":false},
      "binary_attrs":{"bias_flag":false, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz":false, "l2_size":134217728},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":32, "vector_core_cnt":32},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num":0,
      "hardware_info":{"BT_SIZE":4096, "load3d_constraints":"unknown", "Intrinsic_fix_pipe_l0c2out":true, "Intrinsic_data_move_l12ub":false, "Intrinsic_data_move_l0c2ub":false, "Intrinsic_data_move_l12bt":true, "Intrinsic_data_move_out2l1_nd2nz":true, "UB_SIZE":253952, "L2_SIZE":134217728, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":262144, "CORE_NUM":32, "vector_core_cnt":32, "socVersion":"Ascend960PR"},
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";

static TilingTestParam general_cases_params[] = {
    {"GemmV3_dav3510_basic_test01",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {249, 512},
     {512, 311},
     {249, 311},
     false,
     0,
     0,
     30,
     2UL,
     "30 249 311 512 48 64 512 48 64 256 512 1 1 1 1 0 0 33686016 0 0 512 1024"},
    {"GemmV3_dav3510_reject_bias_broadcast_n",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 64},
     {64, 128},
     {32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT,
     {128},
     -1,
     0,
     0,
     0,
     ge::GRAPH_FAILED},
    {"GemmV3_dav3510_reject_bias_broadcast_m",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 64},
     {64, 128},
     {32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT,
     {32, 1},
     -1,
     0,
     0,
     0,
     ge::GRAPH_FAILED},
    // 910B 拒绝场景: A 维度数 < 2 (覆盖 gemm_v3_base_tiling GetInputDims 的 A 维度校验)
    {"GemmV3_910b_reject_a_dim_lt_2",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {64},
     {64, 128},
     {32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT,
     {},
     -1,
     0,
     0,
     0,
     ge::GRAPH_FAILED},
    // 910B 拒绝场景: B 维度数 < 2 (覆盖 gemm_v3_base_tiling GetInputDims 的 B 维度校验)
    {"GemmV3_910b_reject_b_dim_lt_2",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 64},
     {128},
     {32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT,
     {},
     -1,
     0,
     0,
     0,
     ge::GRAPH_FAILED},
    // 910B 拒绝场景: bias rank 大于输出 rank (覆盖 gemm_v3_base_tiling CalcBiasBroadcastInfo 的 rank 校验)
    {"GemmV3_910b_reject_bias_rank_gt_out",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {32, 64},
     {64, 128},
     {32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT,
     {1, 2, 3},
     -1,
     0,
     0,
     0,
     ge::GRAPH_FAILED},
    // A5(Ascend950/350) TENSOR_LEVEL(Blaze) 转置变体与HF32用例
    {"GemmV3_dav3510_basic_aTrans",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     false,
     {512, 249},
     {512, 311},
     {249, 311},
     false,
     0,
     0,
     20,
     18UL,
     "20 249 311 512 64 64 1024 64 64 256 512 1 1 1 1 0 0 33686016 0 0 512 1024"},
    {"GemmV3_dav3510_basic_bTrans",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     true,
     0,
     false,
     {249, 512},
     {311, 512},
     {249, 311},
     false,
     0,
     0,
     32,
     66UL,
     "32 249 311 512 32 80 512 32 80 128 512 1 1 1 1 0 0 33686016 0 0 512 1024"},
    {"GemmV3_dav3510_basic_abTrans",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     true,
     0,
     false,
     {512, 249},
     {311, 512},
     {249, 311},
     false,
     0,
     0,
     28,
     82UL,
     "28 249 311 512 64 48 512 64 48 256 512 1 1 1 1 0 0 33686016 0 0 512 1024"},
    {"GemmV3_dav3510_basic_hf32",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     true,
     {249, 512},
     {512, 311},
     {249, 311},
     false,
     0,
     0,
     32,
     2UL,
     "32 249 311 512 32 80 256 32 80 64 512 1 1 1 1 0 0 33686016 0 0 512 1024",
     DT_FLOAT,
     DT_FLOAT,
     {},
     -1,
     0,
     0,
     0,
     ge::GRAPH_SUCCESS},
    // 性能回归对照 shape：M=2775 K=644 N=4495 aTrans hf32
    {"GemmV3_dav3510_perf_aTrans_hf32_2775_644_4495",
     "GemmV3",
     kDav3510CompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     true,
     false,
     0,
     true,
     {644, 2775},
     {644, 4495},
     {2775, 4495},
     false,
     0,
     0,
     32,
     18UL,
     "32 2775 4495 644 240 240 128 240 240 32 644 4 2 1 1 0 0 33620480 0 0 644 1024",
     DT_FLOAT,
     DT_FLOAT,
     {},
     -1,
     0,
     0,
     0,
     ge::GRAPH_SUCCESS},
    // A6(Ascend960DT/960PR) TENSOR_LEVEL(Blaze) 用例
    {"GemmV3_960dt_basic_test01",
     "GemmV3",
     kAscend960dtCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {4096, 8192},
     {8192, 1280},
     {4096, 1280},
     false,
     0,
     0,
     32,
     2UL,
     "32 4096 1280 8192 256 256 256 256 256 64 8192 2 1 1 1 0 0 16843264 0 0 8192 1024"},
    {"GemmV3_960pr_basic_test01",
     "GemmV3",
     kAscend960prCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {4096, 8192},
     {8192, 1280},
     {4096, 1280},
     false,
     0,
     0,
     32,
     2UL,
     "32 4096 1280 8192 256 256 256 256 256 64 8192 2 1 1 1 0 0 16843264 0 0 8192 1024"},
    {"GemmV3_910B_bias_no_broadcast",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 32, 128},
     BIAS_BCAST_NONE,
     4096,
     128,
     1},
    {"GemmV3_910B_bias_broadcast_n",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {128},
     BIAS_BCAST_N,
     0,
     0,
     1},
    {"GemmV3_910B_bias_broadcast_m",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {32, 1},
     BIAS_BCAST_M,
     0,
     1,
     0},
    {"GemmV3_910B_bias_broadcast_n_per_batch",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 1, 128},
     BIAS_BCAST_N,
     128,
     0,
     1},
    {"GemmV3_910B_bias_broadcast_m_per_batch",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 32, 1},
     BIAS_BCAST_M,
     32,
     1,
     0},
    {"GemmV3_910B_bias_broadcast_scalar_per_batch",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {2, 32, 64},
     {2, 64, 128},
     {2, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {2, 1, 1},
     BIAS_BCAST_SCALAR,
     1,
     0,
     0},
    {"GemmV3_910B_bias_broadcast_scalar_batch_one_rank3",
     "GemmV3",
     kAscend910bCompileInfo,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     false,
     false,
     0,
     false,
     {1, 32, 64},
     {1, 64, 128},
     {1, 32, 128},
     false,
     0,
     0,
     0,
     UINT64_MAX,
     "",
     DT_FLOAT16,
     DT_FLOAT16,
     {1, 1, 1},
     BIAS_BCAST_SCALAR,
     0,
     0,
     0},
};

INSTANTIATE_TEST_CASE_P(GemmV3, GemmV3TilingRuntime, testing::ValuesIn(general_cases_params));

static ge::graphStatus RunGemmV3TilingCase(float alpha, float beta, bool cAbsent, bool nullRawTilingData,
                                           int64_t yM = 32, int64_t yN = 128)
{
    gert::StorageShape x1_shape = {{32, 64}, {32, 64}};
    gert::StorageShape x2_shape = {{64, 128}, {64, 128}};
    gert::StorageShape x3_shape = {{yM, yN}, {yM, yN}};
    std::vector<gert::StorageShape> output_shapes(1, {{yM, yN}, {yM, yN}});
    std::vector<void*> output_shapes_ref = {&output_shapes[0]};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::MatmulV3CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(kDav3510CompileInfo.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfosDavAware(kDav3510CompileInfo, soc_infos, aicore_spec, intrinsics, soc_version);
    aicore_spec["cube_freq"] = "1650";

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3");
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = opImpl->tiling;
    auto tiling_parse_func = opImpl->tiling_parse;
    auto* tilingParseContext = kernel_holder.GetContext<gert::TilingParseContext>();
    auto* parsePlatformInfo = tilingParseContext->GetPlatformInfo();
    if (parsePlatformInfo == nullptr || !parsePlatformInfo->Init()) {
        return ge::GRAPH_FAILED;
    }
    parsePlatformInfo->SetPlatformRes("version", soc_version);
    parsePlatformInfo->SetPlatformRes("SoCInfo", soc_infos);
    parsePlatformInfo->SetPlatformRes("AICoreSpec", aicore_spec);
    parsePlatformInfo->SetCoreNumByCoreType("AICore");
    parsePlatformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    std::vector<void*> input_shapes = {&x1_shape, &x2_shape};
    std::vector<uint32_t> instance_num = {1, 1};
    if (!cAbsent) {
        input_shapes.push_back(&x3_shape);
        instance_num.push_back(1);
    }
    gert::TilingContextFaker faker;
    faker.SetOpType("GemmV3")
        .NodeIoNum(instance_num.size(), 1)
        .IrInstanceNum(instance_num)
        .InputShapes(input_shapes)
        .OutputShapes(output_shapes_ref)
        .NodeAttrs({
            {"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
            {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
            {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        })
        .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
        .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND);
    if (!cAbsent) {
        faker.NodeInputTd(2, DT_FLOAT, FORMAT_ND, FORMAT_ND);
    }
    faker.NodeOutputTd(0, DT_FLOAT, FORMAT_ND, FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .Workspace(ws_size);
    if (!nullRawTilingData) {
        faker.TilingData(tiling_data.get());
    }
    auto holder = faker.Build();
    return tiling_func(holder.GetContext<gert::TilingContext>());
}

TEST(GemmV3TilingRuntimeExtra, RejectInvalidAlphaBeta)
{
    EXPECT_EQ(RunGemmV3TilingCase(1.0000005f, 1.0f, false, false), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0000005f, false, false), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(std::numeric_limits<float>::quiet_NaN(), 1.0f, false, false), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, std::numeric_limits<float>::infinity(), false, false), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, false, false), ge::GRAPH_SUCCESS);
}

TEST(GemmV3TilingRuntimeExtra, AllowMissingC)
{
    // proto 中 c 为 OPTIONAL，tiling 与原型保持一致，不因 c 缺失拒绝
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, true, false), ge::GRAPH_SUCCESS);
}

TEST(GemmV3TilingRuntimeExtra, RejectNullRawTilingData)
{
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, false, true), ge::GRAPH_FAILED);
}

TEST(GemmV3TilingRuntimeExtra, RejectOutputShapeMismatchWithAAndB)
{
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, false, false, 1, 1), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, false, false, 32, 64), ge::GRAPH_FAILED);
    EXPECT_EQ(RunGemmV3TilingCase(1.0f, 1.0f, false, false, 32, 128), ge::GRAPH_SUCCESS);
}

// 覆盖 gemm_v3_base_tiling 156-158: platformInfo 为空指针时中止流程并报错
TEST(GemmV3TilingRuntimeExtra, NoPlatformInfo)
{
    gert::StorageShape x1_shape = {{32, 64}, {32, 64}};
    gert::StorageShape x2_shape = {{64, 128}, {64, 128}};
    gert::StorageShape x3_shape = {{128}, {128}};
    std::vector<gert::StorageShape> output_shapes = {{{32, 128}, {32, 128}}};
    std::vector<void*> output_shapes_ref = {static_cast<void*>(&output_shapes[0])};
    optiling::MatmulV3CompileInfo compileInfo;
    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_holder.get());
    gert::KernelRunContextHolder holder;
    // 不设置 PlatformInfo: GetShapeAttrsInfo 正常通过后, GetPlatformInfo 检测到空指针
    holder = gert::TilingContextFaker()
                 .SetOpType("GemmV3")
                 .NodeIoNum(3, 1)
                 .IrInstanceNum({1, 1, 1})
                 .InputShapes({&x1_shape, &x2_shape, &x3_shape})
                 .OutputShapes(output_shapes_ref)
                 .NodeAttrs({
                     {"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                     {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                     {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                     {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                     {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                     {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                 })
                 .NodeInputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND)
                 .NodeInputTd(2, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                 .NodeOutputTd(0, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                 .CompileInfo(&compileInfo)
                 .TilingData(tiling_data.get())
                 .Workspace(ws_size)
                 .Build();
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GemmV3")->tiling;
    ASSERT_NE(tiling_func, nullptr);
    ASSERT_EQ(tiling_func(holder.GetContext<gert::TilingContext>()), ge::GRAPH_FAILED);
}
} // namespace
