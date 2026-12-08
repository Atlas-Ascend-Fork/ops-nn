/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_extend_conv_transpose_tilling_runtime.cpp
 * \brief
 */
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "test_cube_util.h"
#include "conv/extend_conv_transpose/op_host/op_tiling/extend_conv_transpose.h"

#define SUCCESS 0

using namespace std;
using namespace ge;

namespace {
extern std::string GetTestSuiteName();
extern std::string GetTestCaseName();

struct DirectFzGroupExpect {
    bool enabled = false;
    uint8_t enlarge = 0;
    uint32_t group = 0;
    uint32_t ori_group = 0;
    uint32_t cin_g = 0;
    uint32_t cout_g = 0;
};

struct ExtendConvTransposeTilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string compile_info;

    ge::DataType x_dtype;
    ge::DataType filter_dtype;
    ge::DataType y_dtype;

    std::initializer_list<int64_t> input_size;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> out_backprop_ori_shape;
    std::initializer_list<int64_t> out_backprop_shape;
    std::initializer_list<int64_t> y_ori_shape;
    std::initializer_list<int64_t> y_shape;
    std::initializer_list<int64_t> bias_shape;
    std::initializer_list<int64_t> scale_shape;

    ge::Format input_size_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format out_backprop_ori_format;
    ge::Format out_backprop_format;
    ge::Format y_ori_format;
    ge::Format y_format;
    ge::Format bias_format;
    ge::Format scale_format;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    std::vector<int64_t> output_padding;
    int64_t fusion_mode;

    bool parse_result;
    bool tiling_result;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    std::string tiling_data_in_repo;
    bool check_exact_output = true;
    DirectFzGroupExpect direct_fz_expect;
};

class ExtendConvTransposeTilingRunTime : public testing::TestWithParam<ExtendConvTransposeTilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "ExtendConvTransposeTilingRunTime SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ExtendConvTransposeTilingRunTime TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;

    // 1个u64类型的值: coreNum
    uint32_t startField = 0;
    uint32_t endField = 1 * sizeof(uint64_t);
    for (size_t i = startField; i < endField; i += sizeof(uint64_t)) {
        result += std::to_string((reinterpret_cast<const uint64_t*>(tiling_data->GetData())[i / sizeof(uint64_t)]));
        result += " ";
    }

    // 16个u8类型的值
    startField = endField;
    endField += 16 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)]));
        result += " ";
    }

    // 24个u32类型的值
    startField = endField;
    endField += 24 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }

    // 4个int32类型的值
    startField = endField;
    endField += 4 * sizeof(int32_t);
    for (size_t i = startField; i < endField; i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    // 12个u32类型的值
    startField = endField;
    endField += 12 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }

    // 5个u64类型的值
    startField = endField;
    endField += 5 * sizeof(uint64_t);
    for (size_t i = startField; i < endField; i += sizeof(uint64_t)) {
        result += std::to_string((reinterpret_cast<const uint64_t*>(tiling_data->GetData())[i / sizeof(uint64_t)]));
        result += " ";
    }

    // 2个bool类型的值
    startField = endField;
    endField += 2 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string(
            static_cast<int>((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)])));
        result += " ";
    }

    // 1个int8类型的值(后面有1字节地址对齐)
    startField = endField;
    endField += 1 * sizeof(int8_t);
    for (size_t i = startField; i < endField; i += sizeof(int8_t)) {
        result += std::to_string((reinterpret_cast<const int8_t*>(tiling_data->GetData())[i / sizeof(int8_t)]));
        result += " ";
    }
    endField += 1 * sizeof(uint8_t);

    // 2个u32类型的值: kSCoutFullLoad, kSUseWorkSpace
    startField = endField;
    endField += 2 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }

    // 1个u8类型的值: fixedShiftVal
    startField = endField;
    endField += 1 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)]));
        result += " ";
    }

    return result;
}

template <typename T>
T ReadTilingField(const gert::TilingData* tiling_data, size_t offset)
{
    T value{};
    std::memcpy(&value, static_cast<const uint8_t*>(tiling_data->GetData()) + offset, sizeof(T));
    return value;
}

TEST_P(ExtendConvTransposeTilingRunTime, general_cases)
{
    ExtendConvTransposeTilingTestParam param = GetParam();
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape input_size = {param.input_size, param.input_size};
    gert::StorageShape filter_shape = {param.filter_ori_shape, param.filter_shape};
    gert::StorageShape out_backprop_shape = {param.out_backprop_ori_shape, param.out_backprop_shape};
    gert::StorageShape bias_shape = {param.bias_shape, param.bias_shape};
    gert::StorageShape scale_shape = {param.scale_shape, param.scale_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_ori_shape, param.y_shape});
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
    soc_infos["cube_vector_combine"] = "fuse"; // set fuse socversion

    map<string, string> soc_version_infos = {{"SoC_version", param.soc_version},
                                             {"Short_SoC_version", param.short_soc_version}};

    std::string op_type("ExtendConvTranspose");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    ASSERT_NE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);

    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_FAILED);
        return;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto bias_dtype = ge::DT_FLOAT16;
    if (param.filter_dtype == ge::DT_INT8) {
        bias_dtype = ge::DT_INT32;
    }
    auto scale_dtype = ge::DT_UINT64;
    std::vector<void*> inputShape = {&input_size, &out_backprop_shape, &filter_shape};
    if (param.bias_shape.size() != 0) {
        inputShape.push_back(&bias_shape);
    }
    if (param.scale_shape.size() != 0) {
        inputShape.push_back(&scale_shape);
    }
    const int64_t nodeNum = static_cast<int64_t>(inputShape.size());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(nodeNum, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(inputShape)
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
                                  {"output_padding",
                                   Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.output_padding)},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"fusion_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(param.fusion_mode)},
                                  {"y_quant_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, DT_INT32, param.input_size_format, param.input_size_format)
                      .NodeInputTd(1, param.x_dtype, param.out_backprop_ori_format, param.out_backprop_format)
                      .NodeInputTd(2, param.filter_dtype, param.filter_ori_format, param.filter_format)
                      .NodeInputTd(3, bias_dtype, param.bias_format, param.bias_format)
                      .NodeInputTd(4, scale_dtype, param.scale_format, param.scale_format)
                      .NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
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
    ASSERT_EQ(*tiling_key, param.tiling_key);
    if (!param.check_exact_output) {
        ASSERT_GT(*block_dim, 0U);
        if (param.direct_fz_expect.enabled) {
            constexpr size_t kFlagsOffset = sizeof(uint64_t);
            constexpr size_t kEnlargeOffset = kFlagsOffset + 9;
            constexpr size_t kU32FieldsOffset = kFlagsOffset + 16;
            constexpr size_t kCinGOffset = kU32FieldsOffset + 3 * sizeof(uint32_t);
            constexpr size_t kCoutGOffset = kU32FieldsOffset + 4 * sizeof(uint32_t);
            constexpr size_t kGroupOffset = kU32FieldsOffset + 16 * sizeof(uint32_t);
            constexpr size_t kOriGroupOffset = kU32FieldsOffset + 17 * sizeof(uint32_t);
            auto raw_tiling_data = tiling_context->GetRawTilingData();
            ASSERT_NE(raw_tiling_data, nullptr);
            ASSERT_GE(raw_tiling_data->GetDataSize(), kOriGroupOffset + sizeof(uint32_t));
            EXPECT_EQ(ReadTilingField<uint8_t>(raw_tiling_data, kEnlargeOffset), param.direct_fz_expect.enlarge);
            EXPECT_EQ(ReadTilingField<uint32_t>(raw_tiling_data, kCinGOffset), param.direct_fz_expect.cin_g);
            EXPECT_EQ(ReadTilingField<uint32_t>(raw_tiling_data, kCoutGOffset), param.direct_fz_expect.cout_g);
            EXPECT_EQ(ReadTilingField<uint32_t>(raw_tiling_data, kGroupOffset), param.direct_fz_expect.group);
            EXPECT_EQ(ReadTilingField<uint32_t>(raw_tiling_data, kOriGroupOffset), param.direct_fz_expect.ori_group);
        }
        return;
    }
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << "transpose>>>>>>>>>>>>>>>>>>" << tiling_data_result << std::endl;
    ASSERT_EQ(*block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

const string COMPILE_INFO_STR_FUSE = R"({"_pattern": "Extend_conv_transpose", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true, "socVersion": "Ascend950",
                          "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 8,
                          "cube_core_cnt": 8, "vector_core_cnt": 8, "core_type_list": "CubeCore,VectorCore"}
                          })";

ExtendConvTransposeTilingTestParam cases_params_fuse[] = {

    {"net_ndhwc_int8_2_int8_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_INT8,
     {5},
     {512, 1, 2, 2, 256},
     {512, 1, 2, 2, 256},
     {4, 512, 1, 20, 16},
     {4, 512, 1, 20, 16},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {256},
     {256},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 5 5 1 0 0 1 0 0 2 4 256 512 256 512 16 16 1 20 16 1 40 32 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "512 256 1 256 128 256 1 1 1 1 256 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_int8_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 128},
     {256, 1, 2, 2, 128},
     {1, 256, 1, 88, 80},
     {1, 256, 1, 88, 80},
     {1, 128, 1, 176, 160},
     {1, 128, 1, 176, 160},
     {128},
     {128},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 5 5 1 0 0 1 0 0 2 1 128 256 128 256 8 8 1 88 80 1 176 160 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "256 128 1 512 64 128 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_fp16_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {64, 1, 2, 2, 64},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     258,
     "8 1 1 2 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 64 64 64 4 4 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 480 64 64 1 1 1 1 480 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_fp16_2_fp16_stride_2_pad_1",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 4, 4, 192},
     {256, 1, 4, 4, 192},
     {1, 256, 1, 18, 7},
     {1, 256, 1, 18, 7},
     {1, 192, 1, 36, 14},
     {1, 192, 1, 36, 14},
     {192},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 2 1 192 256 192 256 16 16 1 18 7 1 36 14 1 4 4 1 1 1 2 2 0 1 1 2 2 2 2 1 1 "
     "1 256 192 1 64 80 192 1 1 1 1 64 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_fp16_2_fp16_stride_2_no_scale",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 1},
     {256, 1, 2, 2, 1},
     {1, 256, 1, 36, 64},
     {1, 256, 1, 36, 64},
     {1, 1, 1, 72, 128},
     {1, 1, 1, 72, 128},
     {1},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 16 4 4 1 0 0 1 0 0 2 1 1 256 1 256 16 16 1 36 64 1 72 128 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "16 1 576 16 16 1 1 1 1 576 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_int8_2_fp16_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {512, 1, 4, 4, 64},
     {512, 1, 4, 4, 64},
     {12, 512, 1, 4, 8},
     {12, 512, 1, 4, 8},
     {12, 64, 1, 16, 32},
     {12, 64, 1, 16, 32},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 5 5 1 0 0 1 0 0 2 12 64 512 64 512 16 16 1 4 8 1 16 32 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 512 "
     "64 1 256 128 64 1 1 1 1 256 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_fp16_2_fp16_group_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 32},
     {64, 1, 2, 2, 32},
     {1, 64, 1, 32, 60},
     {1, 64, 1, 32, 60},
     {1, 128, 1, 64, 120},
     {1, 128, 1, 64, 120},
     {128},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     4,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     2,
     "8 1 1 2 2 1 1 16 4 4 1 0 0 1 0 1 2 1 128 64 32 16 4 1 1 32 60 1 64 120 1 2 2 4 4 1 2 2 0 0 0 1 1 1 1 1 1 1 16 32 "
     "1 1024 32 32 2 2 1 1 3840 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {64, 1, 2, 2, 64},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_stride_2_no_scale",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 1},
     {256, 1, 2, 2, 1},
     {1, 256, 1, 36, 64},
     {1, 256, 1, 36, 64},
     {1, 1, 1, 72, 128},
     {1, 1, 1, 72, 128},
     {1},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 1 256 1 256 8 8 1 36 64 1 72 128 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 16 "
     "1 512 32 16 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_pertensor_quant_mode",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {64, 1, 2, 2, 64},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {1},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 1 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_enable_relu",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {64, 1, 2, 2, 64},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {1},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     1,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 1 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 1 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_large_input",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 2, 2, 64},
     {128, 1, 2, 2, 64},
     {1, 128, 1, 288, 112},
     {1, 128, 1, 288, 112},
     {1, 64, 1, 576, 224},
     {1, 64, 1, 576, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     258,
     "8 1 1 2 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 128 64 128 8 8 1 288 112 1 576 224 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "128 64 1 448 64 64 1 1 1 1 448 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_large_input",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 2, 2, 64},
     {128, 1, 2, 2, 64},
     {1, 128, 1, 288, 112},
     {1, 128, 1, 288, 112},
     {1, 64, 1, 576, 224},
     {1, 64, 1, 576, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 64 128 64 128 4 4 1 288 112 1 576 224 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "128 64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_large_input_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 4, 4, 64},
     {128, 1, 4, 4, 64},
     {1, 128, 1, 112, 56},
     {1, 128, 1, 112, 56},
     {1, 64, 1, 448, 224},
     {1, 64, 1, 448, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     514,
     "8 1 1 1 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 128 64 128 8 8 1 112 56 1 448 224 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 "
     "128 64 1 512 64 64 4 4 1 1 512 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_large_input_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 4, 4, 64},
     {128, 1, 4, 4, 64},
     {1, 128, 1, 112, 56},
     {1, 128, 1, 112, 56},
     {1, 64, 1, 448, 224},
     {1, 64, 1, 448, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 4 5 1 0 0 1 0 0 2 1 64 128 64 128 4 4 1 112 56 1 448 224 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 "
     "128 64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_multi_batch",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 64},
     {256, 1, 2, 2, 64},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {4, 64, 1, 80, 64},
     {4, 64, 1, 80, 64},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 2 4 64 256 64 256 16 16 1 40 32 1 80 64 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "64 1 832 16 64 1 1 1 1 832 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_multi_batch",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 64},
     {256, 1, 2, 2, 64},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {4, 64, 1, 80, 64},
     {4, 64, 1, 80, 64},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 4 64 256 64 256 8 8 1 40 32 1 80 64 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    // A16W8 fractal_z E=1（Gopt=groups，每组一物理段）走 small kernel 段循环路由。
    // 注：DAV_3510 预编译 binary 暂不含 half x int8 组合（工具链 mad intrinsic 限制），
    // 上板走 JIT/仿真编译，此处仅校验 Host Tiling 路由与段切分字段。
    {"direct_fz_a16w8_origin_axis",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {32, 32, 1, 1},
     {2, 1, 16, 32},
     {1, 64, 1, 5, 5},
     {1, 64, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     2,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 2, 2, 16, 32}},

    // A16W8 fractal_z 走 small kernel 路由：前置已转置布局 + SMALL_KERNEL/NO_TRANSPOSE 直搬。
    {"direct_fz_a16w8_small_kernel",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 16, 1, 1},
     {1, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {}},

    // A16W8 fractal_z 多组走 small kernel：FZG 单物理段对角块整块直搬（enlarge==groups）。
    {"direct_fz_a16w8_small_kernel_groups2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {32, 16, 1, 1},
     {1, 2, 16, 32},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     2,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 2, 1, 2, 32, 32}},

    // A16W8 fractal_z 多组 1<E<groups（E=2, groups=4, Gopt=2）走 small kernel 段循环。
    {"direct_fz_a16w8_small_kernel_enlarge2_groups4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {32, 32, 1, 1},
     {4, 1, 16, 32},
     {1, 128, 1, 5, 5},
     {1, 128, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     4,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 2, 2, 4, 16, 64}},

    // A16W8 fractal_z 多组 E∤groups 尾段（E=4, groups=6, Gopt=2，尾段有效通道 < 段物理宽）。
    {"direct_fz_a16w8_small_kernel_tail_group",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {96, 8, 1, 1},
     {2, 4, 16, 32},
     {1, 48, 1, 5, 5},
     {1, 48, 1, 5, 5},
     {1, 96, 1, 5, 5},
     {1, 96, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     6,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 4, 2, 6, 64, 32}},

    // A16W8 fractal_z capped E==groups（Gopt=1 单段含 N/K 双向对齐 padding，段宽 > 有效通道）。
    {"direct_fz_a16w8_small_kernel_capped_padding",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {24, 8, 1, 1},
     {1, 2, 16, 32},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     3,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 3, 1, 3, 24, 24}},

    // A16W8 fractal_z 全量 Cin 超 bias/scale 全量驻留上限（cin*8B > 65535）时回退主路径。
    {"direct_fz_a16w8_inner_product_cin_overflow",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {8192, 32, 1, 1},
     {512, 1, 16, 32},
     {1, 16384, 1, 5, 5},
     {1, 16384, 1, 5, 5},
     {1, 8192, 1, 5, 5},
     {1, 8192, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     512,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x0ULL,
     "",
     "",
     false,
     {true, 1, 512, 512, 16, 32}},

    // A16W8 fractal_z 子格式（FRACTAL_Z_SUB）：primary format 归一化后走 small kernel 直搬路由。
    {"direct_fz_a16w8_group1_subformat",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 16, 1, 1},
     {1, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     static_cast<ge::Format>(ge::GetFormatFromSub(ge::FORMAT_FRACTAL_Z, 1)),
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {}},

    // A16W8 fractal_z 的 filter storage 必须为 4D [Gopt*C1*D*H*W, N1, N0, C0]，8D 展开拒绝。
    {"direct_fz_rejects_expanded_8d_storage",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {24, 8, 1, 1},
     {2, 1, 1, 1, 1, 1, 16, 32},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     3,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},

    // A16W8 fractal_z 仅支持 kernel_d == 1。
    {"direct_fz_rejects_kernel_depth_greater_than_one",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 16, 2, 1, 1},
     {2, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 2, 5, 5},
     {1, 16, 2, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},
};

INSTANTIATE_TEST_CASE_P(Conv3DDX_cases_params_fuse, ExtendConvTransposeTilingRunTime,
                        testing::ValuesIn(cases_params_fuse));

// ============================================================================
// 白盒补充用例：覆盖 E2E 期望串之外的关键行为分支——B1 分段（kValueSegment）全载退化/
// 防御兜底、A1 双缓冲新决策、知识库回填门禁与场景契约。实现与 conv3d_backprop_input_v2
// 共用，通过融合子类 ExtendConvTransposeSmallKernelTiling 直调。
// ============================================================================

// 小核白盒装配：fp16、stride/dilation 1、kd=1 基础几何；cin/cout/hkWk/hw/coreNum 为用例差异参数。
static void SetupSmallKernelCase(Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling& tiling, int32_t cin, int32_t cout,
                                 int32_t hkWk, int32_t hw, int32_t coreNum)
{
    tiling.opName_ = "ExtendConvTranspose";
    tiling.runInfo_.real_g = 1;
    tiling.runInfo_.kernel_h = hkWk;
    tiling.runInfo_.kernel_w = hkWk;
    tiling.runInfo_.dedx_h = hw;
    tiling.runInfo_.dedx_w = hw;
    tiling.runInfo_.dedy_h = hw;
    tiling.runInfo_.dedy_w = hw;
    tiling.runInfo_.stride_h = 1;
    tiling.runInfo_.stride_w = 1;
    tiling.runInfo_.batch_n = 1;
    tiling.runInfo_.dedx_d = 1;
    tiling.runInfo_.dedy_d = 1;
    tiling.runInfo_.dilation_d = 1;
    tiling.runInfo_.dilation_h = 1;
    tiling.runInfo_.dilation_w = 1;
    tiling.runInfo_.dedx_cin = cin;
    tiling.runInfo_.dedx_cin_g = cin;
    tiling.runInfo_.dedy_cout = cout;
    tiling.runInfo_.dedy_cout_g = cout;
    tiling.runInfo_.filterFormat = ge::FORMAT_NCHW;
    tiling.tilingRunInfo_.k0 = 16;
    tiling.tilingRunInfo_.n0 = 16;
    tiling.tilingRunInfo_.m0 = 16;
    tiling.blockSize_ = 32;
    tiling.dtypeByteL0a_ = 2;
    tiling.dtypeByteL0b_ = 2;
    tiling.platformInfo_.l1_size = 512 * 1024;
    tiling.platformInfo_.l0_c_size = 256 * 1024;
    tiling.platformInfo_.l0_ab_size = 64 * 1024;
    tiling.coreNum_ = coreNum;
}

// 构造仅服务于白盒直调的 TilingContext（不跑注册链），socFuse 控制融合/非融合 SoC 平台信息注入。
template <typename ContextHook>
static void RunWhiteBoxTilingContext(bool socFuse, ContextHook&& hook)
{
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tiling_data = gert::TilingData::CreateCap(2048);
    std::initializer_list<int64_t> sz = {5}, x = {1, 32, 1, 8, 8}, flt = {1, 32, 1, 2, 2};
    std::initializer_list<int64_t> bias = {32}, y = {1, 64, 1, 8, 8};
    gert::StorageShape input_size = {sz, sz};
    gert::StorageShape x_shape = {x, x};
    gert::StorageShape filter_shape = {flt, flt};
    gert::StorageShape bias_shape = {bias, bias};
    gert::StorageShape scale_shape = {bias, bias};
    std::vector<gert::StorageShape> output_shapes(1, {y, y});
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];
    std::vector<void*> inputShape = {&input_size, &x_shape, &filter_shape, &bias_shape, &scale_shape};
    std::string op_type("ExtendConvTranspose");
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(inputShape)
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeAttrs(
                          {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                           {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                           {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                           {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                           {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                           {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0})},
                           {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                           {"fusion_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                           {"y_quant_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();
    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    if (socFuse) {
        std::map<std::string, std::string> fuseSocInfo = {{"cube_vector_combine", "fuse"}};
        tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", fuseSocInfo);
    }
    hook(tiling_context);
}

class ExtendConvTransposeSmallKernelWhiteBox : public testing::Test {};

// 覆盖①：CalStepK 分段规划两分支——(a) B1 双段整体驻留 L1 时 bestD1==totalD1，kValueSegment 归 0
// （kernel 读 0 即全载布局）、bl1Pbuffer 回 OFF，SetTilingData 须写 0 形成契约闭环；
// (b) 防御兜底：正常链路 bestD1 不可能为 0，模拟准入后 L1 与规划口径错位，保底最小段并告警。
// 同用例校验 A1 pingpong 新决策：hwI=64、4 块、8 核单轮次零尾块，旧决策（多轮次才开启）应为
// false，新决策按 DB_ON 预算直接优先开启；以及 InitBaseMNK 的 L0A/L0B 默认双缓冲、L0C 单缓冲。
TEST_F(ExtendConvTransposeSmallKernelWhiteBox, small_kernel_seg_planning_degenerate_and_fallback)
{
    RunWhiteBoxTilingContext(true, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        SetupSmallKernelCase(tiling, 64, 32, 2, 8, 8); // 全量 B1=16KB，双段也可整体驻留 512KB L1
        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        tiling.SetSmallKernelCoreInfo(coreParams, l0Params);
        tiling.InitBaseMNK(l0Params);
        EXPECT_TRUE(tiling.enableB1Seg_);
        EXPECT_EQ(coreParams.singleCoreM, 16U); // ceil(64/16)=4 块 ≤ 8 核：单轮次、零尾块
        EXPECT_TRUE(tiling.enableA1Db_);        // 旧决策此处应为 false
        EXPECT_EQ(l0Params.al0Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
        EXPECT_EQ(l0Params.bl0Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
        EXPECT_EQ(l0Params.cl0Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_OFF));
        Ops::NN::Conv::L1TilingParams l1Params;
        tiling.CalStepK(l1Params, l0Params);
        EXPECT_EQ(l1Params.al1Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
        EXPECT_EQ(tiling.tilingRunInfo_.kValueSegment, 0U); // bestD1==totalD1 → 全载退化
        EXPECT_EQ(l1Params.bl1Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_OFF));
        tiling.SetTilingData(coreParams, l1Params, l0Params);
        EXPECT_EQ(tiling.tilingData_.get_kValueSegment(), 0U); // 0 值契约：kernel 读 0 即全载布局
        EXPECT_EQ(tiling.tilingData_.get_bl1Pbuffer(), static_cast<uint32_t>(Ops::NN::Conv::DB_OFF));

        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling fallback(context);
        SetupSmallKernelCase(fallback, 512, 512, 3, 10, 32); // 全量 B1=4.5MB >> L1 → 分段准入
        Ops::NN::Conv::CoreTilingParams coreParams2;
        Ops::NN::Conv::L0TilingParams l0Params2;
        fallback.SetSmallKernelCoreInfo(coreParams2, l0Params2);
        EXPECT_TRUE(fallback.enableB1Seg_);
        fallback.platformInfo_.l1_size = 200 * 1024; // 双最小段（2×144KB）不可容 → bestD1==0
        Ops::NN::Conv::L1TilingParams l1Params2;
        fallback.CalStepK(l1Params2, l0Params2);
        EXPECT_EQ(fallback.tilingRunInfo_.kValueSegment, 16U * 3U * 3U); // 兜底保最小段 k0×hk×wk
        EXPECT_EQ(l1Params2.bl1Pbuffer, static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
    });
}

// 覆盖②：知识库回填门禁——越 L1 的旧条目被 CheckSmallKernelRepoTilingLayout 拒收后，
// DoLibApiTiling 放弃回填计划（isGetTilingFromRepo=false），就地重规划兜底，
// 布局契约字段 baseM/al1Pbuffer/kValueSegment/bl1Pbuffer 全部按新 bank 分离布局重写。
TEST_F(ExtendConvTransposeSmallKernelWhiteBox, small_kernel_repo_violating_entry_falls_back_to_replan)
{
    RunWhiteBoxTilingContext(true, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        SetupSmallKernelCase(tiling, 512, 512, 3, 10, 32);
        constexpr uint8_t enableSmallKernel = 4; // 与 host 侧 ENABLE_SMALL_KERNEL（tiling .cpp 内部定义）一致
        tiling.loadB1Condition_ = enableSmallKernel;
        tiling.isGetTilingFromRepo = true;
        tiling.tilingData_.set_baseM(4096); // 旧条目：按旧 L1 布局生成的贴边 baseM
        tiling.tilingData_.set_al1Pbuffer(static_cast<uint8_t>(Ops::NN::Conv::DB_ON));
        tiling.tilingData_.set_kValueSegment(0);
        EXPECT_FALSE(tiling.CheckSmallKernelRepoTilingLayout()); // 全载条目越 L1 → 拒收
        (void)tiling.DoLibApiTiling();                           // 门禁拒收 → 就地重规划兜底
        EXPECT_FALSE(tiling.isGetTilingFromRepo);
        EXPECT_EQ(tiling.tilingData_.get_baseM(), 16U);                   // 重规划覆写 repo 的 4096
        EXPECT_EQ(tiling.tilingData_.get_kValueSegment(), 16U * 3U * 3U); // 最小段 segD1=1
        EXPECT_EQ(tiling.tilingData_.get_bl1Pbuffer(), static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
        EXPECT_EQ(tiling.tilingData_.get_al1Pbuffer(), static_cast<uint32_t>(Ops::NN::Conv::DB_ON));
    });
}

// 覆盖③：CheckSmallKernelRepoTilingLayout 的 FZ 分支——FZ 条目不解读 kValueSegment 段值
// （畸形段值既不崩溃也不改变判定），始终按 FZ 全载布局精确落位重验；非小核条目直接放行。
TEST_F(ExtendConvTransposeSmallKernelWhiteBox, small_kernel_repo_recheck_ignores_seg_value_for_fractal_z)
{
    RunWhiteBoxTilingContext(true, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        SetupSmallKernelCase(tiling, 512, 512, 3, 10, 32);
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1; // A16W8 + FRACTAL_Z：IsLoadB1FractalZ 生效（融合 SoC）
        tiling.runInfo_.filterFormat = ge::FORMAT_FRACTAL_Z;
        constexpr uint8_t enableSmallKernel = 4;
        tiling.loadB1Condition_ = enableSmallKernel;
        tiling.tilingData_.set_baseM(16);
        tiling.tilingData_.set_al1Pbuffer(static_cast<uint8_t>(Ops::NN::Conv::DB_ON));
        tiling.tilingData_.set_kValueSegment(999);               // 畸形段值：FZ 分支不解读
        EXPECT_FALSE(tiling.CheckSmallKernelRepoTilingLayout()); // FZ 全载 B1=2.25MB 越 L1 → 拒收
        tiling.runInfo_.dedy_cout = 32;
        tiling.runInfo_.dedy_cout_g = 32;
        tiling.runInfo_.dedx_cin = 64;
        tiling.runInfo_.dedx_cin_g = 64;
        EXPECT_TRUE(tiling.CheckSmallKernelRepoTilingLayout()); // FZ B1=18KB 可容 → 放行
        tiling.loadB1Condition_ = 0;
        EXPECT_TRUE(tiling.CheckSmallKernelRepoTilingLayout()); // 非小核条目不做小核重验，直接放行
    });
}

// 覆盖④：ApplyRepoSceneContract——融合 SoC 恢复 loadB1FractalZ（修复回放恒置 0），小核条目
// 固定 ORIGIN 分组（enlarge=0 的常规规则应为 ENLARGE）；非融合维持原口径（恒 0、仅 enlarge 决定）。
TEST_F(ExtendConvTransposeSmallKernelWhiteBox, apply_repo_scene_contract_restores_fz_and_origin_on_fused_soc)
{
    RunWhiteBoxTilingContext(true, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        SetupSmallKernelCase(tiling, 512, 512, 3, 10, 32);
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1; // A16W8
        tiling.runInfo_.filterFormat = ge::FORMAT_FRACTAL_Z;
        constexpr uint8_t enableSmallKernel = 4;
        tiling.loadB1Condition_ = enableSmallKernel;
        tiling.tilingData_.set_enlarge(0);
        tiling.tilingData_.set_loadB1FractalZ(0);
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE;
        tiling.ApplyRepoSceneContract();
        EXPECT_EQ(tiling.tilingData_.get_loadB1FractalZ(), 1U);                    // 融合恢复 FZ 标志
        EXPECT_EQ(tiling.groupConvMode_, Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN); // 小核固定 ORIGIN
        tiling.runInfo_.filterFormat = ge::FORMAT_NCHW; // 非 FZ 场景 + 非小核条目 + enlarge=0
        tiling.loadB1Condition_ = 0;
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN;
        tiling.ApplyRepoSceneContract();
        EXPECT_EQ(tiling.tilingData_.get_loadB1FractalZ(), 0U);
        EXPECT_EQ(tiling.groupConvMode_, Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE); // 常规分组规则
    });
    RunWhiteBoxTilingContext(false, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        SetupSmallKernelCase(tiling, 512, 512, 3, 10, 32);
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1;
        tiling.runInfo_.filterFormat = ge::FORMAT_FRACTAL_Z;
        constexpr uint8_t enableSmallKernel = 4;
        tiling.loadB1Condition_ = enableSmallKernel;
        tiling.tilingData_.set_enlarge(1);
        tiling.tilingData_.set_loadB1FractalZ(1);
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE;
        tiling.ApplyRepoSceneContract();
        EXPECT_EQ(tiling.tilingData_.get_loadB1FractalZ(), 0U); // 非融合维持恒 0（即使 FZ 场景）
        EXPECT_EQ(tiling.groupConvMode_, Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN);
        tiling.tilingData_.set_enlarge(0);
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN;
        tiling.ApplyRepoSceneContract();
        EXPECT_EQ(tiling.groupConvMode_, Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE); // 仅 enlarge 决定
    });
}

// 覆盖⑤：知识库回放 schema 的 kValueSegment 回读——新增 tuning 字段默认 0（未记录该字段的
// 旧条目按全载回放），新条目经 TranslateTilingData 回读进 tilingData 供小核 kernel 消费。
TEST_F(ExtendConvTransposeSmallKernelWhiteBox, repo_replay_translates_kvalue_segment_field)
{
    RunWhiteBoxTilingContext(true, [](gert::TilingContext* context) {
        Ops::NN::Conv::ExtendConvTransposeSmallKernelTiling tiling(context);
        auto legacyTuner = std::make_shared<tuningtiling::Conv3DBackpropInputTunerTiling>();
        EXPECT_EQ(legacyTuner->kValueSegment, 0U); // 旧条目缺字段 → 默认 0
        tiling.TranslateTilingData(legacyTuner);
        EXPECT_EQ(tiling.tilingData_.get_kValueSegment(), 0U);
        auto segTuner = std::make_shared<tuningtiling::Conv3DBackpropInputTunerTiling>();
        segTuner->kValueSegment = 288U;
        tiling.TranslateTilingData(segTuner);
        EXPECT_EQ(tiling.tilingData_.get_kValueSegment(), 288U);
    });
}

} // namespace
