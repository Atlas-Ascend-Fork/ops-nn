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
 * \file test_conv3d_backprop_input_v2_tiling_arch35.cpp
 * \brief
 */
#include <fstream>
#include <functional>
#include <iostream>
#include <vector>
#include <thread>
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
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_fullLoad_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_fullLoad_tiling.h"
#include "op_host/tiling_key.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.h"
#include "test_cube_util.h"

#define SUCCESS 0

using namespace std;
using namespace ge;

namespace {
constexpr uint64_t L1_SIZE_FOR_INVALID_TILING = 256;
constexpr uint64_t L1_SIZE_FOR_KERNEL_SPLIT_L1_FAILURE = 4096;
constexpr uint64_t K_VALUE_FULL_LOAD_FALLBACK = 64;
constexpr uint32_t BEST_BASE_MN_FOR_KERNEL_SPLIT = 256;
constexpr uint64_t L1_SIZE_FOR_LOCAL_W_SHRINK_RECOVER = 40960;
extern std::string GetTestSuiteName();
extern std::string GetTestCaseName();

struct Conv3DBpInputV2TilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string compile_info;
    string dtype;

    std::initializer_list<int64_t> input_size;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> out_backprop_ori_shape;
    std::initializer_list<int64_t> out_backprop_shape;
    std::initializer_list<int64_t> y_ori_shape;
    std::initializer_list<int64_t> y_shape;

    ge::Format input_size_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format out_backprop_ori_format;
    ge::Format out_backprop_format;
    ge::Format y_ori_format;
    ge::Format y_format;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    bool enable_hf32;
    std::string padding;
    int64_t _op_impl_mode_enum;

    bool parse_result;
    bool tiling_result;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    std::string tiling_data_in_repo;
};

class Conv3DBackpropInputV2TilingRunTime3 : public testing::TestWithParam<Conv3DBpInputV2TilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "Conv3DBackpropInputV2TilingRunTime3 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Conv3DBackpropInputV2TilingRunTime3 TearDown" << std::endl; }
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

using TilingContextHook = std::function<void(gert::TilingContext*)>;
using TilingResultHook = std::function<void(gert::TilingContext*)>;

static void TestOneParamCase(const Conv3DBpInputV2TilingTestParam& param, const TilingContextHook& contextHook = {},
                             bool runTilingAfterHook = false, bool checkTilingOutput = true,
                             const TilingResultHook& tilingResultHook = {}, bool paddingAttrAfterImpl = false,
                             bool fuseSoc = true)
{
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape input_size = {param.input_size, param.input_size};
    gert::StorageShape filter_shape = {param.filter_ori_shape, param.filter_shape};
    gert::StorageShape out_backprop_shape = {param.out_backprop_ori_shape, param.out_backprop_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_ori_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);

    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    // platform info init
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
                                    {"Short_SoC_version", param.soc_version},
                                    {"NpuArch", param.short_soc_version}};

    std::string op_type("Conv3DBackpropInputV2");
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
    auto test_dtype = ge::DT_FLOAT16;
    if (param.dtype == "bfloat16") {
        test_dtype = ge::DT_BF16;
    } else if (param.dtype == "float32") {
        test_dtype = ge::DT_FLOAT;
    } else if (param.dtype == "hifloat8") {
        test_dtype = ge::DT_HIFLOAT8;
    } else if (param.dtype == "int32") {
        test_dtype = ge::DT_INT32;
    }
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> nodeAttrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
        {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enable_hf32)},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)},
        {"_op_impl_mode_enum", Ops::NN::AnyValue::CreateFrom<int64_t>(param._op_impl_mode_enum)}};
    if (paddingAttrAfterImpl) {
        // 模拟实际图编译产生的属性数组序：_op_impl_mode_enum先于padding（固定idx6读到int64）
        std::swap(nodeAttrs[6], nodeAttrs[7]);
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_size, &filter_shape, &out_backprop_shape})
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeAttrs(nodeAttrs)
                      .NodeInputTd(0, test_dtype, param.input_size_format, param.input_size_format)
                      .NodeInputTd(1, test_dtype, param.filter_ori_format, param.filter_format)
                      .NodeInputTd(2, test_dtype, param.out_backprop_ori_format, param.out_backprop_format)
                      .NodeOutputTd(0, test_dtype, param.y_ori_format, param.y_format)
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    // 白盒测试复用完整 TilingContext。
    if (contextHook) {
        if (fuseSoc) {
            // 同步 Fuse SoC 属性，保留原有 SoCInfo 字段。
            soc_infos["cube_vector_combine"] = "fuse";
            tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        }
        contextHook(tiling_context);
        if (!runTilingAfterHook) {
            return;
        }
    }

    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
    if (tilingResultHook) {
        tilingResultHook(tiling_context);
    }
    if (!checkTilingOutput) {
        return;
    }
    auto tiling_key = tiling_context->GetOutputPointer<uint64_t>(0);
    auto block_dim = tiling_context->GetOutputPointer<uint32_t>(1);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << ">>>>>tilingData<<<<<" << tiling_data_result << std::endl;
    ASSERT_EQ(*tiling_key, param.tiling_key);
    ASSERT_EQ(*block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

const string COMPILE_INFO_STR_950 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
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

const string COMPILE_INFO_STR_960 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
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

// 960 的 UB 容量为 384KB, 输出重排是否经过 workspace 由 UB 容量决定, 相关用例使用该容量
const string COMPILE_INFO_STR_960_UB384 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 393216, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 64,
                          "cube_core_cnt": 64, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";

// CV核配比不满足1:2的compile info，CheckVectorCoreNum应返回不支持需要V核的tiling路径
const string COMPILE_INFO_STR_950_CV_BAD = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "cube_core_cnt": 32, "vector_core_cnt": 32, "core_type_list": "CubeCore,VectorCore"}
                          })";

// fix-aic 增量覆盖：压缩 compile_info 的 L1_SIZE 构造 IsL1ParamsValid 首查失败，
// 驱动 fullLoad/inner DoLibApiTiling 的 LegalProtection 兜底与兜底后再校验分支。
// 1x1x1 kernel + stride(11,12) + W=1 的 fp32 用例：fullLoad 准入 B 矩阵校验约 15KB，
// 默认 tiling A1+B1 约 72KB，L1 压缩后首查必然失败，只能经 LegalProtection 收缩恢复。
static std::string MakeCompileInfoWithL1(const std::string& base, uint32_t l1Size)
{
    std::string info = base;
    const std::string from = "\"L1_SIZE\": 524288";
    const std::string to = "\"L1_SIZE\": " + std::to_string(l1Size);
    size_t pos = info.find(from);
    if (pos != std::string::npos) {
        info.replace(pos, from.size(), to);
    }
    return info;
}

Conv3DBpInputV2TilingTestParam cases_params_950[] = {
    {"conv3d_dx_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {512, 512, 1, 1, 1},
     {512, 512, 1, 1, 1},
     {1, 512, 5, 32, 32},
     {1, 512, 5, 32, 32},
     {1, 512, 5, 32, 32},
     {1, 512, 5, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 512 512 512 512 32 32 5 32 32 5 32 32 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 "
     "1 1 1 512 176 1 256 64 176 4 4 1 1 256 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {512, 512, 3, 3, 3},
     {512, 512, 3, 3, 3},
     {1, 512, 5, 32, 32},
     {1, 512, 5, 32, 32},
     {1, 512, 7, 32, 32},
     {1, 512, 7, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 512 512 512 512 32 32 5 32 32 7 32 32 3 3 3 1 1 1 1 1 0 1 1 1 1 1 1 "
     "1 1 1 512 64 1 1024 16 64 45 45 3 1 1024 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_3_bf16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1, 41, 1, 26, 26},
     {1, 41, 1, 26, 26},
     {1, 1, 1, 2, 1},
     {1, 1, 1, 2, 1},
     {1, 41, 1, 32, 1},
     {1, 41, 1, 32, 1},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 23, 16},
     {0, 0, 8, 9, 12, 13},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     3,
     1,
     "3 2 2 2 1 1 1 16 4 4 1 0 0 1 0 0 0 1 41 1 41 1 1 1 1 2 1 1 32 1 1 26 26 1 1 1 23 16 0 8 12 17 16 13 12 1 "
     "1 1 1 16 1 32 208 16 52 52 1 1 32 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_4",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {128, 128, 3, 3, 3},
     {128, 128, 3, 3, 3},
     {8, 128, 20, 64, 64},
     {8, 128, 20, 64, 64},
     {8, 128, 22, 66, 66},
     {8, 128, 22, 66, 66},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 8 128 128 128 128 8 8 20 64 64 22 66 66 3 3 3 1 1 1 1 1 0 0 0 2 2 2 2 "
     "1 1 1 128 128 1 512 32 128 18 18 3 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_5_basic_block_fullload_bl1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {256, 128, 1, 1, 1},
     {256, 128, 1, 1, 1},
     {1, 256, 9, 128, 128},
     {1, 256, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 1 1 16 4 4 1 0 0 1 0 1 0 1 128 256 128 256 16 16 9 128 128 9 128 128 1 1 1 1 1 1 1 1 0 0 0 0 0 "
     "0 0 1 1 1 256 128 9 512 32 128 4 8 1 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_6_kernel_split",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {256, 3, 4, 4, 4},
     {256, 3, 4, 4, 4},
     {1, 256, 10, 130, 130},
     {1, 256, 10, 130, 130},
     {1, 3, 16, 256, 256},
     {1, 3, 16, 256, 256},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {3, 3, 3, 3, 3, 3},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     258,
     "32 2 2 2 2 2 1 16 4 4 1 0 0 1 1 0 0 1 3 256 3 256 16 16 10 130 130 16 256 256 4 4 4 1 1 2 2 2 3 3 3 0 0 0 "
     "0 1 1 1 256 16 1 512 32 16 16 16 4 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_6_kernel_split_cv_ratio_bad",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_CV_BAD,
     "float16",
     {5},
     {256, 3, 4, 4, 4},
     {256, 3, 4, 4, 4},
     {1, 256, 10, 130, 130},
     {1, 256, 10, 130, 130},
     {1, 3, 16, 256, 256},
     {1, 3, 16, 256, 256},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {3, 3, 3, 3, 3, 3},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},

    {"conv3d_dx_18_c04_cv_ratio_bad",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_CV_BAD,
     "bfloat16",
     {5},
     {1, 205, 1, 15, 15},
     {1, 205, 1, 15, 15},
     {2, 1, 1, 31, 194},
     {2, 1, 1, 31, 194},
     {2, 205, 1, 31, 194},
     {2, 205, 1, 31, 194},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 7, 7, 7, 7},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},

    {"conv3d_dx_26_depthwise_group_cv_ratio_bad",
     "3510",
     "3510",
     COMPILE_INFO_STR_950_CV_BAD,
     "bfloat16",
     {5},
     {128, 1, 1, 1, 1},
     {128, 1, 1, 1, 1},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     128,
     "NCDHW",
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},

    {"conv3d_dx_7_ndhwc",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1280, 1, 3, 3, 640},
     {1280, 1, 3, 3, 640},
     {1, 1, 32, 32, 1280},
     {1, 1, 32, 32, 1280},
     {1, 1, 32, 32, 640},
     {1, 1, 32, 32, 640},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     30,
     2,
     "30 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 640 1280 640 1280 80 80 1 32 32 1 32 32 1 3 3 1 1 1 1 1 0 1 1 1 1 1 "
     "1 1 1 1 1280 64 1 352 32 64 36 36 1 1 352 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_8_small_m",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {512, 512, 3, 3, 3},
     {512, 512, 3, 3, 3},
     {16, 512, 20, 16, 16},
     {16, 512, 20, 16, 16},
     {16, 512, 20, 16, 16},
     {16, 512, 20, 16, 16},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 1 0 0 16 512 512 512 512 32 32 20 16 16 20 16 16 3 3 3 1 1 1 1 1 1 1 1 1 1 "
     "1 1 1 1 1 512 256 1 256 48 256 48 3 3 1 256 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_9_small_mn",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {512, 128, 3, 3, 1},
     {512, 128, 3, 3, 1},
     {16, 512, 20, 8, 16},
     {16, 128, 20, 8, 16},
     {16, 128, 20, 8, 16},
     {16, 512, 20, 16, 16},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {1, 1, 1, 1, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 2 1 16 4 4 1 0 0 1 1 0 0 16 128 512 128 512 32 32 20 8 16 20 8 16 3 3 1 1 1 1 1 1 1 1 0 1 1 0 "
     "0 1 1 1 512 128 1 128 96 128 8 8 3 1 128 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_10",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {64, 64, 3, 3, 3},
     {64, 64, 3, 3, 3},
     {8, 64, 20, 64, 64},
     {8, 64, 20, 64, 64},
     {8, 64, 22, 66, 66},
     {8, 64, 22, 66, 66},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 8 64 64 64 64 4 4 20 64 64 22 66 66 3 3 3 1 1 1 1 1 0 0 0 2 2 2 2 1 1 "
     "1 64 64 1 992 16 64 18 18 3 1 990 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_11_f16_h256_id3_cin_less_16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {256, 4, 1, 1, 1},
     {256, 4, 1, 1, 1},
     {1, 256, 4, 60, 60},
     {1, 256, 4, 60, 60},
     {1, 4, 4, 60, 60},
     {1, 4, 4, 60, 60},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 4 256 4 256 16 16 4 60 60 4 60 60 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 1 1 "
     "1 256 16 1 464 32 16 4 4 1 1 464 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_12_small_shape",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {1280, 2560, 1, 1, 1},
     {1280, 2560, 1, 1, 1},
     {1, 1280, 1, 32, 32},
     {1, 1280, 1, 32, 32},
     {1, 2560, 1, 32, 32},
     {1, 2560, 1, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 2560 1280 2560 1280 80 80 1 32 32 1 32 32 1 1 1 1 1 1 1 1 0 0 0 0 0 "
     "0 0 1 1 1 1280 160 1 256 64 160 4 4 1 1 256 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_13_small_shape",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {1280, 2560, 1, 3, 3},
     {1280, 2560, 1, 3, 3},
     {1, 1280, 1, 32, 32},
     {1, 1280, 1, 32, 32},
     {1, 2560, 1, 32, 32},
     {1, 2560, 1, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 2560 1280 2560 1280 80 80 1 32 32 1 32 32 1 3 3 1 1 1 1 1 0 1 1 1 1 "
     "1 1 1 1 1 1280 80 1 512 32 80 27 27 1 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_14_small_shape",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1280, 640, 1, 1, 1},
     {1280, 640, 1, 1, 1},
     {1, 1280, 1, 32, 32},
     {1, 1280, 1, 32, 32},
     {1, 640, 1, 32, 32},
     {1, 640, 1, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 640 1280 640 1280 80 80 1 32 32 1 32 32 1 1 1 1 1 1 1 1 0 0 0 0 0 0 "
     "0 1 1 1 1280 160 1 128 96 160 6 3 1 1 128 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_15_small_shape",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1280, 640, 1, 3, 3},
     {1280, 640, 1, 3, 3},
     {1, 1280, 1, 32, 32},
     {1, 1280, 1, 32, 32},
     {1, 640, 1, 32, 32},
     {1, 640, 1, 32, 32},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     30,
     1,
     "30 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 640 1280 640 1280 80 80 1 32 32 1 32 32 1 3 3 1 1 1 1 1 0 1 1 1 1 1 "
     "1 1 1 1 1280 64 1 352 32 64 36 36 1 1 352 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_37_small_shape_min_task_cnt",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {16, 16, 1, 1, 1},
     {16, 16, 1, 1, 1},
     {1, 16, 1, 8, 8},
     {1, 16, 1, 8, 8},
     {1, 16, 1, 8, 8},
     {1, 16, 1, 8, 8},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     1,
     1,
     "1 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 16 16 16 16 1 1 1 8 8 1 8 8 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 1 1 1 16 "
     "16 1 64 16 16 1 1 1 1 64 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_38_small_shape_task_cnt_below_threshold",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1024, 1024, 1, 1, 1},
     {1024, 1024, 1, 1, 1},
     {1, 1024, 1, 71, 71},
     {1, 1024, 1, 71, 71},
     {1, 1024, 1, 71, 71},
     {1, 1024, 1, 71, 71},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 1024 1024 1024 1024 64 64 1 71 71 1 71 71 1 1 1 1 1 1 1 1 0 0 0 0 0 "
     "0 0 1 1 1 1024 128 1 432 32 128 2 16 1 1 432 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_39_fullload_task_cnt_reach_threshold",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {128, 1024, 1, 1, 1},
     {128, 1024, 1, 1, 1},
     {1, 128, 1, 64, 80},
     {1, 128, 1, 64, 80},
     {1, 1024, 1, 64, 80},
     {1, 1024, 1, 64, 80},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 1 1 16 4 4 1 0 0 1 0 1 0 1 1024 128 1024 128 8 8 1 64 80 1 64 80 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 "
     "1 1 1 128 512 1 64 32 512 4 4 1 1 320 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {3, 64, 3, 3, 3},
     {3, 64, 3, 3, 3},
     {16, 3, 20, 128, 128},
     {16, 3, 20, 128, 128},
     {16, 64, 22, 130, 130},
     {16, 64, 22, 130, 130},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     65536,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 16 64 3 64 3 1 1 20 128 128 22 130 130 3 3 3 1 1 1 1 1 0 0 0 2 2 2 2 "
     "1 1 1 4 64 1 1024 16 64 3 3 3 1 1024 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_17",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {4, 320, 1, 3, 3},
     {4, 320, 1, 3, 3},
     {1, 4, 1, 128, 128},
     {1, 4, 1, 128, 128},
     {1, 320, 1, 128, 128},
     {1, 320, 1, 128, 128},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     65536,
     "32 2 2 2 2 1 1 16 4 4 1 0 0 1 0 1 0 1 320 4 320 4 1 1 1 128 128 1 128 128 1 3 3 1 1 1 1 1 0 1 1 1 1 1 1 1 "
     "1 1 4 320 1 96 48 320 1 1 1 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_18_c04_random",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1, 205, 1, 15, 15},
     {1, 205, 1, 15, 15},
     {2, 1, 1, 31, 194},
     {2, 1, 1, 31, 194},
     {2, 205, 1, 31, 194},
     {2, 205, 1, 31, 194},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 7, 7, 7, 7},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     65536,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 2 205 1 205 1 1 1 1 31 194 1 31 194 1 15 15 1 1 1 1 1 0 7 7 7 7 7 7 1 "
     "1 1 1 64 1 752 16 64 57 57 1 1 752 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_19",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {1, 1152, 120, 8, 8},
     {1, 1152, 120, 8, 8},
     {1, 4, 120, 16, 16},
     {1, 4, 120, 16, 16},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 16 4 4 1 0 0 1 0 1 0 1 4 1152 4 1152 72 72 120 8 8 120 16 16 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 "
     "1 1 1 1152 16 15 64 256 16 18 18 1 1 64 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_20_f16_h256_weight_ncdhw",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {256, 256, 4, 4, 4},
     {256, 256, 4, 4, 4},
     {1, 256, 4, 60, 60},
     {1, 256, 4, 60, 60},
     {1, 256, 10, 122, 122},
     {1, 256, 10, 122, 122},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     258,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 1 0 0 1 256 256 256 256 16 16 4 60 60 10 122 122 4 4 4 1 1 2 2 2 0 0 0 3 3 "
     "3 3 1 1 1 256 128 1 496 32 128 12 12 4 1 488 0 0 0 0 0 0 0 1 0 "},
    {"conv3d_dx_21_f16_h256_weight_ndhwc",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {256, 4, 4, 4, 256},
     {256, 4, 4, 4, 256},
     {1, 256, 4, 60, 60},
     {1, 256, 4, 60, 60},
     {1, 256, 10, 122, 122},
     {1, 256, 10, 122, 122},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     258,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 1 256 256 256 256 16 16 4 60 60 10 122 122 4 4 4 1 1 2 2 2 0 0 0 3 3 "
     "3 3 1 1 1 256 128 1 496 32 128 12 12 4 1 488 0 0 0 0 0 0 0 1 0 "},
    {"conv3d_dx_22_soc_version_invalid",
     "8888",
     "8888",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {1152, 4, 1, 2, 2},
     {1152, 4, 1, 2, 2},
     {1, 1152, 120, 8, 8},
     {1, 1152, 120, 8, 8},
     {1, 4, 120, 16, 16},
     {1, 4, 120, 16, 16},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     false,
     11,
     0,
     ""},
    // 基本块精度看护用例
    {"conv3d_dx_23_hifloat32_bs32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {128, 96, 1, 1, 1},
     {128, 96, 1, 1, 1},
     {32, 128, 1, 56, 56},
     {32, 128, 1, 56, 56},
     {32, 96, 1, 56, 56},
     {32, 96, 1, 56, 56},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 1 1 8 3 3 1 0 0 1 0 1 0 32 96 128 96 128 16 16 1 56 56 1 56 56 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 1 "
     "1 1 128 96 1 672 8 96 8 16 1 1 3136 0 0 0 0 0 0 0 0 0 "},
    // 8bit待优化用例
    {"conv3d_dx_24_hifloat8",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "hifloat8",
     {5},
     {20, 479, 1, 4, 3},
     {20, 479, 1, 4, 3},
     {4, 20, 1, 146, 118},
     {4, 20, 1, 146, 118},
     {4, 479, 1, 147, 118},
     {4, 479, 1, 147, 118},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 32 5 5 1 0 0 1 1 0 0 4 479 20 479 20 1 1 1 146 118 1 147 118 1 4 3 1 1 1 1 1 0 1 1 2 2 1 1 "
     "1 1 1 20 128 1 512 64 128 6 6 1 1 512 0 0 0 0 0 0 0 0 0 "},
    // 32bit待优化用例
    {"conv3d_dx_25_hifloat32_bs32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {32, 128, 1, 3, 3},
     {32, 128, 1, 3, 3},
     {32, 32, 1, 7, 7},
     {32, 32, 1, 7, 7},
     {32, 128, 1, 7, 7},
     {32, 128, 1, 7, 7},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 2 1 8 3 3 1 0 0 1 1 0 0 32 128 32 128 32 4 4 1 7 7 1 7 7 1 3 3 1 1 1 1 1 0 1 1 1 1 1 1 1 1 1 "
     "32 128 1 64 48 128 3 3 1 1 49 0 0 0 0 0 0 0 0 0 "},
    // depthwise group bf16用例
    {"conv3d_dx_26_depthwise_group_bf16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {128, 1, 1, 1, 1},
     {128, 1, 1, 1, 1},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     128,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 16 4 4 16 0 0 1 0 1 0 1 128 128 16 16 8 1 9 128 128 9 128 128 1 1 1 8 128 1 1 1 0 0 0 0 0 "
     "0 0 1 1 1 16 16 9 512 16 16 1 1 1 1 4096 0 0 0 0 0 0 0 0 0 "},
    // general group bf16用例
    {"conv3d_dx_27_general_group_bf16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {128, 2, 1, 1, 1},
     {128, 2, 1, 1, 1},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     64,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 16 4 4 8 0 0 1 0 1 0 1 128 128 16 16 8 1 9 128 128 9 128 128 1 1 1 8 64 1 1 1 0 0 0 0 0 0 "
     "0 1 1 1 16 16 9 512 16 16 1 1 1 1 4096 0 0 0 0 0 0 0 0 0 "},
    // depthwise group fp32用例
    {"conv3d_dx_28_depthwise_group_fp32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {128, 1, 1, 1, 1},
     {128, 1, 1, 1, 1},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     128,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 8 3 3 16 0 0 1 0 1 0 1 128 128 16 16 16 2 9 128 128 9 128 128 1 1 1 8 128 1 1 1 0 0 0 0 0 "
     "0 0 1 1 1 16 16 9 512 16 16 1 1 1 1 4096 0 0 0 0 0 0 0 0 0 "},
    // general group fp32用例
    {"conv3d_dx_29_general_group_fp32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {128, 2, 1, 1, 1},
     {128, 2, 1, 1, 1},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     {1, 128, 9, 128, 128},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     64,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 8 3 3 8 0 0 1 0 1 0 1 128 128 16 16 16 2 9 128 128 9 128 128 1 1 1 8 64 1 1 1 0 0 0 0 0 0 "
     "0 1 1 1 16 16 9 512 16 16 1 1 1 1 4096 0 0 0 0 0 0 0 0 0 "},
    // A:NCDHW,B:NCDHW;dtype:bf16/fp16
    {"conv3d_dx_30_NCDHW_NCDHW_bf16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {7, 47, 3, 4, 4},
     {7, 47, 3, 4, 4},
     {8, 7, 1, 39, 11},
     {8, 7, 1, 39, 11},
     {8, 47, 3, 80, 24},
     {8, 47, 3, 80, 24},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     258,
     "32 2 2 2 1 1 1 16 4 4 1 0 0 1 0 0 0 8 47 7 47 7 1 1 1 39 11 3 80 24 3 4 4 1 1 2 2 2 0 0 0 3 3 3 3 1 1 1 7 "
     "48 1 256 64 48 1 1 3 1 252 0 0 0 0 0 0 1 1 0 "},
    // A:NCDHW,B:NCDHW;dtype:hf32/fp32
    {"conv3d_dx_31_NCDHW_NCDHW_fp32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {7, 47, 3, 4, 4},
     {7, 47, 3, 4, 4},
     {8, 7, 1, 39, 11},
     {8, 7, 1, 39, 11},
     {8, 47, 3, 80, 24},
     {8, 47, 3, 80, 24},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     258,
     "32 2 2 2 1 1 1 8 3 3 1 0 0 1 0 0 0 8 47 7 47 7 1 1 1 39 11 3 80 24 3 4 4 1 1 2 2 2 0 0 0 3 3 3 3 1 1 1 7 "
     "48 1 256 32 48 1 1 3 1 252 0 0 0 0 0 0 1 1 0 "},
    // A:NCDHW,B:DHWCN;dtype:bf16/fp16
    {"conv3d_dx_32_NCDHW_DHWCN_bf16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {3, 4, 4, 47, 7},
     {3, 4, 4, 47, 7},
     {8, 7, 1, 39, 11},
     {8, 7, 1, 39, 11},
     {8, 47, 3, 80, 24},
     {8, 47, 3, 80, 24},
     ge::FORMAT_ND,
     ge::FORMAT_DHWCN,
     ge::FORMAT_DHWCN,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 8 47 7 47 7 1 1 1 39 11 3 80 24 3 4 4 1 1 2 2 2 0 0 0 3 3 3 3 1 1 1 7 "
     "48 1 960 16 48 16 16 3 1 960 0 0 0 0 0 0 0 0 0 "},
    // kernel拆分stride大于2用例
    {"conv3d_dx_33_kernel_16_stride_2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 1, 16, 16, 192},
     {64, 1, 16, 16, 192},
     {1, 64, 2, 55, 55},
     {1, 64, 2, 55, 55},
     {1, 192, 2, 124, 124},
     {1, 192, 2, 124, 124},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 1 2 1 1 16 4 4 1 0 0 1 0 0 0 1 192 64 192 64 4 4 2 55 55 2 124 124 1 16 16 1 1 1 2 2 0 0 0 15 15 "
     "15 15 1 1 1 64 96 1 496 32 96 64 64 1 1 496 0 0 0 0 0 0 0 0 0 "},
    // kernel拆分stride大于2 ncdhw用例
    {"conv3d_dx_34_kernel_16_stride_2_ncdhw",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 192, 1, 16, 16},
     {64, 192, 1, 16, 16},
     {1, 64, 2, 55, 55},
     {1, 64, 2, 55, 55},
     {1, 192, 2, 124, 124},
     {1, 192, 2, 124, 124},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 1 2 1 1 16 4 4 1 0 0 1 1 0 0 1 192 64 192 64 4 4 2 55 55 2 124 124 1 16 16 1 1 1 2 2 0 0 0 15 15 "
     "15 15 1 1 1 64 96 1 496 32 96 64 64 1 1 496 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_35_kernel_16_stride_2_ncdhw",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 192, 1, 16, 24},
     {64, 192, 1, 16, 24},
     {1, 64, 2, 55, 51},
     {1, 64, 2, 55, 51},
     {1, 192, 2, 124, 124},
     {1, 192, 2, 124, 124},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 1 2 1 1 16 4 4 1 0 0 1 1 0 0 1 192 64 192 64 4 4 2 55 51 2 124 124 1 16 24 1 1 1 2 2 0 0 0 15 15 "
     "23 23 1 1 1 64 64 1 992 16 64 192 192 1 1 992 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_36_kernel_10_stride_5_pad_3",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 192, 1, 10, 10},
     {64, 192, 1, 10, 10},
     {1, 64, 1, 24, 24},
     {1, 64, 1, 24, 24},
     {1, 192, 1, 119, 119},
     {1, 192, 1, 119, 119},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 5, 5},
     {0, 0, 3, 3, 3, 3},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 1 0 0 1 192 64 192 64 4 4 1 24 24 1 119 119 1 10 10 1 1 1 5 5 0 3 3 6 6 6 6 "
     "1 1 1 64 96 1 480 32 96 20 20 1 1 480 0 0 0 0 0 0 0 0 0 "},
    // 测试CalGroup日志
    {
        "conv3d_dx_filter_c_shape_zero_failed",
        "3510",
        "3510",
        COMPILE_INFO_STR_950,
        "bfloat16",
        {5},
        {1, 0, 4, 1, 1},
        {1, 0, 4, 1, 1},
        {1, 257, 1, 89, 63},
        {1, 257, 1, 89, 63},
        {1, 257, 4, 1, 1},
        {1, 257, 4, 1, 1},
        ge::FORMAT_ND,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        ge::FORMAT_NCDHW,
        {1, 1, 1, 1, 1},
        {0, 0, 44, 44, 31, 31},
        {1, 1, 29, 1, 1},
        1,
        "NCDHW",
        0,
        "",
        0,
        true,
        false,
        11,
        1684275408,
        "",
    },
    {"conv3d_dx_NCDHW_full_load_is_not_divisible",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {56, 25, 1, 1, 5},
     {56, 25, 1, 1, 5},
     {100, 56, 1, 1, 28},
     {100, 56, 1, 1, 28},
     {100, 25, 1, 1, 60},
     {100, 25, 1, 1, 60},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 1 1 16 4 4 1 0 0 1 0 1 0 100 25 56 25 56 4 4 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 0 0 0 4 5 1 1 1 "
     "56 32 1 64 240 32 2 2 1 1 64 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_NCDHW_full_load_is_divisible",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {56, 25, 1, 1, 5},
     {56, 25, 1, 1, 5},
     {320, 56, 1, 1, 28},
     {320, 56, 1, 1, 28},
     {320, 25, 1, 1, 60},
     {320, 25, 1, 1, 60},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 1 1 16 4 4 1 0 0 1 0 1 0 320 25 56 25 56 4 4 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 0 0 0 4 5 1 1 1 "
     "56 32 1 64 240 32 2 2 1 1 60 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_NDHWC_full_load_is_not_divisible",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {56, 1, 1, 5, 25},
     {56, 1, 1, 5, 25},
     {100, 1, 1, 28, 56},
     {100, 1, 1, 28, 56},
     {100, 1, 1, 60, 25},
     {100, 1, 1, 60, 25},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 2, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 8 3 3 1 0 0 1 0 1 0 100 25 56 25 56 7 7 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 0 0 0 4 5 1 1 1 "
     "56 32 1 64 120 32 3 3 1 1 64 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_NDHWC_full_load_is_divisible",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {56, 1, 1, 5, 25},
     {56, 1, 1, 5, 25},
     {320, 1, 1, 28, 56},
     {320, 1, 1, 28, 56},
     {320, 1, 1, 60, 25},
     {320, 1, 1, 60, 25},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 2, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 8 3 3 1 0 0 1 0 1 0 320 25 56 25 56 7 7 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 0 0 0 4 5 1 1 1 "
     "56 32 1 64 120 32 3 3 1 1 60 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_tiling_hk_wi_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {128, 16, 1, 768, 1},
     {128, 16, 1, 768, 1},
     {1, 128, 1, 255, 1},
     {1, 128, 1, 255, 1},
     {1, 16, 1, 512, 1},
     {1, 16, 1, 512, 1},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 255, 255, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     1,
     131073,
     "1 2 2 2 2 2 1 16 4 4 1 0 1 1 0 0 0 1 16 128 16 128 8 8 1 255 1 1 512 1 1 768 1 1 1 1 1 1 0 255 0 512 512 "
     "0 0 1 1 1 128 16 1 256 32 16 2 2 1 1 512 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_strideD_greater_than_kernelD_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {1, 2, 3, 7, 4},
     {1, 2, 3, 7, 4},
     {20, 1, 1, 2, 8},
     {20, 1, 1, 2, 8},
     {20, 2, 3, 34, 35},
     {20, 2, 3, 34, 35},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 7, 15, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 3, 9},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 2 2 2 1 16 4 4 1 0 1 1 0 0 0 20 2 1 2 1 1 1 1 2 8 3 34 35 3 7 4 1 1 7 15 1 0 0 0 18 18 27 27 1 3 9 "
     "1 16 1 496 32 16 14 14 3 1 490 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_strideD_greater_than_kernelD_2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {226, 206, 2, 2, 8},
     {226, 206, 2, 2, 8},
     {28, 226, 1, 3, 2},
     {28, 226, 1, 3, 2},
     {28, 206, 10, 22, 9},
     {28, 206, 10, 22, 9},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 9, 10, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 9, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 16 4 4 1 0 1 1 1 0 0 28 206 226 206 226 15 15 1 3 2 10 22 9 2 2 8 1 1 9 10 1 0 0 0 1 1 7 7 "
     "9 1 1 226 208 1 208 64 208 32 4 2 1 208 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_ascend950_kb_case1_9589_fp32_batch64_cin128_cout256_k5x5_s2x2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {256, 128, 1, 5, 5},
     {256, 128, 1, 5, 5},
     {64, 256, 1, 16, 16},
     {64, 256, 1, 16, 16},
     {64, 128, 1, 32, 32},
     {64, 128, 1, 32, 32},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 2, 1, 2},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     1,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 8 3 3 1 1 0 1 1 0 0 64 128 256 128 256 32 32 1 16 16 1 32 32 1 5 5 1 1 1 2 2 0 1 1 3 2 3 2 "
     "1 1 1 256 128 1 512 16 128 25 25 1 1 512 0 80 16 1 0 0 0 0 0 "},
    {"conv3d_dx_ascend950_kb_case2_9589_fp32_batch64_cin32_cout128_k5x5_s2x2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {128, 32, 1, 5, 5},
     {128, 32, 1, 5, 5},
     {64, 128, 1, 32, 32},
     {64, 128, 1, 32, 32},
     {64, 32, 1, 64, 64},
     {64, 32, 1, 64, 64},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 2, 1, 2},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     1,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 2 1 8 3 3 1 1 0 1 1 0 0 64 32 128 32 128 16 16 1 32 32 1 64 64 1 5 5 1 1 1 2 2 0 1 1 3 2 3 2 1 "
     "1 1 128 32 1 1024 8 32 75 75 1 1 1024 0 80 48 1 0 0 0 0 0 "},
    {"conv3d_dx_ascend950_kb_case1_958b_fp32_batch64_cin128_cout256_k5x5_s2x2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {256, 128, 1, 5, 5},
     {256, 128, 1, 5, 5},
     {64, 256, 1, 16, 16},
     {64, 256, 1, 16, 16},
     {64, 128, 1, 32, 32},
     {64, 128, 1, 32, 32},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 2, 1, 2},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     1,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 8 3 3 1 1 0 1 1 0 0 64 128 256 128 256 32 32 1 16 16 1 32 32 1 5 5 1 1 1 2 2 0 1 1 3 2 3 2 "
     "1 1 1 256 128 1 512 16 128 25 25 1 1 512 0 80 16 1 0 0 0 0 0 "},
    {"conv3d_dx_ascend950_kb_case2_958b_fp32_batch64_cin32_cout128_k5x5_s2x2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {128, 32, 1, 5, 5},
     {128, 32, 1, 5, 5},
     {64, 128, 1, 32, 32},
     {64, 128, 1, 32, 32},
     {64, 32, 1, 64, 64},
     {64, 32, 1, 64, 64},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 2, 1, 2},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     1,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 2 1 8 3 3 1 1 0 1 1 0 0 64 32 128 32 128 16 16 1 32 32 1 64 64 1 5 5 1 1 1 2 2 0 1 1 3 2 3 2 1 "
     "1 1 128 32 1 1024 8 32 75 75 1 1 1024 0 80 48 1 0 0 0 0 0 "},
    {"conv3d_dx_kernel_split_h_NDHWC_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {16, 16, 3, 5, 5},
     {16, 16, 3, 5, 5},
     {5, 16, 64, 64, 16},
     {5, 16, 64, 64, 16},
     {5, 46, 192, 192, 16},
     {5, 46, 192, 192, 16},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 3, 3, 3, 1},
     {1, 1, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 2 2 2 1 8 3 3 1 0 0 1 1 0 0 5 16 16 16 16 2 2 16 64 64 46 192 192 3 5 5 1 1 3 3 3 1 1 1 3 3 3 3 1 "
     "1 1 16 16 1 960 8 16 10 10 3 1 960 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_kernel_split_h_NDHWC_2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {32, 32, 1, 6, 6},
     {32, 32, 1, 6, 6},
     {1, 1, 40, 40, 32},
     {1, 1, 40, 40, 32},
     {1, 1, 160, 160, 32},
     {1, 1, 160, 160, 32},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 4, 4, 1},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     32,
     514,
     "32 2 2 1 2 2 1 8 3 3 1 0 0 1 1 0 0 1 32 32 32 32 4 4 1 40 40 1 160 160 1 6 6 1 1 1 4 4 0 1 1 4 4 4 4 1 1 "
     "1 32 32 1 800 8 32 24 24 1 1 800 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_split_k_NCDHW_1",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {324, 120, 2, 97, 97},
     {324, 120, 2, 97, 97},
     {2, 324, 67, 9, 7},
     {2, 324, 67, 9, 7},
     {2, 120, 241, 71, 41},
     {2, 120, 241, 71, 41},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 8, 6},
     {0, 0, 93, 93, 94, 94},
     {1, 1, 108, 2, 2},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     131073,
     "32 2 2 1 2 2 1 16 4 4 1 0 1 1 0 0 0 2 120 324 120 324 21 21 67 9 7 241 71 41 2 97 97 1 1 2 8 6 0 93 94 99 "
     "99 98 98 108 2 2 324 64 1 96 16 64 97 97 2 1 96 0 80 4 1 1 0 0 0 0 "},
    {"conv3d_dx_split_k_NCDHW_2",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {553, 721, 1, 9, 8},
     {553, 721, 1, 9, 8},
     {153, 553, 1, 6, 6},
     {153, 553, 1, 6, 6},
     {153, 721, 1, 14, 13},
     {153, 721, 1, 14, 13},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     1,
     "32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 153 721 553 721 553 35 35 1 6 6 1 14 13 1 9 8 1 1 1 1 1 0 0 0 8 8 7 7 "
     "1 1 1 553 112 1 128 96 112 12 12 1 1 128 0 448 105 1 1 0 0 0 0 "},
    {"conv3d_dx_split_k_NCDHW_3",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {553, 721, 1, 9, 8},
     {553, 721, 1, 9, 8},
     {153, 553, 1, 6, 6},
     {153, 553, 1, 6, 6},
     {153, 721, 1, 14, 13},
     {153, 721, 1, 14, 13},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 1 2 2 1 8 3 3 1 0 0 1 1 0 0 153 721 553 721 553 70 70 1 6 6 1 14 13 1 9 8 1 1 1 1 1 0 0 0 8 8 7 7 "
     "1 1 1 553 112 1 128 48 112 12 12 1 1 128 0 24 1 1 0 0 0 0 0 "},
    {"conv3d_dx_split_k_NCDHW_NDHWC_bfloat16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {553, 1, 9, 8, 121},
     {553, 1, 9, 8, 121},
     {1, 553, 1, 6, 6},
     {1, 553, 1, 6, 6},
     {1, 121, 1, 14, 13},
     {1, 121, 1, 14, 13},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     4,
     1,
     "4 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 121 553 121 553 35 35 1 6 6 1 14 13 1 9 8 1 1 1 1 1 0 0 0 8 8 7 7 1 "
     "1 1 553 64 1 96 96 64 12 12 1 1 91 0 448 105 1 1 0 0 0 0 "},
    {"conv3d_dx_split_k_NDHWC_DHWCN_fp16",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float16",
     {5},
     {1, 4, 1, 3, 30807},
     {1, 4, 1, 3, 30807},
     {1, 1, 1, 60004, 30807},
     {1, 1, 1, 60004, 30807},
     {1, 1, 2, 60004, 3},
     {1, 1, 2, 60004, 3},
     ge::FORMAT_ND,
     ge::FORMAT_DHWCN,
     ge::FORMAT_DHWCN,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     2,
     196610,
     "2 2 2 2 2 2 1 16 4 4 1 0 1 1 0 0 0 1 3 30807 3 30807 1926 1926 1 1 60004 1 2 60004 1 4 1 1 1 1 1 1 0 1 0 "
     "2 2 0 0 1 1 1 30807 16 1 256 32 16 15 15 1 1 60004 0 8192 6231 1 1 0 0 0 0 "},
    {"conv3d_dx_split_k_NDHWC_DHWCN_fp32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "float32",
     {5},
     {1, 4, 1, 3, 30807},
     {1, 4, 1, 3, 30807},
     {1, 1, 1, 60004, 30807},
     {1, 1, 1, 60004, 30807},
     {1, 1, 2, 60004, 3},
     {1, 1, 2, 60004, 3},
     ge::FORMAT_ND,
     ge::FORMAT_DHWCN,
     ge::FORMAT_DHWCN,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 1, 1},
     {0, 0, 1, 1, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     2,
     196610,
     "2 2 2 2 2 2 1 8 3 3 1 0 1 1 0 0 0 1 3 30807 3 30807 3851 3851 1 1 60004 1 2 60004 1 4 1 1 1 1 1 1 0 1 0 2 "
     "2 0 0 1 1 1 30807 16 1 256 16 16 15 15 1 1 60004 0 8192 6231 1 0 0 0 0 0 "},
    {"conv3d_dx_dtype_unsupported_int32",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "int32",
     {5},
     {64, 64, 3, 3, 3},
     {64, 64, 3, 3, 3},
     {8, 64, 20, 64, 64},
     {8, 64, 20, 64, 64},
     {8, 64, 22, 66, 66},
     {8, 64, 22, 66, 66},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},
    {"conv3d_dx_dilation_w_invalid",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 64, 3, 3, 3},
     {64, 64, 3, 3, 3},
     {8, 64, 20, 64, 64},
     {8, 64, 20, 64, 64},
     {8, 64, 22, 66, 66},
     {8, 64, 22, 66, 66},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 0},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},
    {"conv3d_dx_filter_channel_not_divisible_y_channel",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {3, 3, 3, 3, 3},
     {3, 3, 3, 3, 3},
     {1, 7, 5, 5, 5},
     {1, 7, 5, 5, 5},
     {1, 7, 7, 7, 7},
     {1, 7, 7, 7, 7},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},
    {"conv3d_dx_out_backprop_shape_dim_invalid",
     "3510",
     "3510",
     COMPILE_INFO_STR_950,
     "bfloat16",
     {5},
     {64, 64, 3, 3, 3},
     {64, 64, 3, 3, 3},
     {1, 64, 5, 5},
     {1, 64, 5, 5},
     {1, 64, 7, 7, 7},
     {1, 64, 7, 7, 7},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     false,
     32,
     0,
     ""},
    {"conv3d_dx_a6_inner_product_bf16",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "bfloat16",
     {5},
     {3, 64, 3, 3, 3},
     {3, 64, 3, 3, 3},
     {16, 3, 20, 128, 128},
     {16, 3, 20, 128, 128},
     {16, 64, 22, 130, 130},
     {16, 64, 22, 130, 130},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     64,
     65536,
     "64 2 2 1 1 2 1 16 4 4 1 0 0 1 0 0 0 16 64 3 64 3 1 1 20 128 128 22 130 130 3 3 3 1 1 1 1 1 0 0 "
     "0 2 2 2 2 1 1 1 4 64 1 1024 16 64 3 3 3 1 1024 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_l0c_tradeoff_c512_256",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float16",
     {5},
     {4, 512, 1, 3, 3},
     {4, 512, 1, 3, 3},
     {1, 4, 1, 256, 256},
     {1, 4, 1, 256, 256},
     {1, 512, 1, 256, 256},
     {1, 512, 1, 256, 256},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     64,
     65536,
     "64 2 2 1 2 1 1 16 4 4 1 0 0 1 0 1 0 1 512 4 512 4 1 1 1 256 256 1 256 256 1 3 3 1 1 1 1 1 0 1 "
     "1 1 1 1 1 1 1 1 4 512 1 128 32 512 2 2 1 1 1024 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_l0c_tradeoff_snap_768",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float16",
     {5},
     {4, 512, 1, 3, 3},
     {4, 512, 1, 3, 3},
     {1, 4, 1, 192, 256},
     {1, 4, 1, 192, 256},
     {1, 512, 1, 192, 256},
     {1, 512, 1, 192, 256},
     ge::FORMAT_ND,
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
     0,
     "",
     0,
     true,
     true,
     48,
     65536,
     "48 2 2 1 2 1 1 16 4 4 1 0 0 1 0 1 0 1 512 4 512 4 1 1 1 192 256 1 192 256 1 3 3 1 1 1 1 1 0 1 "
     "1 1 1 1 1 1 1 1 4 512 1 128 32 512 2 2 1 1 1024 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_full_load_divisible",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "bfloat16",
     {5},
     {56, 25, 1, 1, 5},
     {56, 25, 1, 1, 5},
     {320, 56, 1, 1, 28},
     {320, 56, 1, 1, 28},
     {320, 25, 1, 1, 60},
     {320, 25, 1, 1, 60},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     64,
     1,
     "64 2 2 2 1 1 1 16 4 4 1 0 0 1 0 1 0 320 25 56 25 56 4 4 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 "
     "0 0 0 4 5 1 1 1 56 32 1 64 256 32 2 2 1 1 60 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_fp32_dtype_guard_9202",
     "9202",
     "9202",
     COMPILE_INFO_STR_960,
     "float32",
     {5},
     {56, 1, 1, 5, 25},
     {56, 1, 1, 5, 25},
     {100, 1, 1, 28, 56},
     {100, 1, 1, 28, 56},
     {100, 1, 1, 60, 25},
     {100, 1, 1, 60, 25},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 2, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NDHWC",
     0,
     "",
     0,
     true,
     true,
     64,
     2,
     "64 2 2 2 1 1 1 8 3 3 1 0 0 1 0 1 0 100 25 56 25 56 7 7 1 1 28 1 1 60 1 1 5 1 1 1 1 2 0 0 "
     "0 0 0 4 5 1 1 1 56 32 1 64 128 32 3 3 1 1 64 0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_hkwk_capped_wk",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float16",
     {5},
     {32, 32, 1, 31, 31},
     {32, 32, 1, 31, 31},
     {1, 32, 4, 46, 511},
     {1, 32, 4, 46, 511},
     {1, 32, 4, 76, 8191},
     {1, 32, 4, 76, 8191},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 16},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     64,
     196609,
     "64 2 2 2 2 2 1 16 4 4 1 0 1 1 0 0 0 1 32 32 32 32 2 2 4 46 511 4 76 8191 1 31 31 1 1 1 1 16 0 0 "
     "0 30 30 30 30 1 1 1 32 32 1 256 16 32 1 1 1 1 8191 0 0 0 0 0 0 0 0 0 "},
    // L1=64KB: fullLoad 准入(B≈15KB)通过, 默认 tiling A1+B1≈72KB 首查失败,
    // LegalProtection 收缩基本块(baseK 16→8)后恢复。覆盖 fullLoad DoLibApiTiling 兜底后
    // 重设核间切分 + 兜底后再校验(合法)分支
    {"conv3d_dx_40_l1_fullload_shrink_recover",
     "3510",
     "3510",
     MakeCompileInfoWithL1(COMPILE_INFO_STR_950, 65536),
     "float32",
     {5},
     {117, 16, 1, 1, 1},
     {117, 16, 1, 1, 1},
     {32, 117, 32, 101, 1},
     {32, 117, 32, 101, 1},
     {32, 16, 32, 1106, 1},
     {32, 16, 32, 1106, 1},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 11, 12},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     2,
     "32 2 2 2 2 1 1 8 3 3 1 0 1 1 0 1 0 32 16 117 16 117 15 15 32 101 1 32 1106 1 1 1 1 1 1 1 11 12 0 0 "
     "0 0 5 0 0 1 1 1 117 16 32 512 8 16 1 15 1 1 1106 0 0 0 0 0 0 0 0 0 "},
    // L1=16KB: fullLoad B 矩阵准入不再满足, 切换 inner 模板; 默认 tiling 首查失败,
    // 经 LegalProtection 收缩(关 A1 双缓冲/降 stepK)后恢复。覆盖 inner 兜底后再校验分支
    {"conv3d_dx_41_l1_deep_shrink_recover",
     "3510",
     "3510",
     MakeCompileInfoWithL1(COMPILE_INFO_STR_950, 16384),
     "float32",
     {5},
     {117, 16, 1, 1, 1},
     {117, 16, 1, 1, 1},
     {32, 117, 32, 101, 1},
     {32, 117, 32, 101, 1},
     {32, 16, 32, 1106, 1},
     {32, 16, 32, 1106, 1},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 11, 12},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     32,
     196610,
     "32 2 2 2 1 1 1 8 3 3 1 0 1 1 0 0 0 32 16 117 16 117 15 15 32 101 1 32 1106 1 1 1 1 1 1 1 11 12 0 0 "
     "0 0 5 0 0 1 1 1 117 16 1 16 8 16 1 1 1 1 1 0 0 0 0 0 0 0 0 0 "},
    // L1=8KB: inner 模板 LegalProtection 收缩后仍超 L1, tiling 失败并报
    // params exceed max L1 limit。覆盖 DoLibApiTiling 兜底后仍不合法的报错返回路径
    {"conv3d_dx_42_l1_exceed_unrecoverable",
     "3510",
     "3510",
     MakeCompileInfoWithL1(COMPILE_INFO_STR_950, 8192),
     "float32",
     {5},
     {117, 16, 1, 1, 1},
     {117, 16, 1, 1, 1},
     {32, 117, 32, 101, 1},
     {32, 117, 32, 101, 1},
     {32, 16, 32, 1106, 1},
     {32, 16, 32, 1106, 1},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 11, 12},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     false,
     0,
     0,
     ""},
    {"conv3d_dx_a6_kernel_split_hw11_low_parallel",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float32",
     {5},
     {2048, 1, 1, 1, 1024},
     {2048, 1, 1, 1, 1024},
     {2, 2048, 1, 18, 18},
     {2, 2048, 1, 18, 18},
     {2, 1024, 1, 36, 36},
     {2, 1024, 1, 36, 36},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     0,
     "",
     0,
     true,
     true,
     48,
     258,
     "48 2 2 2 2 2 1 8 3 3 1 0 1 1 0 0 0 2 1024 2048 1024 2048 256 256 1 18 18 1 36 36 1 1 1 1 1 2 2 2 0 0 0 0 1 0 1 "
     "1 1 1 2048 128 1 112 64 128 3 3 1 1 108 0 0 0 0 0 0 0 1 0 "},
    {"conv3d_dx_a6_kernel_split_hw_workspace_over_direct",
     "9201",
     "9201",
     COMPILE_INFO_STR_960_UB384,
     "float16",
     {5},
     {320, 320, 1, 3, 3},
     {320, 1, 3, 3, 320},
     {4, 320, 1, 56, 72},
     {4, 320, 1, 56, 72},
     {4, 320, 1, 112, 144},
     {4, 320, 1, 112, 144},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     false,
     "",
     0,
     true,
     true,
     64,
     258,
     "64 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 4 320 320 320 320 20 20 1 56 72 1 112 144 1 3 3 1 1 1 2 2 0 1 1 1 2 1 2 1 1 "
     "1 320 80 1 512 32 80 12 12 1 1 1008 0 0 0 0 0 0 0 1 0 "},
    {"conv3d_dx_a6_kernel_split_hw_fewer_k_steps",
     "9201",
     "9201",
     COMPILE_INFO_STR_960_UB384,
     "float16",
     {5},
     {320, 320, 1, 3, 3},
     {320, 1, 3, 3, 320},
     {4, 320, 1, 60, 68},
     {4, 320, 1, 60, 68},
     {4, 320, 1, 120, 136},
     {4, 320, 1, 120, 136},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     false,
     "",
     0,
     true,
     true,
     64,
     258,
     "64 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 4 320 320 320 320 20 20 1 60 68 1 120 136 1 3 3 1 1 1 2 2 0 1 1 1 2 1 2 1 1 "
     "1 320 160 1 272 48 160 8 8 1 1 272 0 0 0 0 0 0 0 1 0 "},
    {"conv3d_dx_a6_kernel_split_h_hw_block_need_workspace",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float32",
     {5},
     {48, 48, 2, 2, 2},
     {48, 48, 2, 2, 2},
     {4, 48, 48, 48, 48},
     {4, 48, 48, 48, 48},
     {4, 48, 96, 96, 96},
     {4, 48, 96, 96, 96},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     true,
     "",
     0,
     true,
     true,
     64,
     514,
     "64 2 2 1 2 2 1 8 3 3 1 1 0 1 1 0 0 4 48 48 48 48 6 6 48 48 48 96 96 96 2 2 2 1 1 2 2 2 0 0 0 1 1 1 1 1 1 1 48 48 "
     "1 960 8 48 6 6 2 1 960 "
     "0 0 0 0 0 0 0 0 0 "},
    {"conv3d_dx_a6_kernel_split_h_hw_block_need_workspace_batch8",
     "9201",
     "9201",
     COMPILE_INFO_STR_960,
     "float32",
     {5},
     {48, 48, 2, 2, 2},
     {48, 48, 2, 2, 2},
     {8, 48, 48, 48, 48},
     {8, 48, 48, 48, 48},
     {8, 48, 96, 96, 96},
     {8, 48, 96, 96, 96},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     true,
     "",
     0,
     true,
     true,
     64,
     514,
     "64 2 2 1 2 2 1 8 3 3 1 1 0 1 1 0 0 8 48 48 48 48 6 6 48 48 48 96 96 96 2 2 2 1 1 2 2 2 0 0 0 1 1 1 1 1 1 1 48 48 "
     "1 960 8 48 6 6 2 1 960 "
     "0 0 0 0 0 0 0 0 0 "},
};

static void ThreadFunc(const Conv3DBpInputV2TilingTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const Conv3DBpInputV2TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, general_cases_params_multi_thread)
{
    TestMultiThread(cases_params_950, sizeof(cases_params_950) / sizeof(Conv3DBpInputV2TilingTestParam), 3);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, direct_fz_b1_full_k_capacity_need_not_divide_hkw)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        tiling.runInfo_.dedx_cin = 16;
        tiling.runInfo_.dedx_cin_g = 16;
        tiling.runInfo_.dedy_cout = 32;
        tiling.runInfo_.dedy_cout_g = 32;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.kernel_h = 3;
        tiling.runInfo_.kernel_w = 3;
        tiling.blockSize_ = 32;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1;

        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseN = 16;
        l0Params.baseK = 160;
        Ops::NN::Conv::L1TilingParams l1Params;
        l1Params.stepKb = 2;
        uint64_t bMatrixByteSize = 0;

        // A16W8（int8 filter，c0=32）：L1 容量 320 可覆盖实际 K=288（CeilAlign(32,32)*9）。
        EXPECT_TRUE(tiling.ValidateLoadB1Copy(l1Params, l0Params, bMatrixByteSize));
        EXPECT_EQ(bMatrixByteSize, 5120);
    });
}

static const Conv3DBpInputV2TilingTestParam* FindTilingParam950(const char* caseName)
{
    for (const auto& item : cases_params_950) {
        if (item.case_name == caseName) {
            return &item;
        }
    }
    return nullptr;
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, small_shape_calc_l1_invalid_returns_param_invalid)
{
    const Conv3DBpInputV2TilingTestParam* smallParam = FindTilingParam950("conv3d_dx_12_small_shape");
    ASSERT_NE(smallParam, nullptr);
    TestOneParamCase(
        *smallParam,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2SmallShapeTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            tiling.platformInfo_.l1_size = L1_SIZE_FOR_INVALID_TILING;
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_PARAM_INVALID);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, small_shape_full_load_fallback_path)
{
    const Conv3DBpInputV2TilingTestParam* smallParam = FindTilingParam950("conv3d_dx_12_small_shape");
    ASSERT_NE(smallParam, nullptr);
    TestOneParamCase(
        *smallParam,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2SmallShapeTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            tiling.tilingRunInfo_.enableFullLoadTiling = true;
            tiling.tilingRunInfo_.kValue = K_VALUE_FULL_LOAD_FALLBACK;
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_SUCCESS);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, full_load_l1_invalid_returns_param_invalid)
{
    const Conv3DBpInputV2TilingTestParam* param = FindTilingParam950("conv3d_dx_12_small_shape");
    ASSERT_NE(param, nullptr);
    TestOneParamCase(
        *param,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2FullLoadTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            tiling.platformInfo_.l1_size = L1_SIZE_FOR_INVALID_TILING;
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_PARAM_INVALID);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_l1_invalid_returns_param_invalid)
{
    const Conv3DBpInputV2TilingTestParam* param = FindTilingParam950("conv3d_dx_6_kernel_split");
    ASSERT_NE(param, nullptr);
    TestOneParamCase(
        *param,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2KernelSplitTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            tiling.platformInfo_.l1_size = L1_SIZE_FOR_KERNEL_SPLIT_L1_FAILURE;
            EXPECT_FALSE(tiling.IsBaseShapeFitKernelSplitHW(BEST_BASE_MN_FOR_KERNEL_SPLIT));
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_PARAM_INVALID);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_full_load_l1_invalid_returns_param_invalid)
{
    const Conv3DBpInputV2TilingTestParam* param = FindTilingParam950("conv3d_dx_6_kernel_split");
    ASSERT_NE(param, nullptr);
    TestOneParamCase(
        *param,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2KernelSplitFullLoadTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            tiling.platformInfo_.l1_size = L1_SIZE_FOR_INVALID_TILING;
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_PARAM_INVALID);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, direct_fz_b1_enumerates_last_physical_group)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        tiling.runInfo_.dedx_cin = 80;
        tiling.runInfo_.dedx_cin_g = 64;
        tiling.runInfo_.dedy_cout = 32;
        tiling.runInfo_.dedy_cout_g = 16;
        tiling.runInfo_.real_g = 2;
        tiling.runInfo_.kernel_h = 1;
        tiling.runInfo_.kernel_w = 1;
        tiling.blockSize_ = 32;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1;

        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseN = 32;
        l0Params.baseK = 32;
        Ops::NN::Conv::L1TilingParams l1Params;
        l1Params.stepKb = 1;
        uint64_t bMatrixByteSize = 0;

        // 覆盖普通组 Cin=32 和尾组 Cin=16。
        EXPECT_TRUE(tiling.ValidateLoadB1Copy(l1Params, l0Params, bMatrixByteSize));
        EXPECT_EQ(bMatrixByteSize, 1024);
    });
}

// bank 分离布局（bank_layout_port）：bias 起址 64B 对齐 + bank0End 逐块对齐链 + pong = max(bank0End, L1/2)。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, direct_bank_layout_bias64_and_pong_geometry)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling tiling(context);
        tiling.runInfo_.dedx_cin = 512;
        tiling.runInfo_.dedx_cin_g = 512;
        tiling.runInfo_.dedy_cout = 512;
        tiling.runInfo_.dedy_cout_g = 512;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.kernel_h = 3;
        tiling.runInfo_.kernel_w = 3;
        tiling.runInfo_.dedx_h = 10;
        tiling.runInfo_.dedx_w = 10;
        tiling.runInfo_.dedy_h = 10;
        tiling.runInfo_.dedy_w = 10;
        tiling.runInfo_.stride_h = 1;
        tiling.runInfo_.stride_w = 1;
        tiling.tilingRunInfo_.k0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.blockSize_ = 32;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 2;
        tiling.hasBiasFlag_ = true;
        tiling.platformInfo_.l1_size = 512 * 1024;

        // 逐块尺寸：bias 区按 64B 取整（512×4B=2048 已 64B 对齐）；无向量量化 scale。
        EXPECT_EQ(tiling.CalcSmallKernelCinResident(), 512U);
        EXPECT_EQ(tiling.CalcSmallKernelBiasSize(), 2048U);
        EXPECT_EQ(tiling.CalcSmallKernelScaleBlockSize(0), 0U);
        EXPECT_EQ(tiling.CalcSmallKernelScaleBlockSize(1), 0U);

        // bias 起址：旧 32B 对齐会落在 64B 中缝（160 不是 64B 倍数），新 64B 对齐落 192。
        const uint64_t afterB1 = 96U + 64U; // align32(a1Size)=96，B1 区 64B
        EXPECT_EQ(afterB1 % 64U, 32U);
        EXPECT_EQ((afterB1 + 63U) / 64U * 64U, 192U);

        // bank0End 对齐链：96 | 64 → bias@192 + 2048 → 2240（32B 对齐（无 scale））
        EXPECT_EQ(tiling.CalcSmallKernelBank0End(96U, 64U), 2240U);
        // 单缓冲：pong 不使用，pongEnd == bank0End
        EXPECT_EQ(tiling.CalcSmallKernelPongEnd(96U, Ops::NN::Conv::DB_OFF, 64U), 2240U);
        // 双缓冲：pong 驻留 max(bank0End, L1/2) + a1（bank0End < L1/2 → 落半容量处）
        EXPECT_EQ(tiling.CalcSmallKernelPongEnd(96U, Ops::NN::Conv::DB_ON, 64U),
                  static_cast<uint64_t>(256U * 1024U) + 96U);
        // 精确落位放行：baseM=16 → A1=40960B，双缓冲 pongEnd 远小于 L1
        EXPECT_TRUE(tiling.CheckSmallKernelL1Layout(16U, Ops::NN::Conv::DB_ON, 64U));
        // 区域占满 L1 时拒收：a1Size 超过 L1
        EXPECT_FALSE(tiling.CheckSmallKernelL1Layout(4096U, Ops::NN::Conv::DB_OFF, 512U * 1024U));
    });
}

// bank 分离布局：B1 分段 segD1 精确二分 + A1 双缓冲优先 + baseM 不放大不变量（B-2）。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, direct_bank_layout_seg_planning_exact)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling tiling(context);
        tiling.runInfo_.dedx_cin = 512;
        tiling.runInfo_.dedx_cin_g = 512;
        tiling.runInfo_.dedy_cout = 512;
        tiling.runInfo_.dedy_cout_g = 512;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.kernel_h = 3;
        tiling.runInfo_.kernel_w = 3;
        tiling.runInfo_.dedx_h = 10;
        tiling.runInfo_.dedx_w = 10;
        tiling.runInfo_.dedy_h = 10;
        tiling.runInfo_.dedy_w = 10;
        tiling.runInfo_.stride_h = 1;
        tiling.runInfo_.stride_w = 1;
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.dedy_d = 1;
        tiling.tilingRunInfo_.k0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.blockSize_ = 32;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 2;
        tiling.coreNum_ = 32;
        tiling.platformInfo_.l1_size = 512 * 1024;
        tiling.platformInfo_.l0_c_size = 256 * 1024;
        tiling.platformInfo_.l0_ab_size = 64 * 1024;

        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        tiling.SetSmallKernelCoreInfo(coreParams, l0Params);

        // B1 全量=9×512×512×2=4.5MB 远超 L1 → 分段开启；A1 双缓冲优先，M=16（A1=40960B）。
        EXPECT_TRUE(tiling.enableB1Seg_);
        EXPECT_EQ(coreParams.singleCoreM, 16U);
        EXPECT_EQ(l0Params.baseM, 16U);
        EXPECT_EQ(l0Params.baseM, coreParams.singleCoreM); // B-2：baseM 不放大

        Ops::NN::Conv::L1TilingParams l1Params;
        l1Params.al1Pbuffer = tiling.enableA1Db_ ? Ops::NN::Conv::DB_ON : Ops::NN::Conv::DB_OFF;
        tiling.CalStepK(l1Params, l0Params);

        // 精确落位：bank0End=40960+2×segD1×147456；pong=max(bank0End,L1/2)+40960 ≤ 512KB → segD1=1。
        EXPECT_EQ(l1Params.bl1Pbuffer, Ops::NN::Conv::DB_ON);
        // 期望最小段：segD1=1，kValueSegment = k0 × kernel_h × kernel_w = 16 × 3 × 3
        EXPECT_EQ(tiling.tilingRunInfo_.kValueSegment,
                  tiling.tilingRunInfo_.k0 * tiling.runInfo_.kernel_h * tiling.runInfo_.kernel_w);
        // 分段结果自洽：DB_ON × 段区 + A1 在双缓冲下精确落位放行
        EXPECT_TRUE(tiling.CheckSmallKernelL1Layout(16U, Ops::NN::Conv::DB_ON,
                                                    Ops::NN::Conv::DB_ON * tiling.CalcSmallKernelSegBufBytes(1)));

        // 契约闭环：SetTilingData 须把 kValueSegment/bl1Pbuffer 写入 tilingData 供 kernel 消费
        // （kernel 小核路径只读 tilingData 的 kValueSegment，读到 0 即按 B1 全载布局）。
        tiling.SetTilingData(coreParams, l1Params, l0Params);
        EXPECT_EQ(tiling.tilingData_.get_kValueSegment(), tiling.tilingRunInfo_.kValueSegment);
        EXPECT_EQ(tiling.tilingData_.get_bl1Pbuffer(), l1Params.bl1Pbuffer);
    });
}

// bank 分离布局：知识库回填复核（全载超限拒收 / 分段可容放行 / 非整除畸形拒收）。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, direct_bank_layout_repo_replan)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling tiling(context);
        tiling.runInfo_.dedx_cin = 512;
        tiling.runInfo_.dedx_cin_g = 512;
        tiling.runInfo_.dedy_cout = 512;
        tiling.runInfo_.dedy_cout_g = 512;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.kernel_h = 3;
        tiling.runInfo_.kernel_w = 3;
        tiling.runInfo_.dedx_h = 10;
        tiling.runInfo_.dedx_w = 10;
        tiling.runInfo_.dedy_h = 10;
        tiling.runInfo_.dedy_w = 10;
        tiling.runInfo_.stride_h = 1;
        tiling.runInfo_.stride_w = 1;
        tiling.runInfo_.filterFormat = ge::FORMAT_NCHW;
        tiling.tilingRunInfo_.k0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.blockSize_ = 32;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 2;
        tiling.platformInfo_.l1_size = 512 * 1024;
        // loadB1Condition_ 取值与 host 侧 ENABLE_SMALL_KERNEL（定义于 tiling .cpp 内部）一致
        constexpr uint8_t enableSmallKernel = 4;
        tiling.loadB1Condition_ = enableSmallKernel;

        // 全载条目（kValueSegment=0）：全量 B1 4.5MB 越 L1 → 拒收走重规划。
        tiling.tilingData_.set_baseM(16);
        tiling.tilingData_.set_al1Pbuffer(Ops::NN::Conv::DB_ON);
        tiling.tilingData_.set_kValueSegment(0);
        EXPECT_FALSE(tiling.CheckSmallKernelRepoTilingLayout());

        // 分段条目（最小段 segD1=1 → 2×147456B）可容 → 放行。
        const uint64_t minSegK = tiling.tilingRunInfo_.k0 * tiling.runInfo_.kernel_h * tiling.runInfo_.kernel_w;
        tiling.tilingData_.set_kValueSegment(minSegK);
        EXPECT_TRUE(tiling.CheckSmallKernelRepoTilingLayout());

        // 非 hkWk×k0 整数倍的畸形条目 → 拒收（评审 D-2 整除性防御）。
        tiling.tilingData_.set_kValueSegment(100);
        EXPECT_FALSE(tiling.CheckSmallKernelRepoTilingLayout());

        // 布局越界（大 baseM）分段条目 → 拒收。
        tiling.runInfo_.dedy_h = 100;
        tiling.runInfo_.dedy_w = 100;
        tiling.tilingData_.set_baseM(1024);
        tiling.tilingData_.set_kValueSegment(minSegK);
        EXPECT_FALSE(tiling.CheckSmallKernelRepoTilingLayout());
    });
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, group_load_route_keys_normal)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        constexpr uint32_t gmToL1 = 0;
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        tiling.opType_ = optiling::OpTypeV2::kExtendConvTranspose;
        Ops::NN::Conv::L0TilingParams l0Params;
        Ops::NN::Conv::L1TilingParams l1Params;

        // 普通 ENLARGE 路由。
        tiling.runInfo_.filterFormat = ge::FORMAT_NCDHW;
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE;
        tiling.loadB1Condition_ = tiling.GetLoadB1Condition();
        tiling.loadB2Condition_ = tiling.GetLoadB2Condition(l1Params, l0Params);
        EXPECT_EQ(tiling.loadB1Condition_, gmToL1);
        EXPECT_EQ(tiling.loadB2Condition_, Ops::NN::Conv::B2_REVERSE_ONLY);
        EXPECT_EQ(tiling.GetTilingKey(), 0x02ULL);

        // 普通 ORIGIN reverse-only 路由。
        tiling.groupConvMode_ = Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN;
        tiling.loadB1Condition_ = gmToL1;
        tiling.loadB2Condition_ = Ops::NN::Conv::B2_REVERSE_ONLY;
        EXPECT_EQ(tiling.GetTilingKey(), 0x02ULL);

        // 普通 ORIGIN no-transpose-no-reverse 路由。
        tiling.loadB2Condition_ = Ops::NN::Conv::B2_NO_TRANSPOSE_NO_REVERSE;
        EXPECT_EQ(tiling.GetTilingKey(), 0x00ULL);
    });
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, group_load_route_keys_a16w8)
{
    TestOneParamCase(cases_params_950[0], [](gert::TilingContext* context) {
        // A16W8 fractal_z 复用 GM_TO_L1 既有 tilingKey 路由（不新增选择子），kernel 侧由 loadB1FractalZ 区分。
        constexpr uint32_t gmToL1 = 0;
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        tiling.opType_ = optiling::OpTypeV2::kExtendConvTranspose;
        Ops::NN::Conv::L0TilingParams l0Params;
        Ops::NN::Conv::L1TilingParams l1Params;
        tiling.runInfo_.filterFormat = ge::FORMAT_FRACTAL_Z;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1;

        // A16W8 fractal_z 路由（ORIGIN/ENLARGE，均为 NO_TRANSPOSE_NO_REVERSE）。
        for (const auto& route : {std::pair<uint8_t, uint64_t>{Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN, 0x0ULL},
                                  std::pair<uint8_t, uint64_t>{Ops::NN::Conv::TILING_GROUP_MODE_ENLARGE, 0x0ULL}}) {
            tiling.groupConvMode_ = route.first;
            tiling.loadB1Condition_ = tiling.GetLoadB1Condition();
            tiling.loadB2Condition_ = tiling.GetLoadB2Condition(l1Params, l0Params);
            EXPECT_EQ(tiling.loadB1Condition_, gmToL1);
            EXPECT_EQ(tiling.loadB2Condition_, Ops::NN::Conv::B2_NO_TRANSPOSE_NO_REVERSE);
            EXPECT_EQ(tiling.groupConvMode_, route.first);
            EXPECT_EQ(tiling.GetTilingKey(), route.second);
        }
    });
}

// 960 HK_WK：按折叠后的有效 mCnt 进入 N 方向均衡细分，低利用率时采纳阈值放宽到 90%
TEST_F(Conv3DBackpropInputV2TilingRunTime3, hkwk_n_balance_low_util_960)
{
    // 按 SoC 版本选取用例，仅复用其 compile info 与平台信息构造白盒 TilingContext
    const Conv3DBpInputV2TilingTestParam* param960 = nullptr;
    const Conv3DBpInputV2TilingTestParam* param950 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param960 == nullptr && item.short_soc_version == "9201") {
            param960 = &item;
        }
        if (param950 == nullptr && item.short_soc_version == "3510") {
            param950 = &item;
        }
    }
    ASSERT_NE(param960, nullptr);
    ASSERT_NE(param950, nullptr);
    // nValue=928：最细一级 baseN=16 对应 58 块，空闲率 6/64=9.4%，只能被 90% 阈值采纳，95% 阈值无方案可采纳
    auto initRunInfo = [](Ops::NN::Conv::Conv3DDXV2InnerProductTiling& tiling) {
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_h = 1;
        tiling.runInfo_.dedx_w = 1000;
        tiling.tilingRunInfo_.tilingHkWkMode = 2; // TILING_HK_WK
        tiling.tilingRunInfo_.nValue = 928;
        tiling.tilingRunInfo_.mValue = 1008;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.coreNum_ = 64;
    };
    TestOneParamCase(*param960, [&initRunInfo](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        initRunInfo(tiling);
        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseM = 256;
        l0Params.baseN = 256;
        const uint64_t hwI = 1000;

        // 有效块数 4 不足核数一半：按 90% 阈值采纳 baseN=16
        tiling.SetSingleCoreInfoCore(coreParams, l0Params, hwI, 27, 1);
        EXPECT_EQ(coreParams.singleCoreM, 1000U);
        EXPECT_EQ(l0Params.baseN, 16U);

        // 有效块数 40 超过核数一半：维持 95% 阈值，无方案可采纳，baseN 保持均分结果
        tiling.runInfo_.batch_n = 10;
        l0Params.baseN = 256;
        tiling.SetSingleCoreInfoCore(coreParams, l0Params, hwI, 27, 1);
        EXPECT_EQ(coreParams.singleCoreM, 1000U);
        EXPECT_EQ(l0Params.baseN, 240U);

        // nValue=1024：960 命中均衡细分，最细一级 baseN=16（64 块填满 64 核，空闲率 0）被采纳，与 950 的 256 形成对照
        tiling.runInfo_.batch_n = 1;
        tiling.tilingRunInfo_.nValue = 1024;
        l0Params.baseN = 256;
        tiling.SetSingleCoreInfoCore(coreParams, l0Params, hwI, 27, 1);
        EXPECT_EQ(l0Params.baseN, 16U);

        // 960 + 非 TILING_HK_WK：即便 mCnt==1，均衡细分入口不触发，baseN 由后续均分逻辑给出 256
        tiling.runInfo_.batch_n = 1;
        tiling.tilingRunInfo_.tilingHkWkMode = 1; // TILING_HK（非 TILING_HK_WK）
        tiling.tilingRunInfo_.nValue = 1024;
        l0Params.baseM = 1000; // mCnt == 1，若未按 HK_WK 隔离将进入细分
        l0Params.baseN = 256;
        tiling.SetSingleCoreInfoCore(coreParams, l0Params, hwI, 27, 1);
        EXPECT_EQ(l0Params.baseN, 256U);
    });
    // 非 960 平台跳过均衡细分，baseN 由后续均分逻辑给出
    TestOneParamCase(*param950, [&initRunInfo](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
        initRunInfo(tiling);
        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseM = 1000; // mCnt == 1，满足均衡细分入口
        l0Params.baseN = 256;

        tiling.SetSingleCoreInfoCore(coreParams, l0Params, 1000, 27, 1);
        EXPECT_EQ(l0Params.baseN, 240U);

        // nValue=1024：非 960 平台跳过均衡细分，baseN 维持均分结果 256（960 同一输入为 16，形成对照）
        tiling.tilingRunInfo_.nValue = 1024;
        l0Params.baseN = 256;
        tiling.SetSingleCoreInfoCore(coreParams, l0Params, 1000, 27, 1);
        EXPECT_EQ(l0Params.baseN, 256U);
    });
}

// KernelSplit SPLIT_HW M 方向细分的 batchDepth*groupCnt 准入门槛边界：<4 执行 / >=4 跳过。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_m_split_batch_group_boundary)
{
    const Conv3DBpInputV2TilingTestParam* param950 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param950 == nullptr && item.short_soc_version == "3510") {
            param950 = &item;
        }
    }
    ASSERT_NE(param950, nullptr);
    TestOneParamCase(*param950, [](gert::TilingContext* context) {
        // TestOneParamCase 白盒 hook 默认注入 fuse SoC 属性，M 细分仅对非耦合平台生效，需还原为独立架构。
        std::map<std::string, std::string> independentSocInfo = {{"cube_vector_combine", "independent"}};
        context->GetPlatformInfo()->SetPlatformRes("SoCInfo", independentSocInfo);

        Ops::NN::Conv::Conv3DDXV2KernelSplitTiling tiling(context);
        auto initRunInfo = [&tiling](int32_t batchDepth) {
            tiling.kernelSplitMode_ = 1; // KERNEL_SPLIT_HW
            tiling.kernelSplitPara_.splitHiWi = 128;
            tiling.kernelSplitPara_.maxSplitKh = 1;
            tiling.kernelSplitPara_.maxSplitKw = 1;
            tiling.runInfo_.batch_n = batchDepth;
            tiling.runInfo_.dedx_d = 1;
            tiling.runInfo_.real_g = 1;
            tiling.runInfo_.dedx_w = 16;
            tiling.runInfo_.stride_w = 1;
            tiling.runInfo_.dedy_cout_g = 32;
            tiling.runInfo_.kernel_d = 1;
            tiling.runInfo_.kernel_h = 1;
            tiling.runInfo_.kernel_w = 1;
            tiling.tilingRunInfo_.nValue = 32;
            tiling.tilingRunInfo_.m0 = 16;
            tiling.tilingRunInfo_.n0 = 16;
            tiling.coreNum_ = 32;
        };

        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;

        // batchDepth*groupCnt = 3 < 4：命中 M 细分，baseM 由 128 压到 16
        initRunInfo(3);
        l0Params.baseM = 128;
        l0Params.baseN = 32;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(l0Params.baseM, 16U);

        // batchDepth*groupCnt = 4 >= 4：跳过 M 细分，baseM 保持 128
        initRunInfo(4);
        l0Params.baseM = 128;
        l0Params.baseN = 32;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(l0Params.baseM, 128U);
    });
}

// 960 fullLoad 均分分支：切块代价搜索以 singleCoreDin=1 为前提，需与均分方案按各自真实任务数比较代价
TEST_F(Conv3DBackpropInputV2TilingRunTime3, full_load_even_split_vs_cost_search_960)
{
    const Conv3DBpInputV2TilingTestParam* param960 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param960 == nullptr && item.short_soc_version == "9201") {
            param960 = &item;
        }
    }
    ASSERT_NE(param960, nullptr);
    auto initRunInfo = [](Ops::NN::Conv::Conv3DDXV2FullLoadTiling& tiling, int32_t coreNum, int32_t batch_n,
                          int32_t dedx_d, int32_t dedx_h, int32_t dedx_w, uint64_t nValue) {
        tiling.runInfo_.batch_n = batch_n;
        tiling.runInfo_.dedx_d = dedx_d;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_h = dedx_h;
        tiling.runInfo_.dedx_w = dedx_w;
        tiling.runInfo_.dedy_cout_g = 8;
        tiling.tilingRunInfo_.nValue = nValue;
        tiling.tilingRunInfo_.mValue = static_cast<uint64_t>(dedx_h) * dedx_w;
        tiling.tilingRunInfo_.kValue = 1152; // 3*3*8*16
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.tilingRunInfo_.enableFullLoadTiling = true;
        tiling.coreNum_ = coreNum;
        tiling.platformInfo_.l0_ab_size = 65536;
        tiling.platformInfo_.l0_c_size = 262144;
        tiling.platformInfo_.l1_size = 524288;
        tiling.platformInfo_.ub_size = 245760;
    };
    TestOneParamCase(*param960, [&initRunInfo](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2FullLoadTiling tiling(context);
        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params{};
        l0Params.al0Pbuffer = Ops::NN::Conv::DB_ON;
        l0Params.bl0Pbuffer = Ops::NN::Conv::DB_ON;
        l0Params.cl0Pbuffer = Ops::NN::Conv::DB_OFF;
        l0Params.baseM = 256;
        l0Params.baseN = 256;

        // 64 核：均分方案(Din=3, M=48)为 1 轮；搜索候选(Din=1, M=80)按其自身基线看似更优，实际为 2 轮，不采用
        initRunInfo(tiling, 64, 4, 3, 24, 16, 512);
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(coreParams.singleCoreDin, 3U);
        EXPECT_EQ(coreParams.singleCoreM, 48U);

        // 32 核：均分方案(Din=1, M=48)为 3 轮，搜索候选(M=80)为 2 轮，严格更优，采用
        initRunInfo(tiling, 32, 6, 1, 24, 16, 384);
        l0Params.baseM = 256;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(coreParams.singleCoreDin, 1U);
        EXPECT_EQ(coreParams.singleCoreM, 80U);
    });
}

// 960 NO_SPLIT 跨块预取：每核至少两个基本块时置位 XBLK；LOOP_DNM 下按第 0 核的块序列判断相邻块的
// B1 源偏移是否相同, 相同时置位 B1 跨块复用
TEST_F(Conv3DBackpropInputV2TilingRunTime3, dx_prefetch_flags_b1_keep_960)
{
    const Conv3DBpInputV2TilingTestParam* param960 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param960 == nullptr && item.short_soc_version == "9201") {
            param960 = &item;
        }
    }
    ASSERT_NE(param960, nullptr);
    // NO_SPLIT, B1 直载 GM->L1, 非 fullLoad, A1/B1 双缓冲, 无 enlarge/splitK/负 pad;
    // 每 4 个基本块 (din, m, n) = (1, mCnt, 4), 单核依次处理, kIter = 4 个 stepKb 窗口
    auto initTiling = [](Ops::NN::Conv::Conv3DDXV2InnerProductTiling& tiling, uint32_t singleCoreM) {
        tiling.kernelSplitMode_ = TPL_NO_SPLIT_KERNEL;
        tiling.loadB1Condition_ = TPL_GM_TO_L1;
        tiling.loadB2Condition_ = Ops::NN::Conv::B2_TRANSPOSE_AND_REVERSE;
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.dedx_h = 1;
        tiling.runInfo_.dedx_w = 128;
        tiling.runInfo_.kernel_d = 1;
        tiling.runInfo_.kernel_h = 1;
        tiling.runInfo_.kernel_w = 3;
        tiling.runInfo_.outBackpropFormat = ge::FORMAT_NCDHW;
        tiling.runInfo_.b_dtype_bytes = 2;
        tiling.runInfo_.enlarge = 1;
        tiling.runInfo_.backprop_pad_l = 0;
        tiling.runInfo_.backprop_pad_r = 0;
        tiling.tilingRunInfo_.kValue = 4096;
        tiling.tilingRunInfo_.nValue = 1024;
        tiling.tilingData_.set_singleCoreM(singleCoreM);
        tiling.tilingData_.set_singleCoreCin(256);
        tiling.tilingData_.set_singleCoreDin(1);
        tiling.tilingData_.set_baseM(singleCoreM);
        tiling.tilingData_.set_baseN(256);
        tiling.tilingData_.set_baseK(64);
        tiling.tilingData_.set_stepKb(64);
        tiling.tilingData_.set_al1Pbuffer(2);
        tiling.tilingData_.set_bl1Pbuffer(2);
        tiling.coreNum_ = 1;
    };
    TestOneParamCase(*param960, [&initTiling](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);

        // mCnt=2: 块序列 (m,n) = (0,0),(1,0),(0,1),(1,1)... 相邻块 n 索引相同, B1 跨块复用置位
        initTiling(tiling, 64);
        EXPECT_EQ(tiling.CalcDxPrefetchFlags(), DX_PREFETCH_BIT_V2 | DX_PREFETCH_BIT_XBLK | DX_PREFETCH_BIT_B1_KEEP);

        // mCnt=1: 块序列 (0,0),(0,1),(0,2),(0,3), 相邻块 n 索引均不同, B1 跨块复用不置位
        initTiling(tiling, 128);
        EXPECT_EQ(tiling.CalcDxPrefetchFlags(), DX_PREFETCH_BIT_V2 | DX_PREFETCH_BIT_XBLK);
    });
}

// KernelSplit SPLIT_HW M 方向 tailSafe 校验：hi 不对齐 strideH 时才存在 sh=1 子 kernel，
// 末端 M 分块起点落在其网格外会触发 kernel 侧 needComputeFlag_=false 跳过路径（精度缺陷）。
// 真实场景：dedx_h=31/stride_h=2（hi%strideH!=0），splitWi=CeilDiv(dedx_w=9,stride_w=1)=9，
// splitHiWi=CeilDiv(31,2)*9=144、subKernelM=(31/2)*9=135。baseM=64：down=45 末块起点 135 越界被拒，
// up=63 各块起点 0/63/126 < 135 安全被采纳，singleCoreM 收敛到 63。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_tail_safe_reject_boundary_candidate)
{
    const Conv3DBpInputV2TilingTestParam* param950 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param950 == nullptr && item.short_soc_version == "3510") {
            param950 = &item;
        }
    }
    ASSERT_NE(param950, nullptr);
    TestOneParamCase(*param950, [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2KernelSplitTiling tiling(context);
        tiling.kernelSplitMode_ = 1; // KERNEL_SPLIT_HW
        tiling.kernelSplitPara_.splitHiWi = 144;
        tiling.kernelSplitPara_.maxSplitKh = 1;
        tiling.kernelSplitPara_.maxSplitKw = 1;
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_h = 31;
        tiling.runInfo_.stride_h = 2;
        tiling.runInfo_.dedx_w = 9;
        tiling.runInfo_.stride_w = 1;
        tiling.runInfo_.dedy_cout_g = 32;
        tiling.runInfo_.kernel_d = 1;
        tiling.runInfo_.kernel_h = 2;
        tiling.runInfo_.kernel_w = 1;
        tiling.tilingRunInfo_.nValue = 32;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.coreNum_ = 32;

        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseM = 64;
        l0Params.baseN = 32;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(coreParams.singleCoreM, 63U);
        EXPECT_EQ(l0Params.baseM, 64U);
    });
}

// shrunkScM 尾安全校验回归：singleCoreM>baseM 且 L0C 容量不满足时进入 shrunkScM 收缩分支，
// 覆盖 kernelSplitTailSafe(shrunkScM) 对越界收缩候选的拒绝路径。
// 真实场景：dedx_h=9/stride_h=2，splitWi=16，splitHiWi=CeilDiv(9,2)*16=80、subKernelM=(9/2)*16=64。
// baseM=32：down=16 末块起点 64 越界被拒，up=48 安全被采纳（singleCoreM=48>baseM），
// L0C 容量置 0 强制收缩；shrunkScM=32 的末块起点 64 仍越界被 kernelSplitTailSafe 拒绝，singleCoreM 保持 48。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_tail_safe_shrunk_scm_rejected)
{
    const Conv3DBpInputV2TilingTestParam* param950 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param950 == nullptr && item.short_soc_version == "3510") {
            param950 = &item;
        }
    }
    ASSERT_NE(param950, nullptr);
    TestOneParamCase(*param950, [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2KernelSplitTiling tiling(context);
        tiling.kernelSplitMode_ = 1; // KERNEL_SPLIT_HW
        tiling.kernelSplitPara_.splitHiWi = 80;
        tiling.kernelSplitPara_.maxSplitKh = 1;
        tiling.kernelSplitPara_.maxSplitKw = 1;
        tiling.kernelSplitPara_.curWi = 16;
        tiling.kernelSplitPara_.curStrideW = 1;
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_h = 9;
        tiling.runInfo_.stride_h = 2;
        tiling.runInfo_.dedx_w = 16;
        tiling.runInfo_.stride_w = 1;
        tiling.runInfo_.dedy_cout_g = 32;
        tiling.runInfo_.dedy_w = 16;
        tiling.runInfo_.kernel_d = 1;
        tiling.runInfo_.kernel_h = 2;
        tiling.runInfo_.kernel_w = 1;
        tiling.tilingRunInfo_.nValue = 32;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.tilingRunInfo_.lenHkWkC0 = 16;
        // 核数取 3 与初始 mCnt=3 相等，使 totalCnt==coreNum_：既不触发 M 细分（totalCnt<coreNum_），
        // 也不触发 fuse 的 baseM 回缩（totalCnt<=coreNum_/2），保证 baseM=32 不被均分逻辑改写。
        tiling.coreNum_ = 3;
        tiling.dtypeByteL0a_ = 2;
        tiling.dtypeByteL0b_ = 1;
        tiling.platformInfo_.l0_ab_size = 65536;
        tiling.platformInfo_.l0_c_size = 0;
        tiling.platformInfo_.l1_size = 524288;
        tiling.platformInfo_.ub_size = 245760;

        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseM = 32;
        l0Params.baseN = 32;
        l0Params.baseK = 16;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(coreParams.singleCoreM, 48U);
        EXPECT_EQ(l0Params.baseM, 32U);
    });
}

// bestUp 向下收缩兜底回归：estBaseM<=splitWi 且 hi 不对齐 strideH 时不存在安全候选，
// 向上搜索全部被拒后 bestUp 退回 origSingleCoreM（仍越界），触发 bestUp -= splitWi 收缩循环体，
// 最终收缩到 splitWi 下限（末块起点仍等于 subKernelM，属 kernel 侧缺陷，host 侧仅能尽力规避）。
// 场景：dedx_h=9/stride_h=2，splitWi=16，splitHiWi=80、subKernelM=64；baseM=24 使
// estBaseM=FloorAlign(24,16)=16<=splitWi。
TEST_F(Conv3DBackpropInputV2TilingRunTime3, kernel_split_tail_safe_fallback_shrink_to_lower_bound)
{
    const Conv3DBpInputV2TilingTestParam* param950 = nullptr;
    for (const auto& item : cases_params_950) {
        if (param950 == nullptr && item.short_soc_version == "3510") {
            param950 = &item;
        }
    }
    ASSERT_NE(param950, nullptr);
    TestOneParamCase(*param950, [](gert::TilingContext* context) {
        Ops::NN::Conv::Conv3DDXV2KernelSplitTiling tiling(context);
        tiling.kernelSplitMode_ = 1; // KERNEL_SPLIT_HW
        tiling.kernelSplitPara_.splitHiWi = 80;
        tiling.kernelSplitPara_.maxSplitKh = 1;
        tiling.kernelSplitPara_.maxSplitKw = 1;
        tiling.runInfo_.batch_n = 1;
        tiling.runInfo_.dedx_d = 1;
        tiling.runInfo_.real_g = 1;
        tiling.runInfo_.dedx_h = 9;
        tiling.runInfo_.stride_h = 2;
        tiling.runInfo_.dedx_w = 16;
        tiling.runInfo_.stride_w = 1;
        tiling.runInfo_.dedy_cout_g = 32;
        tiling.runInfo_.kernel_d = 1;
        tiling.runInfo_.kernel_h = 2;
        tiling.runInfo_.kernel_w = 1;
        tiling.tilingRunInfo_.nValue = 32;
        tiling.tilingRunInfo_.m0 = 16;
        tiling.tilingRunInfo_.n0 = 16;
        tiling.coreNum_ = 4;

        Ops::NN::Conv::CoreTilingParams coreParams;
        Ops::NN::Conv::L0TilingParams l0Params;
        l0Params.baseM = 24;
        l0Params.baseN = 32;
        tiling.SetSingleCoreInfo(coreParams, l0Params);
        EXPECT_EQ(coreParams.singleCoreM, 16U);
        EXPECT_EQ(l0Params.baseM, 16U);
    });
}

static const Conv3DBpInputV2TilingTestParam INNER_LOCAL_W_ONE_DIM_LARGE_W_PARAM = {"conv3d_dx_inner_local_w_1d_large_w",
                                                                                   "3510",
                                                                                   "3510",
                                                                                   COMPILE_INFO_STR_950,
                                                                                   "bfloat16",
                                                                                   {5},
                                                                                   {16, 16, 1, 1, 3},
                                                                                   {16, 16, 1, 1, 3},
                                                                                   {1, 16, 1, 1, 2048},
                                                                                   {1, 16, 1, 1, 2048},
                                                                                   {1, 16, 1, 1, 4097},
                                                                                   {1, 16, 1, 1, 4097},
                                                                                   ge::FORMAT_ND,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   ge::FORMAT_NCDHW,
                                                                                   {1, 1, 1, 1, 2},
                                                                                   {0, 0, 0, 0, 0, 0},
                                                                                   {1, 1, 1, 1, 1},
                                                                                   1,
                                                                                   "NCDHW",
                                                                                   false,
                                                                                   "",
                                                                                   0,
                                                                                   true,
                                                                                   true,
                                                                                   0,
                                                                                   0,
                                                                                   ""};

TEST_F(Conv3DBackpropInputV2TilingRunTime3, inner_local_w_split_full_flow_apply_and_rollback)
{
    TestOneParamCase(
        INNER_LOCAL_W_ONE_DIM_LARGE_W_PARAM,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            EXPECT_TRUE(tiling.IsJointLocalWSplitCapable());

            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_SUCCESS);
            EXPECT_TRUE(tiling.enableLocalWSplit_);
            EXPECT_EQ(tiling.loadB1Condition_, Ops::NN::Conv::ENABLE_LOCAL_W);
            EXPECT_GT(tiling.localWSplitTileW_, 0U);
            EXPECT_LT(tiling.localWSplitTileW_, static_cast<uint64_t>(tiling.runInfo_.dedx_w));
            EXPECT_EQ(tiling.tilingData_.get_singleCoreM(), tiling.localWSplitTileW_);

            tiling.enableLocalWSplit_ = false;
            tiling.localWSplitTileW_ = 0;
            tiling.loadB1Condition_ = TPL_GM_TO_L1;
            EXPECT_FALSE(tiling.TryJointLocalWSplit(0));
            EXPECT_FALSE(tiling.enableLocalWSplit_);
            EXPECT_EQ(tiling.localWSplitTileW_, 0U);
            EXPECT_EQ(tiling.loadB1Condition_, TPL_GM_TO_L1);

            EXPECT_TRUE(tiling.TryJointLocalWSplit(UINT64_MAX));
            EXPECT_TRUE(tiling.enableLocalWSplit_);
            EXPECT_EQ(tiling.loadB1Condition_, Ops::NN::Conv::ENABLE_LOCAL_W);
            EXPECT_GT(tiling.localWSplitTileW_, 0U);
            EXPECT_EQ(tiling.runInfo_.initOutputFlag, 0);
            EXPECT_EQ(tiling.tilingData_.get_singleCoreM(), tiling.localWSplitTileW_);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, inner_local_w_recompute_fail_and_recover)
{
    TestOneParamCase(
        INNER_LOCAL_W_ONE_DIM_LARGE_W_PARAM,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            EXPECT_EQ(tiling.GetStrategyCriticalWork(0, 16, 16), UINT64_MAX);
            Ops::NN::Conv::L0TilingParams zeroBaseM;
            zeroBaseM.baseM = 0;
            EXPECT_FALSE(tiling.ChooseLocalWTile(zeroBaseM));

            Ops::NN::Conv::L0TilingParams l0Params;
            Ops::NN::Conv::L1TilingParams l1Params;
            Ops::NN::Conv::CoreTilingParams coreParams;

            tiling.enableLocalWSplit_ = false;
            EXPECT_FALSE(tiling.RunLocalWRecompute(l0Params, l1Params, coreParams));
            EXPECT_NE(tiling.loadB1Condition_, Ops::NN::Conv::ENABLE_LOCAL_W);

            tiling.enableLocalWSplit_ = true;
            const int32_t coreNum = tiling.coreNum_;
            tiling.coreNum_ = 0;
            EXPECT_FALSE(tiling.RunLocalWRecompute(l0Params, l1Params, coreParams));
            tiling.coreNum_ = coreNum;
            tiling.enableLocalWSplit_ = false;
            tiling.localWSplitTileW_ = 0;

            tiling.platformInfo_.l1_size = L1_SIZE_FOR_INVALID_TILING;
            EXPECT_FALSE(tiling.TryJointLocalWSplit(UINT64_MAX));
            EXPECT_FALSE(tiling.enableLocalWSplit_);
            EXPECT_EQ(tiling.localWSplitTileW_, 0U);

            tiling.platformInfo_.l1_size = L1_SIZE_FOR_LOCAL_W_SHRINK_RECOVER;
            EXPECT_TRUE(tiling.TryJointLocalWSplit(UINT64_MAX));
            EXPECT_TRUE(tiling.enableLocalWSplit_);
            EXPECT_EQ(tiling.loadB1Condition_, Ops::NN::Conv::ENABLE_LOCAL_W);
        },
        false, true, {}, false, false);
}

TEST_F(Conv3DBackpropInputV2TilingRunTime3, inner_vector_core_num_check_fail)
{
    Conv3DBpInputV2TilingTestParam cvBadParam = INNER_LOCAL_W_ONE_DIM_LARGE_W_PARAM;
    cvBadParam.compile_info = COMPILE_INFO_STR_950_CV_BAD;
    cvBadParam.strides = {1, 1, 2, 1, 2};
    TestOneParamCase(
        cvBadParam,
        [](gert::TilingContext* context) {
            Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
            ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
            ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
            EXPECT_EQ(tiling.runInfo_.initOutputFlag, 1);
            EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_FAILED);
        },
        false, true, {}, false, false);
}

TEST_P(Conv3DBackpropInputV2TilingRunTime3, general_cases) { TestOneParamCase(GetParam()); }

INSTANTIATE_TEST_CASE_P(CONV3DDX_cases_params_950, Conv3DBackpropInputV2TilingRunTime3,
                        testing::ValuesIn(cases_params_950));

// 属性数组布局漂移场景：padding被排到_op_impl_mode_enum之后（固定idx6读到int64首字节非'S'），
// 按值扫描兜底应定位"SAME"并完成pads重算。shape沿用conv3d_dx_33骨架（dx=124,dedy=62为SAME语义，
// kernel=16,stride=2 → pad_total=CeilAlign(124,2)-2+16-124=14，上7/下7），tiling应成功
TEST_F(Conv3DBackpropInputV2TilingRunTime3, tf_padding_same_scan_when_misaligned)
{
    Conv3DBpInputV2TilingTestParam tfSameMisalignedParam = {"tf_padding_same_scan_when_misaligned",
                                                            "3510",
                                                            "3510",
                                                            COMPILE_INFO_STR_950,
                                                            "bfloat16",
                                                            {5},
                                                            {64, 1, 16, 16, 192},
                                                            {64, 1, 16, 16, 192},
                                                            {1, 64, 2, 62, 62},
                                                            {1, 64, 2, 62, 62},
                                                            {1, 192, 2, 124, 124},
                                                            {1, 192, 2, 124, 124},
                                                            ge::FORMAT_ND,
                                                            ge::FORMAT_NDHWC,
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
                                                            0,
                                                            "SAME",
                                                            0,
                                                            true,
                                                            true,
                                                            0,
                                                            0,
                                                            ""};
    TestOneParamCase(tfSameMisalignedParam, {}, false, false, {}, true);
}
} // namespace

// 960 不切 Hk/Wk 时, baseK 的 L1 合法性按调用方传入的基本块校验(l0Params 中是调整或搜索之前的基本块):
// 返回的 baseK 对传入的基本块存在合法的阶梯装载方案, 再大一档即不合法; 基本块变大后 A1、B1 的占用增加,
// 合法的 baseK 不超过小块的结果
TEST_F(Conv3DBackpropInputV2TilingRunTime3, base_k_l1_valid_uses_passed_base_block_960)
{
    uint32_t shrinkCases = 0;
    for (const auto& item : cases_params_950) {
        if (item.short_soc_version != "9201") {
            continue;
        }
        TestOneParamCase(
            item,
            [&shrinkCases](gert::TilingContext* context) {
                Ops::NN::Conv::Conv3DDXV2InnerProductTiling tiling(context);
                ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
                ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
                if (!tiling.IsSocVersion960() || tiling.tilingRunInfo_.lenHkWkC0 <= tiling.tilingRunInfo_.k0) {
                    return;
                }
                tiling.tilingRunInfo_.tilingHkWkMode = Ops::NN::Conv::NO_TILING_HWK;
                const uint32_t k0 = tiling.tilingRunInfo_.k0;
                constexpr uint32_t capacityBaseK = 4096;
                Ops::NN::Conv::L0TilingParams l0Params;
                l0Params.baseM = 16;
                l0Params.baseN = 16;
                auto maxValidBaseK = [&](uint32_t baseM, uint32_t baseN) -> uint32_t {
                    return tiling.CalcMaxBaseKWithValidL1(l0Params, baseM, baseN, capacityBaseK);
                };
                auto hasValidL1 = [&](uint32_t baseM, uint32_t baseN, uint32_t baseK) -> bool {
                    Ops::NN::Conv::L0TilingParams l0Try = l0Params;
                    l0Try.baseM = baseM;
                    l0Try.baseN = baseN;
                    l0Try.baseK = baseK;
                    Ops::NN::Conv::L1TilingParams ladderParams = {Ops::NN::Conv::DB_ON, Ops::NN::Conv::DB_ON, 1, 1, 1};
                    tiling.LadderMatchStepMNK(ladderParams, l0Try);
                    return tiling.IsL1ParamsValid(ladderParams, l0Try);
                };
                const uint32_t smallBlockBaseK = maxValidBaseK(16, 16);
                const uint32_t largeBlockBaseK = maxValidBaseK(512, 128);
                if (smallBlockBaseK == 0 || largeBlockBaseK == 0) {
                    return;
                }
                // 返回的 baseK 对传入的基本块合法, 再大一档(不超过上限)即不合法
                EXPECT_TRUE(hasValidL1(16, 16, smallBlockBaseK));
                EXPECT_TRUE(hasValidL1(512, 128, largeBlockBaseK));
                if (smallBlockBaseK + k0 <= capacityBaseK) {
                    EXPECT_FALSE(hasValidL1(16, 16, smallBlockBaseK + k0));
                }
                if (largeBlockBaseK + k0 <= capacityBaseK) {
                    EXPECT_FALSE(hasValidL1(512, 128, largeBlockBaseK + k0));
                }
                // 基本块变大后合法的 baseK 不超过小块的结果; L1 容量起约束时严格变小
                EXPECT_LE(largeBlockBaseK, smallBlockBaseK);
                if (largeBlockBaseK < smallBlockBaseK) {
                    ++shrinkCases;
                }
            },
            false, true, {}, false, false);
    }
    // 至少有一个形状下基本块变大使合法的 baseK 变小
    EXPECT_GT(shrinkCases, 0U);
}
