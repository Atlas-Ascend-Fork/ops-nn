/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <vector>

#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "loss/binary_cross_entropy_grad/op_host/arch35/binary_cross_entropy_grad_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class BinaryCrossEntropyGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BinaryCrossEntropyGradTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BinaryCrossEntropyGradTilingTest TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }
    return result;
}

static void DoBceGradTilingCase(const std::initializer_list<int64_t>& inputDims,
                                const std::initializer_list<int64_t>& outputDims, std::string reduction,
                                ge::graphStatus expectedStatus, ge::DataType dtype = ge::DT_FLOAT16,
                                bool hasWeight = false)
{
    gert::StorageShape xShape = {inputDims, inputDims};
    gert::StorageShape yShape = {inputDims, inputDims};
    gert::StorageShape gradOutputShape = {inputDims, inputDims};
    gert::StorageShape weightShape = {inputDims, inputDims};
    gert::StorageShape outputShape = {outputDims, outputDims};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::BinaryCrossEntropyGradCompileInfo compile_info;

    string op_type("BinaryCrossEntropyGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    string parse_string = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_string.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TilingContextFaker builder;
    builder.SetOpType(op_type);
    if (hasWeight) {
        builder.NodeIoNum(4, 1)
            .IrInstanceNum({1, 1, 1, 1})
            .InputShapes({&xShape, &yShape, &gradOutputShape, &weightShape});
    } else {
        builder.NodeIoNum(3, 1).IrInstanceNum({1, 1, 1}).InputShapes({&xShape, &yShape, &gradOutputShape});
    }
    builder.OutputShapes({&outputShape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (hasWeight) {
        builder.NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}})
        .TilingData(param.get())
        .Workspace(ws_size);
    auto holder = builder.Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        std::cout << "[TILING-DUMP] reduction=" << reduction << " dtype=" << static_cast<int>(dtype)
                  << " hasWeight=" << hasWeight << " data=" << TilingData2Str(tiling_context->GetRawTilingData())
                  << std::endl;
    }
}

// 正向：reduction=mean 且输出各维均非 0，tiling 正常通过（签名改造不破坏合法路径）
TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_mean_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "mean", ge::GRAPH_SUCCESS);
}

// 负向：reduction=mean、输入非空而输出含 0 值维度（CalcMeanCof 读输出 shape，
// broadcast tiling 读输入 shape，仅 CalcMeanCof 路径触发）：GRAPH_FAILED 须正常传播。
// 修复前错误码被隐式转为垃圾 float，tiling 假成功（本用例在旧代码下恰好 FAIL，可作回归守卫）
TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_mean_zero_dim_failed)
{
    DoBceGradTilingCase({64, 64}, {64, 0}, "mean", ge::GRAPH_FAILED);
}

// 正向：FP16/BF16 + reduction=none/sum，覆盖 RunFp16BroadcastTiling none/sum 分支
// （防止模板实参误改回 <float, float> 的回归——host U 会真实影响 tiling data）
TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_fp16_none_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "none", ge::GRAPH_SUCCESS, ge::DT_FLOAT16, false);
}

TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_fp16_sum_weight_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "sum", ge::GRAPH_SUCCESS, ge::DT_FLOAT16, true);
}

TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_bf16_none_weight_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "none", ge::GRAPH_SUCCESS, ge::DT_BF16, true);
}

// 正向：FP32 + reduction=none（无 weight），覆盖 RunFp32BroadcastTiling none/sum 分支
TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_fp32_none_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "none", ge::GRAPH_SUCCESS, ge::DT_FLOAT, false);
}

// 正向：FP32 + reduction=sum + weight，覆盖 RunFp32BroadcastTiling none/sum+hasWeight 分支
TEST_F(BinaryCrossEntropyGradTilingTest, binary_cross_entropy_grad_tiling_fp32_sum_weight_success)
{
    DoBceGradTilingCase({64, 64}, {64, 64}, "sum", ge::GRAPH_SUCCESS, ge::DT_FLOAT, true);
}
