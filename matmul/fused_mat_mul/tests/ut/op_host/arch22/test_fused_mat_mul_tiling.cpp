/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "../../../../../mat_mul_v3/op_host/op_tiling/matmul_v3_compile_info.h"

using namespace std;
using namespace ge;

namespace {

ge::graphStatus RunLegacyFusedMatMulReluBiasTiling(std::initializer_list<int64_t> biasShape)
{
    gert::StorageShape x1Shape = {{2, 16, 32}, {2, 16, 32}};
    gert::StorageShape x2Shape = {{2, 32, 16}, {2, 32, 16}};
    gert::StorageShape biasShapeStorage = {biasShape, biasShape};
    std::vector<gert::StorageShape> outputShapes(1, {{2, 16, 16}, {2, 16, 16}});
    std::vector<void*> outputShapesRef(1, &outputShapes[0]);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    const string compileInfoString = R"({"_pattern": "MatMul", "attrs":{"transpose_a":false,"transpose_b":false},
      "binary_attrs":{"bias_flag":true, "nd_flag":true, "split_k_flag":false, "zero_flag":false, "weight_nz": false, "l2_size":33554432},"binary_mode_flag":true,
      "block_dim":{"CORE_NUM":24, "vector_core_cnt":48},"corerect_range_flag":null,"dynamic_mode":"dynamic_mkn", "fused_double_operand_num": 0,
      "hardware_info": {"BT_SIZE":1024, "load3d_constraints":"unknown", "Intrinsic_fix_pipe_l0c2out":true, "Intrinsic_data_move_l12ub":false, "Intrinsic_data_move_l0c2ub":false, "Intrinsic_data_move_l12bt":true, "Intrinsic_data_move_out2l1_nd2nz":true, "UB_SIZE":196608, "L2_SIZE":201326592, "L1_SIZE":524288, "L0A_SIZE":65536, "L0B_SIZE":65536, "L0C_SIZE":131072, "CORE_NUM":24, "vector_core_cnt":48, "socVersion":"Ascend910B"},
      "format_a":"ND","format_b":"ND","repo_range":{},"repo_seeds":{}})";
    optiling::MatmulV3CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    aicoreSpec["cube_freq"] = "1800";

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedMatMul");
    if (opImpl == nullptr) {
        ADD_FAILURE() << "FusedMatMul op impl is null";
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (!parseContext->GetPlatformInfo()->Init()) {
        ADD_FAILURE() << "platform info init failed";
        return ge::GRAPH_FAILED;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        ADD_FAILURE() << "FusedMatMul tiling parse failed";
        return ge::GRAPH_FAILED;
    }

    auto tilingData = gert::TilingData::CreateCap(2048);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    std::vector<void*> inputShapes = {&x1Shape, &x2Shape, &biasShapeStorage};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("FusedMatMul")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 0})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapesRef)
                      .NodeAttrs({{"adj_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"adj_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"fused_op_type", Ops::NN::AnyValue::CreateFrom<string>("relu")},
                                  {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0F)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0F)}})
                      .NodeInputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(workspaceSize)
                      .Build();
    return tilingFunc(holder.GetContext<gert::TilingContext>());
}

class FusedMatMulTilingRuntime : public testing::Test {};

TEST_F(FusedMatMulTilingRuntime, legacy_batch_relu_bias_1xN_success)
{
    EXPECT_EQ(RunLegacyFusedMatMulReluBiasTiling({1, 16}), ge::GRAPH_SUCCESS);
}

TEST_F(FusedMatMulTilingRuntime, legacy_batch_relu_bias_2xN_failed)
{
    EXPECT_EQ(RunLegacyFusedMatMulReluBiasTiling({2, 16}), ge::GRAPH_FAILED);
}

} // namespace
