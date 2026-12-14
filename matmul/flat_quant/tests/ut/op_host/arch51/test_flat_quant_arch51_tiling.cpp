/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "base/err_mgr.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/op_tiling/flat_quant_tiling.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// ascend5162(DAV_5162) 独立 tiling 分支（flat_quant_tiling.cpp 按 compileInfo.npuArch 分流到
// RunFlatQuantArch51Tiling）：fp16 输入 + int8 逐元素输出 + fp32 per-token scale；
// 不支持 group_list；tiling key 7=通用路径 / 8=decode 极简路径（tokens==1 且 n1/n2<=32）。
namespace {
class FlatQuantArch51Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FlatQuantArch51Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FlatQuantArch51Tiling TearDown" << std::endl; }

    // 组装 5162 平台上下文并执行 tiling，返回 graphStatus；成功且 tilingKey 非空时回读
    ge::graphStatus RunTiling(const initializer_list<int64_t> xDims, float clipRatio, float dstTypeMax,
                              bool withGroupList, uint32_t* tilingKey)
    {
        const int64_t tokens = *(xDims.begin());
        const int64_t n1 = *(xDims.begin() + 1);
        const int64_t n2 = *(xDims.begin() + 2);
        gert::StorageShape x_shape = {xDims, xDims};
        gert::StorageShape p1_shape = {{n1, n1}, {n1, n1}};
        gert::StorageShape p2_shape = {{n2, n2}, {n2, n2}};
        gert::StorageShape group_shape = {{4}, {4}};
        gert::StorageShape out_shape = {xDims, xDims};
        gert::StorageShape scale_shape = {{tokens}, {tokens}};

        string compile_info_string = R"({
                                          "hardware_info": {
                                              "UB_SIZE": 262144,
                                              "L1_SIZE": 393216,
                                              "L0A_SIZE": 65536,
                                              "L0B_SIZE": 65536,
                                              "L0C_SIZE": 131072,
                                              "CORE_NUM": 1
                                          }
                                      })";
        map<string, string> soc_infos;
        map<string, string> aicore_spec;
        map<string, string> intrinsics;
        GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

        fe::PlatFormInfos platform_info;
        platform_info.Init();
        optiling::FlatQuantCompileInfo compile_info;
        compile_info.aicNum = 1;
        compile_info.aivNum = 1;
        compile_info.npuArch = Ops::Base::DAV_5162;

        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FlatQuant");
        if (opImpl == nullptr) {
            return ge::GRAPH_FAILED;
        }
        auto tiling_func = opImpl->tiling;

        auto param = gert::TilingData::CreateCap(8192);
        auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
        auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
        if (param == nullptr) {
            return ge::GRAPH_FAILED;
        }
        auto runOn = [&](auto& holder) {
            auto setup = [&](gert::TilingContext* ctx) {
                ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
                ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
                ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
                ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
            };
            gert::TilingContext* tiling_context = holder.template GetContext<gert::TilingContext>();
            setup(tiling_context);
            auto status = tiling_func(tiling_context);
            if (status == ge::GRAPH_SUCCESS && tilingKey != nullptr) {
                *tilingKey = tiling_context->GetTilingKey();
            }
            return status;
        };
        if (withGroupList) {
            auto holder = gert::TilingContextFaker()
                              .SetOpType("FlatQuant")
                              .NodeIoNum(4, 2)
                              .IrInstanceNum({1, 1, 1, 1})
                              .InputShapes({&x_shape, &p1_shape, &p2_shape, &group_shape})
                              .OutputShapes({&out_shape, &scale_shape})
                              .CompileInfo(&compile_info)
                              .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                              .NodeAttrs({{"clip_ratio", Ops::NN::AnyValue::CreateFrom<float>(clipRatio)},
                                          {"dst_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)},
                                          {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(dstTypeMax)},
                                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                              .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .TilingData(param.get())
                              .Workspace(ws_size)
                              .Build();
            return runOn(holder);
        }
        auto holder = gert::TilingContextFaker()
                          .SetOpType("FlatQuant")
                          .NodeIoNum(3, 2)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&x_shape, &p1_shape, &p2_shape})
                          .OutputShapes({&out_shape, &scale_shape})
                          .CompileInfo(&compile_info)
                          .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                          .NodeAttrs({{"clip_ratio", Ops::NN::AnyValue::CreateFrom<float>(clipRatio)},
                                      {"dst_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)},
                                      {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(dstTypeMax)},
                                      {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(param.get())
                          .Workspace(ws_size)
                          .Build();
        return runOn(holder);
    }
};

TEST_F(FlatQuantArch51Tiling, arch51_tiling_001_key7_success)
{
    uint32_t tilingKey = 0;
    EXPECT_EQ(RunTiling({2, 64, 64}, 1.0f, 0.0f, false, &tilingKey), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingKey, 7); // tokens>1 ⇒ 通用路径
}

TEST_F(FlatQuantArch51Tiling, arch51_tiling_002_key8_decode)
{
    uint32_t tilingKey = 0;
    EXPECT_EQ(RunTiling({1, 16, 16}, 1.0f, 0.0f, false, &tilingKey), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingKey, 8); // tokens==1 且 n1/n2<=32 ⇒ decode 极简路径
}

TEST_F(FlatQuantArch51Tiling, arch51_tiling_003_clip_ratio_nan_fail)
{
    // NaN 与上下界的两个有序比较均为假：反向形式（<=0 || >1）会放行 NaN 并把 NaN 写进
    // 量化参数（有限输入产出 NaN scale）；校验必须为正向范围判断取反
    EXPECT_EQ(RunTiling({2, 64, 64}, std::numeric_limits<float>::quiet_NaN(), 0.0f, false, nullptr), ge::GRAPH_FAILED);
}

TEST_F(FlatQuantArch51Tiling, arch51_tiling_004_group_list_fail)
{
    // 5162 tiling 不支持 group_list：非空必须拒绝
    EXPECT_EQ(RunTiling({2, 64, 64}, 1.0f, 0.0f, true, nullptr), ge::GRAPH_FAILED);
}

TEST_F(FlatQuantArch51Tiling, arch51_tiling_005_clip_ratio_out_of_range_fail)
{
    EXPECT_EQ(RunTiling({2, 64, 64}, 0.0f, 0.0f, false, nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling({2, 64, 64}, 1.5f, 0.0f, false, nullptr), ge::GRAPH_FAILED);
}
} // namespace
