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
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/max_pool_grad_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace PoolGradNameSpace;

namespace {
struct NchwTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
};

void RunNchwPoolGradTiling(gert::StorageShape x1Shape, gert::StorageShape x2Shape, gert::StorageShape gradShape,
                           gert::StorageShape yShape, std::vector<int64_t> ksize, std::vector<int64_t> strides,
                           const std::string& padding, NchwTilingResult& result)
{
    string compileInfoString = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nchw_nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::MaxPoolGradWithArgmaxCompileInfo compileInfo;

    std::string opType("MaxPoolGrad");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs(std::vector<void*>{&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &gradShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    result.status = opImpl->tiling(tilingContext);
    result.tilingKey = tilingContext->GetTilingKey();
}
} // namespace

class MaxPoolGradNchwTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolGradNchwTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPoolGradNchwTiling TearDown" << std::endl; }
};

// kH 超过 DataCopyPad 块数上限 4095 时仍由 NCHW 大核承接，kernel 侧按 4095 行分批搬运
TEST_F(MaxPoolGradNchwTiling, big_kernel_kh_exceeds_block_count_stays_on_nchw)
{
    gert::StorageShape x1Shape = {{1, 1, 8192, 1}, {1, 1, 8192, 1}};
    gert::StorageShape x2Shape = {{1, 1, 2, 1}, {1, 1, 2, 1}};
    gert::StorageShape gradShape = {{1, 1, 2, 1}, {1, 1, 2, 1}};
    gert::StorageShape yShape = {{1, 1, 8192, 1}, {1, 1, 8192, 1}};

    NchwTilingResult result;
    RunNchwPoolGradTiling(x1Shape, x2Shape, gradShape, yShape, {1, 1, 4096, 1}, {1, 1, 4096, 1}, "VALID", result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, GET_TPL_TILING_KEY(TPL_NCHW_BIG_KERNEL, TPL_NCHW_FORMAT, TPL_INT32, TPL_CHECK_RANGE));
}

// SAME padding 下按 grad 形状反推 pad 的路径
TEST_F(MaxPoolGradNchwTiling, same_padding_calculates_pad_from_grad)
{
    gert::StorageShape x1Shape = {{2, 3, 8, 8}, {2, 3, 8, 8}};
    gert::StorageShape x2Shape = {{2, 3, 4, 4}, {2, 3, 4, 4}};
    gert::StorageShape gradShape = {{2, 3, 4, 4}, {2, 3, 4, 4}};
    gert::StorageShape yShape = {{2, 3, 8, 8}, {2, 3, 8, 8}};

    NchwTilingResult result;
    RunNchwPoolGradTiling(x1Shape, x2Shape, gradShape, yShape, {1, 1, 2, 2}, {1, 1, 2, 2}, "SAME", result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.tilingKey, 0U);
}
