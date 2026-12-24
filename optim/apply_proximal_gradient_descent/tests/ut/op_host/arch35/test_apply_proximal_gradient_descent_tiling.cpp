/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/apply_proximal_gradient_descent_tiling_data.h"

using namespace ge;
using namespace ut_util;

class ApplyProximalGradientDescentTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyProximalGradientDescentTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ApplyProximalGradientDescentTilingTest TearDown" << std::endl; }
};

namespace {
struct TilingCase {
    std::vector<int64_t> varDims = {128};
    std::vector<int64_t> alphaDims = {1};
    std::vector<int64_t> l1Dims = {1};
    std::vector<int64_t> l2Dims = {1};
    std::vector<int64_t> deltaDims;
    std::vector<int64_t> outDims;
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType outDtype = ge::DT_FLOAT;
    int mismatchIdx = -1;
    ge::DataType mismatchDtype = ge::DT_FLOAT16;
    uint64_t ubSize = 253952;
    int64_t coreNum = 64;
    bool nullPlatform = false;
    bool nullWorkspace = false;
    bool nullTilingData = false;
    int nullInputShape = -1;
    bool nullOutputShape = false;
    bool originMismatch = false;
    bool expectSuccess = true;
    uint64_t expectKey = 0;
};

static gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

static gert::StorageShape MakeMismatchedShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape = MakeShape(dims);
    if (!dims.empty()) {
        shape.MutableStorageShape().SetDim(0, dims[0] + 1);
    } else {
        shape.MutableStorageShape().AppendDim(1);
    }
    return shape;
}

static void RunTilingCase(const TilingCase& opt)
{
    std::string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "UB_SIZE": )" +
                                    std::to_string(opt.ubSize) + R"(, "CORE_NUM": )" + std::to_string(opt.coreNum) +
                                    R"(}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    std::string opType("ApplyProximalGradientDescent");
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(impl, nullptr);
    auto tilingFunc = impl->tiling;
    ASSERT_NE(tilingFunc, nullptr);

    std::vector<int64_t> deltaDims = opt.deltaDims.empty() ? opt.varDims : opt.deltaDims;
    std::vector<int64_t> outDims = opt.outDims.empty() ? opt.varDims : opt.outDims;
    gert::StorageShape varShape = opt.originMismatch ? MakeMismatchedShape(opt.varDims) : MakeShape(opt.varDims);
    gert::StorageShape alphaShape = MakeShape(opt.alphaDims);
    gert::StorageShape l1Shape = MakeShape(opt.l1Dims);
    gert::StorageShape l2Shape = MakeShape(opt.l2Dims);
    gert::StorageShape deltaShape = MakeShape(deltaDims);
    gert::StorageShape outShape = MakeShape(outDims);

    int32_t compileInfo = 0;
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(32);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &alphaShape, &l1Shape, &l2Shape, &deltaShape})
                      .OutputShapes({&outShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(opt.nullPlatform ? nullptr : reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, opt.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, opt.mismatchIdx == 1 ? opt.mismatchDtype : opt.dtype, ge::FORMAT_ND,
                                   ge::FORMAT_ND)
                      .NodeInputTd(2, opt.mismatchIdx == 2 ? opt.mismatchDtype : opt.dtype, ge::FORMAT_ND,
                                   ge::FORMAT_ND)
                      .NodeInputTd(3, opt.mismatchIdx == 3 ? opt.mismatchDtype : opt.dtype, ge::FORMAT_ND,
                                   ge::FORMAT_ND)
                      .NodeInputTd(4, opt.mismatchIdx == 4 ? opt.mismatchDtype : opt.dtype, ge::FORMAT_ND,
                                   ge::FORMAT_ND)
                      .NodeOutputTd(0, opt.outDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(opt.nullTilingData ? nullptr : param.get())
                      .Workspace(opt.nullWorkspace ? nullptr : workspace)
                      .Build();

    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    if (!opt.nullPlatform) {
        ASSERT_NE(context->GetPlatformInfo(), nullptr);
        context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }
    if (opt.nullInputShape >= 0) {
        auto slot = holder.GetContext<gert::KernelContext>()->MutableInput(opt.nullInputShape);
        ASSERT_NE(slot, nullptr);
        slot->Set(nullptr, nullptr);
    }
    if (opt.nullOutputShape) {
        auto slot = holder.GetContext<gert::KernelContext>()->MutableInput(5);
        ASSERT_NE(slot, nullptr);
        slot->Set(nullptr, nullptr);
    }

    EXPECT_EQ(tilingFunc(context), opt.expectSuccess ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    if (!opt.expectSuccess) {
        return;
    }
    EXPECT_EQ(context->GetTilingKey(), opt.expectKey);
    auto* tiling = reinterpret_cast<ApplyProximalGradientDescentTilingData*>(context->GetRawTilingData()->GetData());
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(context->GetBlockDim(), 0U);
    if (tiling->totalNum == 0) {
        EXPECT_EQ(context->GetBlockDim(), 1U);
        EXPECT_EQ(tiling->blockFactor, 0);
        EXPECT_EQ(tiling->ubFactor, 0);
    } else {
        EXPECT_GT(tiling->blockFactor, 0);
        EXPECT_GT(tiling->ubFactor, 0);
    }
}
} // namespace

TEST_F(ApplyProximalGradientDescentTilingTest, null_context_failed)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyProximalGradientDescent");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_EQ(impl->tiling(nullptr), ge::GRAPH_FAILED);
}

TEST_F(ApplyProximalGradientDescentTilingTest, tiling_parse_success)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyProximalGradientDescent");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    EXPECT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_SUCCESS);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp32_single_buffer)
{
    TilingCase opt;
    opt.varDims = {128};
    opt.expectKey = 0;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp16_single_buffer)
{
    TilingCase opt;
    opt.varDims = {8, 16};
    opt.dtype = ge::DT_FLOAT16;
    opt.outDtype = ge::DT_FLOAT16;
    opt.expectKey = 1;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp32_double_buffer)
{
    TilingCase opt;
    opt.varDims = {2048};
    opt.expectKey = 256;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp16_double_buffer)
{
    TilingCase opt;
    opt.varDims = {4096};
    opt.dtype = ge::DT_FLOAT16;
    opt.outDtype = ge::DT_FLOAT16;
    opt.expectKey = 257;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp32_empty_tensor)
{
    TilingCase opt;
    opt.varDims = {0};
    opt.expectKey = 256;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, fp16_empty_tensor)
{
    TilingCase opt;
    opt.varDims = {0};
    opt.dtype = ge::DT_FLOAT16;
    opt.outDtype = ge::DT_FLOAT16;
    opt.expectKey = 257;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, scalar_rank_zero_alpha_accepted)
{
    TilingCase opt;
    opt.varDims = {32};
    opt.alphaDims = {};
    opt.l1Dims = {};
    opt.l2Dims = {};
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_core_num_zero)
{
    TilingCase opt;
    opt.coreNum = 0;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_ub_size_zero)
{
    TilingCase opt;
    opt.ubSize = 0;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_ub_size_below_reserve)
{
    TilingCase opt;
    opt.ubSize = 4096;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_ub_factor_zero)
{
    TilingCase opt;
    opt.ubSize = 8320;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_var_shape_null)
{
    TilingCase opt;
    opt.nullInputShape = 0;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_delta_shape_null)
{
    TilingCase opt;
    opt.nullInputShape = 4;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_output_shape_null)
{
    TilingCase opt;
    opt.nullOutputShape = true;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_shape_mismatch)
{
    TilingCase opt;
    opt.varDims = {16};
    opt.deltaDims = {8};
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_origin_storage_mismatch)
{
    TilingCase opt;
    opt.varDims = {16};
    opt.originMismatch = true;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_element_count_overflow)
{
    TilingCase opt;
    opt.varDims = {std::numeric_limits<int64_t>::max(), 2};
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_byte_count_overflow)
{
    TilingCase opt;
    opt.varDims = {std::numeric_limits<int64_t>::max() / 2, 1};
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_dtype_int32)
{
    TilingCase opt;
    opt.dtype = ge::DT_INT32;
    opt.outDtype = ge::DT_INT32;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_input_dtype_mismatch)
{
    TilingCase opt;
    opt.mismatchIdx = 2;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_output_dtype_mismatch)
{
    TilingCase opt;
    opt.outDtype = ge::DT_FLOAT16;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_alpha_negative_dim)
{
    TilingCase opt;
    opt.alphaDims = {-1};
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_alpha_non_scalar)
{
    TilingCase opt;
    opt.alphaDims = {2};
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_input_shape_null_in_loop)
{
    TilingCase opt;
    opt.nullInputShape = 1;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_workspace_null)
{
    TilingCase opt;
    opt.nullWorkspace = true;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}

TEST_F(ApplyProximalGradientDescentTilingTest, invalid_tiling_data_null)
{
    TilingCase opt;
    opt.nullTilingData = true;
    opt.expectSuccess = false;
    RunTilingCase(opt);
}
