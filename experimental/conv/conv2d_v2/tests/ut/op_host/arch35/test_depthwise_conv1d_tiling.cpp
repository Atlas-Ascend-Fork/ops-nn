/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <initializer_list>
#include "register/op_impl_registry.h"
#include "op_impl_registry.h"
#include "tiling_context_faker.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_graph/depthwise_conv1d_proto.h"
#include "../../../../op_host/arch35/depthwise_conv1d_tiling.h"

namespace {
using Ops::NN::AnyValue;

using Dims = std::initializer_list<int64_t>;

void CheckShapes(Dims input, Dims filter, Dims shift, Dims output, int64_t hasBias,
                 ge::graphStatus status = ge::GRAPH_FAILED, uint64_t key = 0, uint32_t blocks = 0, int64_t pad = 0,
                 ge::DataType dtype = ge::DT_FLOAT, bool isNlc = false)
{
    gert::StorageShape x = {input, input};
    gert::StorageShape weight = {filter, filter};
    gert::StorageShape bias = {shift, shift};
    gert::StorageShape y = {output, output};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    optiling::DepthwiseConv1dArch35CompileInfo compileInfo{64};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspace, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("DepthwiseConv1d")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&x, &weight, &bias})
                      .OutputShapes({&y})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"pad", AnyValue::CreateFrom<int64_t>(pad)},
                                  {"has_bias", AnyValue::CreateFrom<int64_t>(hasBias)},
                                  {"is_nlc", AnyValue::CreateFrom<int64_t>(isNlc)},
                                  {"dilation", AnyValue::CreateFrom<int64_t>(1)},
                                  {"enable_hf32", AnyValue::CreateFrom<int64_t>(dtype == ge::DT_FLOAT)}})
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv1d");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    ASSERT_EQ(impl->tiling(context), status);
    if (status == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetTilingKey(), key);
        EXPECT_EQ(context->GetBlockDim(), blocks);
        ASSERT_NE(context->GetWorkspaceSizes(1), nullptr);
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0U);
    }
}

void CheckTiling(int64_t batches, int64_t channels, int64_t length, int64_t pad, ge::DataType dtype, bool isNlc,
                 ge::graphStatus status, uint64_t key = 0, uint32_t blocks = 0)
{
    const int64_t outLength = length + 2 * pad - 3;
    CheckShapes({batches, channels, length}, {channels, 1, 4}, {channels}, {batches, channels, outLength}, 1, status,
                key, blocks, pad, dtype, isNlc);
}

TEST(DepthwiseConv1dTiling, RejectsMalformedInputs)
{
    CheckShapes({16, 4}, {16, 1, 4}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {1, 1, 4}, {1}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 4}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 2, 4}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {1}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {1, 16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4294967300LL}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, -1}, {16, 1, 4}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, -1, 4}, {16}, {1, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16}, {1, 16, 1}, 2);
}

TEST(DepthwiseConv1dTiling, RejectsInconsistentOutput)
{
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16}, {16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16}, {2, 16, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16}, {1, 17, 1}, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16}, {1, 16, 2}, 1);
}

TEST(DepthwiseConv1dTiling, DisabledBiasAcceptsWeightPlaceholder)
{
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16, 1, 4}, {1, 16, 1}, 0, ge::GRAPH_SUCCESS, 101, 1);
    CheckShapes({1, 16, 4}, {16, 1, 4}, {16, 1, 4}, {1, 16, 3}, 0, ge::GRAPH_SUCCESS, 102, 16, 1);
    CheckShapes({1, 256, 129}, {256, 1, 4}, {256, 1, 4}, {1, 256, 132}, 0, ge::GRAPH_SUCCESS, 103, 4, 3, ge::DT_BF16,
                true);
    CheckShapes({1, 256, 5}, {256, 1, 4}, {256, 1, 4}, {1, 256, 2}, 0, ge::GRAPH_SUCCESS, 104, 1, 0, ge::DT_BF16);
}

TEST(DepthwiseConv1dTiling, FullFilterAndPaddedRows)
{
    CheckTiling(1, 16, 4, 0, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS, 101, 1);
    CheckTiling(1, 16, 4, 1, ge::DT_FLOAT, false, ge::GRAPH_SUCCESS, 102, 16);
}

TEST(DepthwiseConv1dTiling, ChannelStreamAndAlignedShortRows)
{
    CheckTiling(1, 256, 129, 3, ge::DT_BF16, true, ge::GRAPH_SUCCESS, 103, 4);
    CheckTiling(1, 256, 5, 0, ge::DT_BF16, false, ge::GRAPH_SUCCESS, 104, 1);
}

TEST(DepthwiseConv1dTiling, MultipleBatchesRequireFallback)
{
    CheckTiling(2, 16, 4, 1, ge::DT_FLOAT, false, ge::GRAPH_FAILED);
}

TEST(DepthwiseConv1dTiling, PaddingCannotSubstituteForFullFilter)
{
    // The padded output has two elements, but only three input samples are available.
    CheckTiling(1, 16, 3, 1, ge::DT_FLOAT, false, ge::GRAPH_FAILED);
}
} // namespace
