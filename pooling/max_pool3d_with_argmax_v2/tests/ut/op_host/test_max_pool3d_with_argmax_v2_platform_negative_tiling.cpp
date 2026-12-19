/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool3d_with_argmax_v2_platform_negative.cpp
 * \brief big_kernel_regbase 模板 GetPlatformInfo 在 platformInfo 与 compileInfo 均为空时的防御分支。
 */

#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#define private public
#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_base.h"
#undef private
#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_big_kernel_regbase.h"

using namespace std;
using namespace ge;

namespace {
void NullInputSlotForPlatform(gert::TilingContext* context, size_t offset)
{
    auto nodeInfo = context->GetComputeNodeInfo();
    size_t index = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum() + offset;
    auto chain = const_cast<gert::Chain*>(context->GetInput(index));
    ASSERT_NE(chain, nullptr);
    chain->GetValue<void*>() = nullptr;
}
} // namespace

TEST(MaxPool3DWithArgmaxV2PlatformNegative, big_kernel_regbase_get_platform_null_compile_info)
{
    static gert::StorageShape inputShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape outShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape indicesShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    static optiling::MaxPool3DWithArgmaxV2CompileInfo compileInfo;

    std::vector<int64_t> kernelSize = {2, 2, 2};
    std::vector<int64_t> stride = {2, 2, 2};
    std::vector<int64_t> padding = {0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DWithArgmaxV2")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outShape, &indicesShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"kernelSize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(kernelSize)},
                                  {"stride", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(stride)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(padding)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceilMode", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    NullInputSlotForPlatform(context, 0);
    NullInputSlotForPlatform(context, 1);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(context->GetCompileInfo(), nullptr);

    optiling::MaxPool3DWithArgmaxV2BigKernelRegbaseTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_FAILED);
}

TEST(MaxPool3DWithArgmaxV2PlatformNegative, all_tiling_templates_are_not_capable_without_platform_info)
{
    static gert::StorageShape inputShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape outShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape indicesShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    static optiling::MaxPool3DWithArgmaxV2CompileInfo compileInfo;

    std::vector<int64_t> kernelSize = {2, 2, 2};
    std::vector<int64_t> stride = {2, 2, 2};
    std::vector<int64_t> padding = {0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DWithArgmaxV2")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outShape, &indicesShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"kernelSize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(kernelSize)},
                                  {"stride", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(stride)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(padding)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceilMode", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    NullInputSlotForPlatform(context, 0);
    NullInputSlotForPlatform(context, 1);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);

    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2NoSplitTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2SplitDTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2SplitHTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2SplitWTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2HugeKernelTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2BigKernelTiling(context).IsCapable());
    EXPECT_FALSE(optiling::MaxPool3DWithArgmaxV2NoExpandIndicesTiling(context).IsCapable());
}
