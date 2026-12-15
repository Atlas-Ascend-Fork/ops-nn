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
 * \file test_max_pool3d_with_argmax_v2_negative_tiling.cpp
 * \brief MaxPool3DWithArgmaxV2 基类异常分支覆盖: platformInfo 与 compileInfo 均为空时
 *        GetPlatformInfo 拒绝。正常 tiling 流程框架会先行保证 platformInfo 非空, 故通过 test-local
 *        子类直接驱动基类 GetPlatformInfo 覆盖该防御分支。
 */

#include <array>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_base.h"
#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_tiling_nc_transpose.h"
#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_simt_tiling.h"
#include "pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_gather_tiling.h"

using namespace std;
using namespace ge;

namespace {
class TestableBaseTiling : public optiling::MaxPool3DWithArgmaxV2BaseTiling {
public:
    using optiling::MaxPool3DWithArgmaxV2BaseTiling::GetPlatformInfo;
    using optiling::MaxPool3DWithArgmaxV2BaseTiling::MaxPool3DWithArgmaxV2BaseTiling;
};

static void NullInputSlot(gert::TilingContext* context, size_t offset)
{
    auto nodeInfo = context->GetComputeNodeInfo();
    size_t index = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum() + offset;
    auto chain = const_cast<gert::Chain*>(context->GetInput(index));
    ASSERT_NE(chain, nullptr);
    chain->GetValue<void*>() = nullptr;
}

// 构造一个 platformInfo 与 compileInfo 槽位均为空的 tiling 上下文，直接驱动各模板的 GetPlatformInfo。
static gert::KernelRunContextHolder BuildNullPlatformCompileInfoContext(const void* tilingData,
                                                                        gert::StorageShape* inputShape,
                                                                        gert::StorageShape* outShape,
                                                                        gert::StorageShape* indicesShape)
{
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
                      .InputShapes({inputShape})
                      .OutputShapes({outShape, indicesShape})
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
                      .TilingData(tilingData)
                      .Build();
    return holder;
}

template <typename TilingT>
static void RunNullPlatformCompileInfoCase()
{
    static gert::StorageShape inputShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape outShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static gert::StorageShape indicesShape = {{1, 8, 6, 6, 6}, {1, 8, 6, 6, 6}};
    static auto tilingData = gert::TilingData::CreateCap(4096);

    auto holder = BuildNullPlatformCompileInfoContext(tilingData.get(), &inputShape, &outShape, &indicesShape);
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    NullInputSlot(context, 0);
    NullInputSlot(context, 1);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(context->GetCompileInfo(), nullptr);

    TilingT tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_FAILED);
}
} // namespace

class MaxPool3DWithArgmaxV2NegativeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DWithArgmaxV2NegativeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPool3DWithArgmaxV2NegativeTiling TearDown" << std::endl; }
};

// platformInfo 与 compileInfo 均为空: 基类 GetPlatformInfo 打印错误并返回 GRAPH_FAILED
TEST_F(MaxPool3DWithArgmaxV2NegativeTiling, base_get_platform_null_compile_info)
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

    // 清空 compileInfo(offset 0) 与 platformInfo(offset 1) 输入槽
    NullInputSlot(context, 0);
    NullInputSlot(context, 1);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(context->GetCompileInfo(), nullptr);

    TestableBaseTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_FAILED);
}

// 各模板 GetPlatformInfo 在 platformInfo 与 compileInfo 均为空时的防御分支。
TEST_F(MaxPool3DWithArgmaxV2NegativeTiling, nc_transpose_get_platform_null_compile_info)
{
    RunNullPlatformCompileInfoCase<optiling::MaxPool3DWithArgmaxV2NcTransposeTiling>();
}

TEST_F(MaxPool3DWithArgmaxV2NegativeTiling, simt_get_platform_null_compile_info)
{
    RunNullPlatformCompileInfoCase<optiling::MaxPool3DWithArgmaxV2TilingSIMT>();
}

TEST_F(MaxPool3DWithArgmaxV2NegativeTiling, gather_get_platform_null_compile_info)
{
    RunNullPlatformCompileInfoCase<optiling::MaxPool3DWithArgmaxV2GatherTiling>();
}
