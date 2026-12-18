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
 * \file test_max_pool_v3_negative_tiling.cpp
 * \brief MaxPoolV3 arch35 small kernel 分支覆盖:
 *   - NCHW small kernel: CalcSplitMaxRows/Cols 输出因子回退为 0、CalcSplitMaxCols 入参非法、
 *     CalcSplitMaxBatch 入参非法
 *   - NHWC small kernel: 切行/切列入参非法、行因子回退为 0、单窗口索引越界
 * 这些防御分支在正常 tiling 流程中被上游 IsCapable 与形状/属性校验保证不会触发, 故通过 test-local
 * 子类直接驱动对应方法。
 */

#include <array>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "pooling/max_pool_v3/op_host/arch35/max_pool_v3_small_kernel_tiling.h"
#include "pooling/max_pool_v3/op_host/arch35/max_pool_v3_small_kernel_nhwc_tiling.h"

#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

namespace {
class ExposedSmallKernelTiling : public optiling::MaxPoolV3SmallKernelTiling {
public:
    using optiling::MaxPoolV3SmallKernelTiling::CalcSplitMaxBatch;
    using optiling::MaxPoolV3SmallKernelTiling::CalcSplitMaxCols;
    using optiling::MaxPoolV3SmallKernelTiling::CalcSplitMaxRows;
    using optiling::MaxPoolV3SmallKernelTiling::MaxPoolV3SmallKernelTiling;

    void Setup(int64_t outH, int64_t outW, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t batches)
    {
        oneBlockNum_ = 32;
        availableUb_ = 1024;
        isPadding_ = false;
        inputData.batches = batches;
        inputData.outShape[optiling::H_DIM] = outH;
        inputData.outShape[optiling::W_DIM] = outW;
        inputData.kernelSize[optiling::H_DIM] = kH;
        inputData.kernelSize[optiling::W_DIM] = kW;
        inputData.stride[optiling::H_DIM] = sH;
        inputData.stride[optiling::W_DIM] = sW;
    }
};

class ExposedNhwcSmallKernelTiling : public optiling::MaxPoolV3NHWCSmallKernelTiling {
public:
    using optiling::MaxPoolV3NHWCSmallKernelTiling::CalcSplitMaxCols;
    using optiling::MaxPoolV3NHWCSmallKernelTiling::CalcSplitMaxRows;
    using optiling::MaxPoolV3NHWCSmallKernelTiling::MaxPoolV3NHWCSmallKernelTiling;

    void Setup(int64_t outH, int64_t outW, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t batches)
    {
        oneBlockNum_ = 32;
        availableUb_ = 1024;
        isPadding_ = false;
        inputData.channels = 1;
        inputData.batches = batches;
        inputData.outShape[optiling::H_DIM] = outH;
        inputData.outShape[optiling::W_DIM] = outW;
        inputData.kernelSize[optiling::H_DIM] = kH;
        inputData.kernelSize[optiling::W_DIM] = kW;
        inputData.stride[optiling::H_DIM] = sH;
        inputData.stride[optiling::W_DIM] = sW;
    }

    bool CanFitWindow(int64_t height)
    {
        Setup(1, 1, height, 1, 1, 1, 1);
        availableUb_ = 196608;
        return IsBufferCapable();
    }
};
} // namespace

class MaxPoolV3NegativeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolV3NegativeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPoolV3NegativeTiling TearDown" << std::endl; }
};

static gert::KernelRunContextHolder BuildMinimalContext()
{
    static gert::StorageShape xShape = {{1, 1, 4, 4}, {1, 1, 4, 4}};
    static gert::StorageShape yShape = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    static optiling::MaxPoolV3CompileInfo compileInfo;
    compileInfo.coreNum = 8;
    compileInfo.ubSize = 196608;

    return gert::TilingContextFaker()
        .SetOpType("MaxPoolV3")
        .NodeIoNum(1, 1)
        .IrInstanceNum({1})
        .InputShapes({&xShape})
        .OutputShapes({&yShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
}

// NCHW small kernel: CalcSplitMaxRows 中 outUbFactorH_ 回退为 0
TEST_F(MaxPoolV3NegativeTiling, small_kernel_split_rows_zero_factor)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 65536, 1, 1, 1, 1);
    tiling.CalcSplitMaxRows(1);
    EXPECT_LE(tiling.outUbFactorH_, 0);
}

// NCHW small kernel: CalcSplitMaxCols 入参 minInRows 非法
TEST_F(MaxPoolV3NegativeTiling, small_kernel_split_cols_invalid_rows)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 1, 1, 1, 1, 1);
    tiling.CalcSplitMaxCols(0);
}

// NCHW small kernel: CalcSplitMaxCols 中 outUbFactorW_ 回退为 0
TEST_F(MaxPoolV3NegativeTiling, small_kernel_split_cols_zero_factor)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 1, 1, 1, 1, 1);
    tiling.CalcSplitMaxCols(65536);
    EXPECT_LE(tiling.outUbFactorW_, 0);
}

// NCHW small kernel: CalcSplitMaxBatch 入参非法
TEST_F(MaxPoolV3NegativeTiling, small_kernel_split_batch_invalid)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 1, 1, 1, 1, 1);
    tiling.CalcSplitMaxBatch(0, 1);
}

// NHWC small kernel: CalcSplitMaxRows 中 outUbFactorH_ 回退为 0
TEST_F(MaxPoolV3NegativeTiling, nhwc_small_kernel_split_rows_zero_factor)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedNhwcSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 65536, 1, 1, 1, 1);
    tiling.CalcSplitMaxRows(1);
    EXPECT_LE(tiling.outUbFactorH_, 0);
}

// NHWC small kernel: CalcSplitMaxCols 入参 minInRows 非法
TEST_F(MaxPoolV3NegativeTiling, nhwc_small_kernel_split_cols_invalid_rows)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedNhwcSmallKernelTiling tiling(context);
    tiling.Setup(1, 1, 1, 1, 1, 1, 1);
    tiling.CalcSplitMaxCols(0);
}

// NHWC small kernel: 切列前检查单个窗口对齐后的索引范围
TEST_F(MaxPoolV3NegativeTiling, nhwc_small_kernel_window_index_limit)
{
    auto holder = BuildMinimalContext();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ExposedNhwcSmallKernelTiling tiling(context);
    // 每行对齐到 32 个元素，2048 行恰好超出 uint16 索引上限。
    EXPECT_TRUE(tiling.CanFitWindow(2047));
    EXPECT_FALSE(tiling.CanFitWindow(2048));
    EXPECT_FALSE(tiling.CanFitWindow(65536));
}
