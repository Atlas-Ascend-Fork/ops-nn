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
 * \file test_adaptive_max_pool3d_big_pool_negative_tiling.cpp
 * \brief AdaptiveMaxPool3d big pool 模板异常分支覆盖: DoOpTiling 在 coreNum 为 0 时拒绝 tiling。
 *        正常 tiling 流程中 AdaptiveMaxPool3dTilingBase::GetPlatformInfo 会先行拦截 coreNum 为 0,
 *        故此处通过 test-local 子类直接驱动 DoOpTiling 覆盖该防御分支。
 */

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
#include "pooling/adaptive_max_pool3d/op_host/adaptive_max_pool3d_tiling.h"

using namespace std;
using namespace ge;

namespace {
class TestableBigPoolTiling : public optiling::AdaptiveMaxPool3dBigPoolTiling {
public:
    using optiling::AdaptiveMaxPool3dBigPoolTiling::AdaptiveMaxPool3dBigPoolTiling;
    using optiling::AdaptiveMaxPool3dBigPoolTiling::DoOpTiling;
};
} // namespace

class AdaptiveMaxPool3dBigPoolNegativeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveMaxPool3dBigPoolNegativeTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdaptiveMaxPool3dBigPoolNegativeTiling TearDown" << std::endl; }
};

// coreNum 为 0: DoOpTiling 的 else 分支打印错误日志并返回 GRAPH_FAILED
TEST_F(AdaptiveMaxPool3dBigPoolNegativeTiling, adaptive_max_pool3d_big_pool_zero_core_num)
{
    gert::StorageShape xShape = {{1, 1, 32, 32, 32}, {1, 1, 32, 32, 32}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::AdaptiveMaxPool3dCompileInfo compile_info;
    auto tiling_data = gert::TilingData::CreateCap(4096);
    auto workspace_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_holder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("AdaptiveMaxPool3d")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tiling_data.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    TestableBigPoolTiling tiling(context);
    tiling.input_.coreNum = 0;
    tiling.input_.N = 1;
    tiling.input_.C = 1;
    tiling.input_.Do = 1;
    tiling.input_.Ho = 1;
    tiling.input_.Wo = 1;

    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_FAILED);
}
