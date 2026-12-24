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
#include <map>
#include <string>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
using namespace ge;

TEST(ScatterSubTilingExtra, tiling_parse_success)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterSub");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    struct DummyCompileInfo {
        int64_t data[8] = {};
    } compileInfo;
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterSub")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>("{}"), &platform})
                      .Outputs({&compileInfo})
                      .Build();
    auto* context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_SUCCESS);
}

TEST(ScatterSubTilingExtra, create_compile_info)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterSub");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    void* info = impl->compile_info_creator();
    ASSERT_NE(info, nullptr);
    ASSERT_NE(impl->compile_info_deleter, nullptr);
    impl->compile_info_deleter(info);
}
