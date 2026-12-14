/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"

namespace {
std::string ExpectInnerError(const char* expectedPrefix)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        const std::string line = "error_id=" + std::string(err.error_id) + " message=" + err.error_message;
        std::cout << "[inner-error ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_FALSE(errors.empty());
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    if (expectedPrefix != nullptr && expectedPrefix[0] != '\0') {
        EXPECT_NE(text.find(expectedPrefix), std::string::npos) << text;
    }
    return text;
}

void ResetErrorManager()
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// faker 需要非空 compile info 才能构建 TilingContext；这里只借用指针，不解释其内容。
static int64_t compileInfoPlaceholder = 0;

// nullSlot：构建后置空的 TilingContext 输出槽（3 = tiling data，4 = workspace；SIZE_MAX 表示不置空）。

} // namespace

TEST(AddRmsNormDynamicQuantV2InnerError, tilingGammaShapeMissingReportsInnerError)
{
    fe::PlatFormInfos platform;
    platform.Init();
    gert::StorageShape shape = MakeShape({2, 3, 4});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormDynamicQuantV2")
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&shape, &shape, &shape, &shape, &shape})
                      .OutputShapes({&shape})
                      .CompileInfo(&compileInfoPlaceholder)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(reinterpret_cast<gert::TilingData*>(tilingData.get()))
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->MutableInput(2), nullptr);
    kernel->MutableInput(2)->Set(nullptr, nullptr); // gamma（输入 2）shape 槽位置空
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputShape(2), nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormDynamicQuantV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    ResetErrorManager();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    // 目标分支（arch35 入口的 gamma shape 判空）位于一个与 arch22 入口同名的函数里，注册表里生效的是哪一套
    // 由链接顺序决定：ascend950 单芯片构建只会注册 arch35 入口；多芯片组合构建里可能是 arch22 入口
    // （它先校验平台 UB 大小并固定上报 "ubSize less or equal than zero"），此时目标分支不可达，报告为跳过。
    // 只有确认执行的是 arch22 入口（出现其固定文案）才跳过；其余任何文案（包括目标文案回退）一律判失败。
    const std::string innerText = ExpectInnerError("EZ9999");
    if (innerText.find("Get gamma input shape nullptr") == std::string::npos) {
        EXPECT_NE(innerText.find("ubSize less or equal than zero"), std::string::npos) << innerText;
        GTEST_SKIP() << "the registered tiling entry is the arch22 one in this build; actual report: " << innerText;
    }
}
