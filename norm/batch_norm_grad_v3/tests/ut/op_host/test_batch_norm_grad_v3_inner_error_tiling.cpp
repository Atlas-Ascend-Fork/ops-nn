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

template <class T>
class Exposed : public T {
public:
    using T::T;
    ge::graphStatus CallGetShapeAttrsInfo() { return this->GetShapeAttrsInfo(); }
    ge::graphStatus CallPostTiling() { return this->PostTiling(); }
    ge::graphStatus CallGetWorkspaceSize() { return this->GetWorkspaceSize(); }
};

// nullSlot：构建后置空的 TilingContext 输出槽（3 = tiling data，4 = workspace；SIZE_MAX 表示不置空）。
gert::KernelRunContextHolder MakeNoWorkspaceContextImpl(const char* opType, fe::PlatFormInfos& platform,
                                                        gert::TilingData* tilingData)
{
    // 上下文只保存指针、不接管所有权：workspace 缓冲区必须比上下文活得久，这里登记到静态表，进程结束才释放
    // 用 shared_ptr<void> 保管，不依赖 ContinuousVector::Create 的具体返回类型（不同 CANN 版本可能不同）
    static std::vector<std::shared_ptr<void>> g_workspaceKeepAlive;
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    // 输入/输出 shape 同样只以指针形式挂进上下文，必须是静态对象
    static gert::StorageShape shape = MakeShape({2, 3, 4});
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .CompileInfo(&compileInfoPlaceholder)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsHolder.get()))
                      .Build();
    g_workspaceKeepAlive.emplace_back(std::move(wsHolder));
    return holder;
}

void NullOutputSlot(gert::KernelContext* kernel, size_t index)
{
    ASSERT_NE(kernel, nullptr);
    auto* slot = kernel->GetOutput(index);
    ASSERT_NE(slot, nullptr);
    slot->Set(nullptr, nullptr);
}

gert::KernelRunContextHolder MakeNoWorkspaceContext(const char* opType, fe::PlatFormInfos& platform,
                                                    gert::TilingData* tilingData, size_t nullSlot = 4)
{
    auto holder = MakeNoWorkspaceContextImpl(opType, platform, tilingData);
    if (nullSlot != SIZE_MAX) {
        NullOutputSlot(holder.GetContext<gert::KernelContext>(), nullSlot);
    }
    return holder;
}
} // namespace

#include "../../../op_host/batch_norm_grad_v3_tiling.h"
#include "../../../op_host/batch_norm_grad_v3_base_tiling.h"
#include "../../../op_host/batch_norm_grad_v3_tiling_ra_split_r.h"

TEST(BatchNormGradV3InnerError, baseNullContextReportsInnerError)
{
    optiling::BatchNormGradV3BaseTilingData data;
    Exposed<optiling::BatchNormGradV3Base> tiling(nullptr);
    ResetErrorManager();
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    ExpectInnerError("TilingContext is null");
    (void)data;
}

class ExposedV3TilingBase : public optiling::BatchNormGradV3TilingBase {
public:
    using optiling::BatchNormGradV3TilingBase::BatchNormGradV3TilingBase;
    bool IsCapable() override { return true; }
    uint64_t GetTilingKey() const override { return 0; }
    ge::graphStatus GetWorkspaceSize() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
    ge::graphStatus CallGetPlatformInfo() { return GetPlatformInfo(); }
};

TEST(BatchNormGradV3InnerError, raSplitRWithoutWorkspaceReportsInnerError)
{
    fe::PlatFormInfos platform;
    platform.Init();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeNoWorkspaceContext("BatchNormGradV3", platform,
                                         reinterpret_cast<gert::TilingData*>(tilingData.get()));
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    NullOutputSlot(holder.GetContext<gert::KernelContext>(), 4);
    Exposed<optiling::BatchNormGradV3TilingRASplitR> tiling(context);
    ResetErrorManager();
    EXPECT_EQ(tiling.CallGetWorkspaceSize(), ge::GRAPH_FAILED);
    ExpectInnerError(nullptr);
}
