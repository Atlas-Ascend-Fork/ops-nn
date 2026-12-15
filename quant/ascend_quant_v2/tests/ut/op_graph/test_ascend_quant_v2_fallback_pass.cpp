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
 * \file test_ascend_quant_v2_fallback.cpp
 * \brief Fallback host execute error-path tests (EZ9999 internal error code).
 */
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "base/err_mgr.h"
#include "op_fallback.h"

namespace {
// 仅替换 ACLNN 调用边界并记录派发次数; 注册被抑制, 避免桩替换生产注册表项
static int g_dispatchCount = 0;
template <typename... Args>
ge::graphStatus CaptureDispatch(const char* api, gert::OpExecuteContext* ctx, Args&&... args)
{
    (void)api;
    (void)ctx;
    (void)sizeof...(args);
    ++g_dispatchCount;
    return ge::GRAPH_SUCCESS;
}

struct IgnoreFallbackRegistration {
    template <typename Function>
    bool OpExecuteFunc(Function) const
    {
        return true;
    }
};
} // namespace

// 直接编译被测源文件并替换 ACLNN 调用边界; IMPL_OP 重定义为空注册, 保证生产注册表项不被覆盖
#pragma push_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")
#pragma push_macro("IMPL_OP")
#undef CANN_OPS_OPB_SYN_EXEC_ACLNN
#undef IMPL_OP
#define CANN_OPS_OPB_SYN_EXEC_ACLNN(ctx, api, ...) CaptureDispatch(#api, ctx, __VA_ARGS__)
#define IMPL_OP(opType) \
    static const bool kAqv2FallbackTestRegistration = IgnoreFallbackRegistration {}
#include "../../../op_graph/ascend_quant_v2_fallback.cpp"
#pragma pop_macro("IMPL_OP")
#pragma pop_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")

namespace {
static bool HasEZ9999()
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& e : errors) {
        if (e.error_id != nullptr && std::string(e.error_id.get()) == "EZ9999") {
            return true;
        }
    }
    return false;
}
} // namespace

TEST(AscendQuantV2Fallback, NullContextReportsInnerEz9999)
{
    // OpExecuteContext 为空属宿主回退框架契约失败, 走 OP_LOGE 自带的 EZ9999 内部错误码上报,
    // 不占用用户错误码段(EZ1008 注册项缺 Possible Cause/Symptom, 用户无法闭环)。
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages(); // 清除上一用例残留捕获
    g_dispatchCount = 0;
    EXPECT_EQ(fallback::AscendQuantHostExecuteFunc(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(g_dispatchCount, 0); // 失败发生在 ACLNN 派发之前
    EXPECT_TRUE(HasEZ9999());
}
