/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdlib>
#include <string>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"

// The API runner installs the NN registry before suite setup. Extend that
// registry only when a suite needs math inference and it is not yet loaded.
class BatchMatMulMathApiTest : public testing::Test {
protected:
    static void SetUpTestSuite()
    {
        auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
        ASSERT_NE(registry, nullptr);
        const auto* reduceSum = registry->GetOpImpl("ReduceSum");
        if (reduceSum != nullptr && reduceSum->infer_shape != nullptr) {
            return;
        }
        const char* opp = std::getenv("ASCEND_OPP_PATH");
        std::string root;
        if (opp != nullptr && *opp != '\0') {
            root = opp;
        } else {
            const char* toolkit = std::getenv("ASCEND_TOOLKIT_HOME");
            ASSERT_NE(toolkit, nullptr) << "Set ASCEND_OPP_PATH or ASCEND_TOOLKIT_HOME for math inference";
            root = std::string(toolkit) + "/opp";
        }
#if defined(__aarch64__)
        constexpr auto arch = "aarch64";
#else
        constexpr auto arch = "x86_64";
#endif
        const std::string path = root + "/built-in/op_impl/ai_core/tbe/op_host/lib/linux/" + arch +
                                 "/libophost_math.so";
        gert::OppSoDesc math({ge::AscendString(path.c_str())}, "math_so");
        ASSERT_EQ(registry->AddSoToRegistry(math), ge::GRAPH_SUCCESS) << path;
        reduceSum = registry->GetOpImpl("ReduceSum");
        ASSERT_NE(reduceSum, nullptr);
        ASSERT_NE(reduceSum->infer_shape, nullptr);
    }
};
