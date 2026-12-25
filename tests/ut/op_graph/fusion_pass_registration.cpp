/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_pass_registration.h"

#include <array>
#include <cstring>
#include <memory>

#include <gtest/gtest.h>

#include "ge/fusion/pass/fusion_pass_reg.h"
#include "version/ge-compiler_version.h"

namespace {
using ge::CustomPassStage;
using ge::fusion::CreateFusionPassFn;
using ge::fusion::FusionPassRegistrationData;
using ge::fusion::PassRegistrar;

struct Registration {
    const char* name;
    CustomPassStage stage{};
    CreateFusionPassFn create = nullptr;
    unsigned int count = 0;
};

Registration* FindRegistration(const char* name)
{
    // The registrations arrive during static initialization, before any UT runs.
    static std::array<Registration, 7> registrations{{
        {"MaxPoolFusionPass"},
        {"MaxPoolWithArgmaxV3FusionPass"},
        {"MaxPoolGradWithArgmaxV3FusionPass"},
        {"QuantBatchMatmulInplaceAddTransposeFusionPass"},
        {"QuantBatchMatmulV3TransposeFusionPass"},
        {"QuantBatchMatmulV3TransposeLimitFusionPass"},
        {"ZZMatMulTOQBMMV3FusionPass"},
    }};
    for (auto& registration : registrations) {
        if (name != nullptr && std::strcmp(name, registration.name) == 0) {
            return &registration;
        }
    }
    return nullptr;
}
} // namespace

extern "C" void ForwardPassRegistrar(PassRegistrar*, FusionPassRegistrationData&) asm(
    "__real__ZN2ge6fusion13PassRegistrarC1ERNS0_26FusionPassRegistrationDataE");
extern "C" void CapturePassRegistration(PassRegistrar*, FusionPassRegistrationData&) asm(
    "__wrap__ZN2ge6fusion13PassRegistrarC1ERNS0_26FusionPassRegistrationDataE");

extern "C" void CapturePassRegistration(PassRegistrar* registrar, FusionPassRegistrationData& data)
{
    const auto name = data.GetPassName();
    if (auto* registration = FindRegistration(name.GetString())) {
        registration->stage = data.GetStage();
        registration->create = data.GetCreatePassFn();
        ++registration->count;
    }
    ForwardPassRegistrar(registrar, data);
}

namespace ops::test {
std::unique_ptr<ge::fusion::FusionBasePass> CreateRegisteredFusionPass(const char* passName)
{
    const auto* registration = FindRegistration(passName);
    if (registration == nullptr || registration->count != 1U || registration->create == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<ge::fusion::FusionBasePass>(registration->create());
}

void ExpectFusionPassRegisteredBeforeInferShape(const char* passName)
{
#if GE_COMPILER_VERSION_NUM >= 90000000
    const auto* registration = FindRegistration(passName);
    ASSERT_NE(registration, nullptr);
    ASSERT_EQ(registration->count, 1U) << passName;
    EXPECT_EQ(registration->stage, CustomPassStage::kBeforeInferShape) << passName;
    const auto create = registration->create;
    ASSERT_NE(create, nullptr) << passName;
    const std::unique_ptr<ge::fusion::FusionBasePass> pass(create());
    ASSERT_NE(pass, nullptr) << passName;
#else
    GTEST_SKIP() << passName << " is not registered with GE before 9.0.";
#endif
}
} // namespace ops::test
