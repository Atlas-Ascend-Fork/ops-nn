/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_COMMON_TESTS_UT_NPU_ARCH_MOCK_H_
#define MATMUL_COMMON_TESTS_UT_NPU_ARCH_MOCK_H_

#include <cstdint>
#include <map>
#include <string>

#include "platform/platform_info.h"

namespace ops {
namespace ut {

inline void RegisterNpuArchResource(const std::string& socVersion, int32_t npuArch)
{
    auto& platformInfo = fe::PlatformInfoManager::Instance().platform_infos_map_[socVersion];
    platformInfo.Init();
    std::map<std::string, std::string> version = {{"NpuArch", std::to_string(npuArch)}};
    platformInfo.SetPlatformRes("version", version);
}

} // namespace ut
} // namespace ops

#endif // MATMUL_COMMON_TESTS_UT_NPU_ARCH_MOCK_H_
