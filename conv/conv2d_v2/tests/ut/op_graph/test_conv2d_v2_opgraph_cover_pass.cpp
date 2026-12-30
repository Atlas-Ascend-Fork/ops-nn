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
 * \file test_conv2d_v2_opgraph_cover_pass.cpp
 * \brief Remaining helper branches for Conv2DV2 OpSelectFormat (align/ceil edge values,
 *        arch5162 platform failure and c04-disable path, Conv2dV2CheckHelper arch5162 list).
 */

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

#include "graph/types.h"
#include "platform/platform_info.h"

#include "../../../op_graph/conv2d_v2_op_graph.cpp"
#include "../../../op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.h"

#include "ge/fusion/pass/fusion_pass_reg.h"

// GE 内部融合 pass 注册表未在公开头文件中暴露（libge_common.so 导出符号），这里按导出签名做最小声明，
// 用于通过真实注册表取回已注册的 Conv2dToConv2dV2FusionPass 并调用其工厂函数。
namespace ge {
namespace fusion {
class PassRegistry {
public:
    static PassRegistry& GetInstance();
    std::vector<FusionPassRegistrationData> GetFusionPassRegDataByStage(CustomPassStage stage) const;
};
} // namespace fusion
} // namespace ge

namespace {
using namespace ge;
using namespace fe;

struct PlatformState {
    std::map<std::string, PlatformInfo> platformInfoMap;
    std::map<std::string, PlatFormInfos> platformInfosMap;
    OptionalInfo optionalInfo;
    std::string optionalInfosSoc;
    std::map<std::string, std::vector<std::string>> optionalInfosFixPipe;
};

PlatformState CapturePlatform()
{
    PlatformState state;
    state.platformInfoMap = PlatformInfoManager::Instance().platform_info_map_;
    state.platformInfosMap = PlatformInfoManager::Instance().platform_infos_map_;
    state.optionalInfo = PlatformInfoManager::Instance().opti_compilation_info_;
    state.optionalInfosSoc = PlatformInfoManager::Instance().opti_compilation_infos_.GetSocVersion();
    state.optionalInfosFixPipe = PlatformInfoManager::Instance().opti_compilation_infos_.GetFixPipeDtypeMap();
    return state;
}

void RestorePlatform(const PlatformState& state)
{
    PlatformInfoManager::Instance().platform_info_map_ = state.platformInfoMap;
    PlatformInfoManager::Instance().platform_infos_map_ = state.platformInfosMap;
    OptionalInfo optionalInfo = state.optionalInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(state.optionalInfosSoc);
}

void ClearPlatform()
{
    PlatformInfoManager::Instance().platform_info_map_.clear();
    PlatformInfoManager::Instance().platform_infos_map_.clear();
    OptionalInfo emptyOptional;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptional);
    OptionalInfos emptyOptionalInfos;
    emptyOptionalInfos.Init();
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptionalInfos);
}

class Conv2dV2OpGraphCoverTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override { RestorePlatform(platformState_); }

    PlatformState platformState_;
};

TEST_F(Conv2dV2OpGraphCoverTest, AlignAndCeilDivEdgeValues)
{
    EXPECT_EQ(ops::AlignB(5, 0), 5);
    EXPECT_EQ(ops::AlignB(5, 4), 8);
    EXPECT_EQ(ops::CeilDiv(16, 5), 4);
    EXPECT_EQ(ops::CeilDiv(5, 0), 5);
}

TEST_F(Conv2dV2OpGraphCoverTest, Arch5162PlatformFailure)
{
    ClearPlatform();
    EXPECT_FALSE(ops::IsArch5162());
    // nullptr context + non-5162 falls through to default FRACTAL_Z specification list
    EXPECT_FALSE(ops::GetC04EnableFlag(nullptr));
    AscendString result;
    EXPECT_EQ(ops::Conv2dV2OpSelectFormat(nullptr, result), GRAPH_SUCCESS);
    ASSERT_NE(result.GetString(), nullptr);
    EXPECT_NE(std::string(result.GetString()).find("FRACTAL_Z"), std::string::npos);
}

TEST_F(Conv2dV2OpGraphCoverTest, Arch5162DisablesC04AndUsesArch5162List)
{
    // Mock an Ascend5162 platform (short_soc_version is what IsArch5162 checks)
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.str_info.short_soc_version = "Ascend5162";
    platformInfo.soc_info.arch_type = static_cast<int32_t>(Ops::Base::DAV_5162);
    optionalInfo.soc_version = "Ascend5162";
    PlatformInfoManager::Instance().platform_info_map_["Ascend5162"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);

    EXPECT_TRUE(ops::IsArch5162());
    EXPECT_FALSE(ops::GetC04EnableFlag(nullptr));

    // Constructor takes arch5162 branch and selects the dedicated spec list
    ops::Conv2dV2CheckHelper helper(false);
    const auto specs = helper.GetDtFmtSpecList();
    EXPECT_FALSE(specs.empty());

    AscendString result;
    EXPECT_EQ(ops::Conv2dV2OpSelectFormat(nullptr, result), GRAPH_SUCCESS);
    ASSERT_NE(result.GetString(), nullptr);
    EXPECT_FALSE(std::string(result.GetString()).empty());
}

// 覆盖 GE 通过基类指针释放 Conv2dToConv2dV2FusionPass 的路径：触发插件 TU 中该类的删除析构/虚析构
// （conv2d_to_conv2dv2_fusion_pass.h:33 类声明行上的隐式特殊成员归因）。
TEST(Conv2dToConv2dV2FusionPassCover, DeleteThroughBaseVirtualDestructor)
{
    ge::fusion::FusionBasePass* pass = new Ops::NN::Conv::Conv2dToConv2dV2FusionPass();
    ASSERT_NE(pass, nullptr);
    delete pass;
}

// 通过 GE 融合 pass 注册表取回已注册的 Conv2dToConv2dV2FusionPass，并调用其注册工厂创建/释放 pass：
// 触发插件 TU 中 register_pass 工厂 lambda 与类的隐式构造/析构（conv2d_to_conv2dv2_fusion_pass.h:33）。
TEST(Conv2dToConv2dV2FusionPassCover, CreateRegisteredPassThroughPassRegistry)
{
    auto& registry = ge::fusion::PassRegistry::GetInstance();
    ge::fusion::CreateFusionPassFn createFn = nullptr;
    const uint32_t maxStage = static_cast<uint32_t>(ge::CustomPassStage::kCompatibleInherited);
    for (uint32_t stage = 0; stage <= maxStage && createFn == nullptr; ++stage) {
        auto regData = registry.GetFusionPassRegDataByStage(static_cast<ge::CustomPassStage>(stage));
        for (auto& data : regData) {
            if (data.GetPassName() == ge::AscendString("Conv2dToConv2dV2FusionPass")) {
                createFn = data.GetCreatePassFn();
                break;
            }
        }
    }
    ASSERT_NE(createFn, nullptr);
    ge::fusion::FusionBasePass* pass = createFn();
    ASSERT_NE(pass, nullptr);
    delete pass;
}

} // namespace
