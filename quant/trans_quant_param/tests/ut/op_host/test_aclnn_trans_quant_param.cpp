/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_trans_quant_param.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "base/err_mgr.h"

using namespace std;

namespace {
void CheckOffsetEncoding(const std::vector<float>& offsets, const std::vector<int32_t>& expectedOffsets)
{
    ASSERT_EQ(offsets.size(), expectedOffsets.size());
    const std::vector<float> scales(offsets.size(), 0.1F);
    uint64_t* output = nullptr;
    uint64_t outputSize = 0;
    ASSERT_EQ(aclnnTransQuantParam(scales.data(), scales.size(), offsets.data(), offsets.size(), &output, &outputSize),
              ACLNN_SUCCESS);
    std::unique_ptr<uint64_t, decltype(&free)> outputHolder(output, &free);
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(outputSize, offsets.size() == 1 ? 1 : (offsets.size() + 15) / 16 * 16);
    for (size_t i = 0; i < offsets.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "index=" << i << ", offset=" << offsets[i]);
        const auto offsetBits = (static_cast<uint64_t>(expectedOffsets[i]) & 0x1FFULL) << 37;
        // Preserve all 32 scale bits, including the low 13 bits, and the signed-output flag.
        EXPECT_EQ(output[i], 0x40003DCCCCCDULL | offsetBits);
    }
    for (size_t i = offsets.size(); i < outputSize; ++i) {
        EXPECT_EQ(output[i], 0ULL);
    }
}
} // namespace

class TransQuantParamOffset : public testing::TestWithParam<NpuArch> {};

TEST_P(TransQuantParamOffset, PreservesLegacyRoundingAndPacking)
{
    op::NpuArchManager archManager(GetParam());
    const std::vector<float> offsets = {0.0F,
                                        -0.0F,
                                        std::numeric_limits<float>::denorm_min(),
                                        -std::numeric_limits<float>::denorm_min(),
                                        std::nextafter(0.5F, 0.0F),
                                        0.5F,
                                        std::nextafter(-0.5F, 0.0F),
                                        -0.5F,
                                        1.5F,
                                        2.5F,
                                        -1.5F,
                                        -2.5F,
                                        254.5F,
                                        255.0F,
                                        255.5F,
                                        256.0F,
                                        -255.5F,
                                        -256.0F,
                                        -256.5F,
                                        -257.0F,
                                        2147483520.0F,
                                        -2147483648.0F};
    const std::vector<int32_t> expectedOffsets = {0,  0,   0,   0,   0,   1,    0,    -1,   2,    3,   -2,
                                                  -3, 255, 255, 255, 255, -256, -256, -256, -256, 255, -256};
    CheckOffsetEncoding(offsets, expectedOffsets);
}

INSTANTIATE_TEST_SUITE_P(SupportedArchitectures, TransQuantParamOffset,
                         testing::Values(NpuArch::DAV_2201, NpuArch::DAV_3510, NpuArch::DAV_5102, NpuArch::DAV_5162,
                                         NpuArch::DAV_9201, NpuArch::DAV_9202, NpuArch::DAV_RESV));

TEST(TransQuantParamOffsetRegbase, SaturatesLargeFiniteOffsetsBeforeIntegerConversion)
{
    const std::vector<float> offsets = {2147483520.0F,
                                        2147483648.0F,
                                        std::nextafter(2147483648.0F, std::numeric_limits<float>::max()),
                                        1.0e10F,
                                        std::numeric_limits<float>::max(),
                                        -2147483648.0F,
                                        std::nextafter(-2147483648.0F, std::numeric_limits<float>::lowest()),
                                        -1.0e10F,
                                        std::numeric_limits<float>::lowest()};
    const std::vector<int32_t> expectedOffsets = {255, 255, 255, 255, 255, -256, -256, -256, -256};
    for (const auto arch :
         {NpuArch::DAV_3510, NpuArch::DAV_5102, NpuArch::DAV_5162, NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        SCOPED_TRACE(static_cast<int>(arch));
        op::NpuArchManager archManager(arch);
        CheckOffsetEncoding(offsets, expectedOffsets);
    }
}

TEST(TransQuantParamOutputSize, RejectsUnrepresentableAlignedSize)
{
    constexpr uint64_t maxElements = std::numeric_limits<size_t>::max() / sizeof(uint64_t);
    constexpr uint64_t maxAlignedSize = maxElements / 16 * 16;
    const std::array<uint64_t, 4> sizes = {maxAlignedSize + 1, maxElements, maxElements + 1,
                                           std::numeric_limits<uint64_t>::max()};
    float input = 1.0F;
    for (auto size : sizes) {
        SCOPED_TRACE(size);
        uint64_t* output = nullptr;
        uint64_t outputSize = 0;
        EXPECT_EQ(aclnnTransQuantParam(&input, size, nullptr, 0, &output, &outputSize), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(output, nullptr);
        EXPECT_EQ(aclnnTransQuantParam(&input, 1, &input, size, &output, &outputSize), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(output, nullptr);
    }
}

TEST(TransQuantParamOutputSize, PreservesAlignmentAndZeroPadding)
{
    const std::array<uint64_t, 6> sizes = {1, 2, 15, 16, 17, 33};
    std::array<float, 33> scale;
    scale.fill(1.0F);
    for (auto size : sizes) {
        SCOPED_TRACE(size);
        uint64_t* output = nullptr;
        uint64_t outputSize = 0;
        ASSERT_EQ(aclnnTransQuantParam(scale.data(), size, nullptr, 0, &output, &outputSize), ACLNN_SUCCESS);
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(outputSize, size == 1 ? 1 : ((size + 15) / 16) * 16);
        for (uint64_t i = 0; i < outputSize; ++i) {
            EXPECT_EQ(output[i], i < size ? (0x3F800000ULL | (1ULL << 46)) : 0ULL);
        }
        free(output);
    }
}

class l2_trans_quant_param_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_trans_quant_param_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_trans_quant_param_test TearDown" << endl; }
};

// ErrorManager raw message helpers (replaces weak-symbol capture)
static std::vector<std::string> g_ezCodes;
static bool g_ezCodesLoaded = false;

static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    g_ezCodes.clear();
    g_ezCodesLoaded = false;
}

static void LoadEZCodes()
{
    if (g_ezCodesLoaded) {
        return;
    }
    g_ezCodes.clear();
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& e : errors) {
        g_ezCodes.push_back(e.error_id == nullptr ? std::string() : std::string(e.error_id.get()));
    }
    g_ezCodesLoaded = true;
}

static bool HasEZCode(const std::string& code)
{
    LoadEZCodes();
    for (const auto& id : g_ezCodes) {
        if (id == code) {
            return true;
        }
    }
    return false;
}

static int GetEZCodeCount()
{
    LoadEZCodes();
    return static_cast<int>(g_ezCodes.size());
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_normal_input1)
{
    float scaleArray[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    uint64_t scaleSize = 5;
    float* offsetArray = nullptr;
    uint64_t offsetSize = 0;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(resultSize, 16);
    uint64_t golden[16] = {70369810369741,
                           70369818758349,
                           70369823372083,
                           70369827146957,
                           70369829453824,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0,
                           0};
    for (auto i = 0; i < resultSize; ++i) {
        EXPECT_EQ(result[i], golden[i]);
    }
    free(result);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_normal_input2)
{
    float scaleArray[3] = {1.0, 1.0, 1.0};
    uint64_t scaleSize = 3;
    float offsetArray[3] = {1.0, 2.0, 3.0};
    uint64_t offsetSize = 3;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(resultSize, 16);
    uint64_t golden[16] = {70507248484352, 70644687437824, 70782126391296, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (auto i = 0; i < resultSize; ++i) {
        EXPECT_EQ(result[i], golden[i]);
    }
    free(result);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_normal_input3)
{
    float scaleArray[1] = {1.1};
    uint64_t scaleSize = 1;
    float offsetArray[1] = {0.0};
    uint64_t offsetSize = 1;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(resultSize, 1);
    uint64_t golden[1] = {70369810369741};
    for (auto i = 0; i < resultSize; ++i) {
        EXPECT_EQ(result[i], golden[i]);
    }
    free(result);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_abnormal_input_scaleSize)
{
    float scaleArray[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    uint64_t scaleSize = 0;
    float* offsetArray = nullptr;
    uint64_t offsetSize = 0;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_abnormal_input_offsetSize)
{
    float* scaleArray = nullptr;
    uint64_t scaleSize = 0;
    float offsetArray[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    uint64_t offsetSize = 0;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_abnormal_input_Size)
{
    float* scaleArray = nullptr;
    uint64_t scaleSize = 0;
    float* offsetArray = nullptr;
    uint64_t offsetSize = 0;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    // scaleArray空指针返回161001, 与EZ1011空指针上报语义一致(不再被外层覆盖为161002)
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_abnormal_input_scaleSize_with_nullptr)
{
    float* scaleArray = nullptr;
    uint64_t scaleSize = 5;
    float offsetArray[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    uint64_t offsetSize = 0;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_quant_param_test, ascend910B2_test_abnormal_input_offsetSize_with_nullptr)
{
    float scaleArray[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    uint64_t scaleSize = 0;
    float* offsetArray = nullptr;
    uint64_t offsetSize = 5;
    uint64_t* result = nullptr;
    uint64_t resultSize = 0;
    aclnnStatus aclRet = aclnnTransQuantParam(scaleArray, scaleSize, offsetArray, offsetSize, &result, &resultSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// namespace error_message

// After each test, verify no EZ9999 internal code was captured
class Tqp1NoEz9999Check : public testing::EmptyTestEventListener {
public:
    void OnTestStart(const testing::TestInfo& test_info) override
    {
        InitErrMgr();
        (void)error_message::GetErrMgrErrorMessage(); // 清除上一用例残留捕获, 避免多算子联合UT下跨套件级联误判
    }
    void OnTestEnd(const testing::TestInfo& test_info) override
    {
        // 只守护本文件的测试套件, 框架层或其他算子用例的EZ9999不跨套件追责
        static const char* const guardedSuites[] = {"l2_trans_quant_param_test"};
        bool guarded = false;
        for (const char* s : guardedSuites) {
            if (std::string(test_info.test_suite_name()) == s) {
                guarded = true;
                break;
            }
        }
        if (!guarded) {
            return;
        }
        if (HasEZCode("EZ9999")) {
            ADD_FAILURE() << "EZ9999 captured during test [" << test_info.name() << "] in " << test_info.file();
        }
    }
};
static const auto _inst_tqp1 = []() {
    testing::UnitTest::GetInstance()->listeners().Append(new Tqp1NoEz9999Check());
    return 0;
}();
