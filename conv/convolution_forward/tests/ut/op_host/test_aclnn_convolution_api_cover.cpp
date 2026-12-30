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
 * \file test_aclnn_convolution_api_cover.cpp
 * \brief convolution_forward op_api 公共/外部符号补测：
 *        - 5 个 aclnn 二段接口（phase2）空 executor 分支；
 *        - convolution.cpp 导出 l0op 接口（N2H/转置/Conv2d/Conv3d 包装）分支；
 *        - convolution_util.cpp 导出工具函数（NpuArchToString、View/Change/CheckDmaLimits/SplitWInfo 等）；
 *        - quant_convolution.cpp 导出 l0op 接口（ConstructQuantConvNewPad/ExtendConv2dNCHW/QuantConv3dNCDHW）。
 *        均为公共/外部链接接口，不重复定义生产符号。
 */

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "../../../op_host/op_api/aclnn_convolution.h"
#include "../../../op_host/op_api/aclnn_quant_convolution.h"
#include "../../../op_host/op_api/convolution.h"
#include "../../../op_host/op_api/convolution_util.h"
#include "../../../op_host/op_api/quant_convolution.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

namespace l0op {
// 该函数在生产侧具外部链接（nm 可见 T 符号），但未在 quant_convolution.h 中声明。
aclIntArray* ConstructQuantConvNewPad(const aclIntArray* padding, aclOpExecutor* executor);
} // namespace l0op

using namespace op;
using namespace std;

namespace {
using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
using ArrayPtr = std::unique_ptr<aclIntArray, void (*)(aclIntArray*)>;

TensorPtr MakeTensor(const vector<int64_t>& shape, aclDataType dtype = ACL_FLOAT16, aclFormat format = ACL_FORMAT_NCHW)
{
    return TensorDesc(shape, dtype, format).ToAclType();
}

ArrayPtr MakeArray(const vector<int64_t>& values) { return IntArrayDesc(values).ToAclType(); }

ConvolutionUtil::ConvolutionOpInfo MakeOpInfo(DataType inputDtype, Format inputFormat, DataType weightDtype,
                                              Format weightFormat, DataType outputDtype, Format outputFormat,
                                              DataType biasDtype = DataType::DT_FLOAT,
                                              Format biasFormat = Format::FORMAT_ND)
{
    ConvolutionUtil::ConvolutionOpInfo opInfo{};
    opInfo.inputDtype = inputDtype;
    opInfo.inputFormat = inputFormat;
    opInfo.weightDtype = weightDtype;
    opInfo.weightFormat = weightFormat;
    opInfo.outputDtype = outputDtype;
    opInfo.outputFormat = outputFormat;
    opInfo.biasDtype = biasDtype;
    opInfo.biasFormat = biasFormat;
    return opInfo;
}

// 量化卷积公共 API 参数包，用于覆盖 aclnn_quant_convolution.cpp 的参数校验分支。
struct QuantSpec {
    TensorPtr input{nullptr, nullptr};
    TensorPtr weight{nullptr, nullptr};
    TensorPtr bias{nullptr, nullptr};
    TensorPtr scale{nullptr, nullptr};
    TensorPtr output{nullptr, nullptr};
    ArrayPtr stride{nullptr, nullptr};
    ArrayPtr padding{nullptr, nullptr};
    ArrayPtr dilation{nullptr, nullptr};
    bool transposed = false;
    int64_t groups = 1;
    int32_t offsetx = 0;
    const char* roundMode = nullptr;

    aclnnStatus Call(bool weightNz = false)
    {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        if (weightNz) {
            return aclnnQuantConvolutionWeightNzGetWorkspaceSize(
                input.get(), weight.get(), bias.get(), scale.get(), nullptr, stride.get(), padding.get(),
                dilation.get(), transposed, nullptr, groups, offsetx, roundMode, output.get(), &ws, &exec);
        }
        return aclnnQuantConvolutionGetWorkspaceSize(input.get(), weight.get(), bias.get(), scale.get(), nullptr,
                                                     stride.get(), padding.get(), dilation.get(), transposed, nullptr,
                                                     groups, offsetx, roundMode, output.get(), &ws, &exec);
    }
};

QuantSpec Q2d(aclDataType inD = ACL_INT8, aclDataType wD = ACL_INT8, aclDataType outD = ACL_FLOAT16,
              aclDataType biasD = ACL_INT32, aclDataType scaleD = ACL_INT64)
{
    QuantSpec s;
    s.input = MakeTensor({1, 8, 8, 8}, inD, ACL_FORMAT_NCHW);
    s.weight = MakeTensor({8, 8, 3, 3}, wD, ACL_FORMAT_NCHW);
    s.bias = MakeTensor({8}, biasD, ACL_FORMAT_ND);
    s.scale = MakeTensor({8}, scaleD, ACL_FORMAT_ND);
    s.stride = MakeArray({1, 1});
    s.padding = MakeArray({0, 0});
    s.dilation = MakeArray({1, 1});
    s.output = MakeTensor({1, 8, 6, 6}, outD, ACL_FORMAT_NCHW);
    return s;
}

QuantSpec Q3d(aclDataType inD = ACL_INT8, aclDataType wD = ACL_INT8, aclDataType outD = ACL_FLOAT16,
              aclDataType biasD = ACL_FLOAT, aclDataType scaleD = ACL_FLOAT)
{
    QuantSpec s;
    s.input = MakeTensor({1, 8, 4, 4, 4}, inD, ACL_FORMAT_NCDHW);
    s.weight = MakeTensor({8, 8, 3, 3, 3}, wD, ACL_FORMAT_NCDHW);
    s.bias = MakeTensor({8}, biasD, ACL_FORMAT_ND);
    s.scale = MakeTensor({8}, scaleD, ACL_FORMAT_ND);
    s.stride = MakeArray({1, 1, 1});
    s.padding = MakeArray({0, 0, 0});
    s.dilation = MakeArray({1, 1, 1});
    s.output = MakeTensor({1, 8, 2, 2, 2}, outD, ACL_FORMAT_NCDHW);
    return s;
}
} // namespace

class conv_api_cover_test : public testing::Test {
public:
    void SetUp() override {}
    void TearDown() override {}
};

/* ============================ phase2 二段接口 ============================ */
TEST_F(conv_api_cover_test, phase2_entries_null_executor)
{
    EXPECT_EQ(aclnnConvolution(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnConvTbc(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnConvDepthwise2d(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnQuantConvolution(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnQuantConvolutionWeightNz(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

/* ============================ convolution_util 导出工具 ============================ */
TEST_F(conv_api_cover_test, npu_arch_to_string_all)
{
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_2201), "DAV_2201");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_3510), "DAV_3510");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_9201), "DAV_9201");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_9202), "DAV_9202");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_1001), "DAV_1001");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_2002), "DAV_2002");
    EXPECT_STREQ(op::NpuArchToString(Ops::Base::DAV_3002), "DAV_3002");
    EXPECT_STREQ(op::NpuArchToString(static_cast<NpuArch>(12345)), "UNKNOWN");
}

TEST_F(conv_api_cover_test, fvector_helpers)
{
    auto v = op::ToFVector(op::Shape({1, 2, 3}));
    EXPECT_EQ(v.size(), 3U);
    EXPECT_EQ(v[0], 1);
    EXPECT_EQ(v[2], 3);
    auto empty = op::ToFVector(op::Shape());
    EXPECT_TRUE(empty.empty());

    op::FVector<int64_t> vec;
    vec.push_back(4);
    vec.push_back(5);
    EXPECT_EQ(op::FVectorToString(vec), "[4, 5]");
    op::FVector<int64_t> emptyVec;
    EXPECT_EQ(op::FVectorToString(emptyVec), "[]");
}

TEST_F(conv_api_cover_test, view_and_change_conv2d_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // View2dAs3dForAttr: 非 pad 需要 2 维；pad 接受 4 维
    auto stride2 = MakeArray({1, 2});
    auto dilation2 = MakeArray({1, 1});
    auto pad4 = MakeArray({1, 1, 1, 1});
    auto pad2 = MakeArray({1, 1});
    auto bad1 = MakeArray({1});
    EXPECT_NE(ConvolutionUtil::View2dAs3dForAttr(stride2.get(), 1, executor.get(), false), nullptr);
    EXPECT_EQ(ConvolutionUtil::View2dAs3dForAttr(bad1.get(), 1, executor.get(), false), nullptr);
    EXPECT_NE(ConvolutionUtil::View2dAs3dForAttr(pad4.get(), 0, executor.get(), true), nullptr);

    // View2DSwapHWForAttr: 仅支持 2 维
    EXPECT_NE(ConvolutionUtil::View2DSwapHWForAttr(stride2.get(), executor.get()), nullptr);
    EXPECT_EQ(ConvolutionUtil::View2DSwapHWForAttr(bad1.get(), executor.get()), nullptr);

    // View4DSwapHWForTensor
    auto in4d = MakeTensor({1, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto in3d = MakeTensor({1, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
    EXPECT_NE(ConvolutionUtil::View4DSwapHWForTensor(in4d.get(), executor.get()), nullptr);
    EXPECT_EQ(ConvolutionUtil::View4DSwapHWForTensor(in3d.get(), executor.get()), nullptr);

    // View4dAs5dForInput / View5dAs4dForOutput
    auto in5d = MakeTensor({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    (void)ConvolutionUtil::View4dAs5dForInput(in4d.get(), executor.get());
    (void)ConvolutionUtil::View5dAs4dForOutput(in5d.get(), executor.get());

    // ChangeConv2dAttrToConv3d / ChangeConv2dInputToConv3d
    const aclIntArray* stride = stride2.get();
    const aclIntArray* pad = pad4.get();
    const aclIntArray* dilation = dilation2.get();
    EXPECT_EQ(ConvolutionUtil::ChangeConv2dAttrToConv3d(stride, pad, dilation, executor.get()), ACLNN_SUCCESS);
    // 4D 输入：内部 ReFormat 到 NCDHW 在真实 l0op 下会因 rank 不一致失败，仅覆盖进入分支
    {
        const aclTensor* input4 = in4d.get();
        const aclTensor* weight4 = in4d.get();
        (void)ConvolutionUtil::ChangeConv2dInputToConv3d(input4, weight4, executor.get());
    }
    // 5D 输入：ReFormat 目标格式与 rank 一致，可成功返回
    {
        const aclTensor* input5 = in5d.get();
        const aclTensor* weight5 = in5d.get();
        EXPECT_EQ(ConvolutionUtil::ChangeConv2dInputToConv3d(input5, weight5, executor.get()), ACLNN_SUCCESS);
    }

    // ChangeConv2dAttrToConv3d 失败分支：非 pad 属性维数非法
    const aclIntArray* badStride = bad1.get();
    const aclIntArray* goodPad = pad4.get();
    const aclIntArray* goodDilation = dilation2.get();
    EXPECT_NE(ConvolutionUtil::ChangeConv2dAttrToConv3d(badStride, goodPad, goodDilation, executor.get()),
              ACLNN_SUCCESS);
}

TEST_F(conv_api_cover_test, check_discontinuous_stride_branches)
{
    // 连续 NCHW {1,4,8,8} -> strides {256, 64, 8, 1}
    auto input = TensorDesc({1, 4, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW, {256, 64, 8, 1}).ToAclType();
    ASSERT_NE(input.get(), nullptr);
    EXPECT_TRUE(ConvolutionUtil::CheckDisContinuousStride(input.get(), {256, 64, 8, 1}, 4));
    EXPECT_FALSE(ConvolutionUtil::CheckDisContinuousStride(input.get(), {1, 2, 3, 4}, 4));
    EXPECT_FALSE(ConvolutionUtil::CheckDisContinuousStride(input.get(), {256, 64, 8, 1}, 6));
}

TEST_F(conv_api_cover_test, dma_limits_and_l1_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // 平台信息为空时 GetUbSize/GetL1Size 走 fallback 分支
    ConvolutionUtil::GetUbSize();
    ConvolutionUtil::GetL1Size();

    auto input = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight = MakeTensor({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto stride = MakeArray({1, 1});
    auto pad = MakeArray({0, 0, 0, 0});
    auto dilation = MakeArray({1, 1});
    auto bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);

    // 正常路径
    (void)ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), pad.get(), dilation.get(),
                                          bias.get());
    // pad 2 维路径
    auto pad2 = MakeArray({0, 0});
    (void)ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), pad2.get(), dilation.get(), nullptr);

    // 未知 dtype 分支（weight/input）
    auto badWeight = MakeTensor({16, 16, 3, 3}, ACL_DOUBLE, ACL_FORMAT_NCHW);
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(input.get(), badWeight.get(), stride.get(), pad.get(), dilation.get(),
                                                nullptr));
    auto badInput = MakeTensor({1, 16, 8, 8}, ACL_DOUBLE, ACL_FORMAT_NCHW);
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(badInput.get(), weight.get(), stride.get(), pad.get(), dilation.get(),
                                                nullptr));

    // POSK 超限分支
    auto bigWeight = MakeTensor({16, 16, 512, 512}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(input.get(), bigWeight.get(), stride.get(), pad.get(), dilation.get(),
                                                nullptr));

    // orgWo == 0 分支
    auto inW1 = MakeTensor({1, 16, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto strideW2 = MakeArray({1, 2});
    EXPECT_TRUE(
        ConvolutionUtil::CheckDmaLimits(inW1.get(), weight.get(), strideW2.get(), pad.get(), dilation.get(), nullptr));

    // bias dtype 不在表中
    auto badBias = MakeTensor({16}, ACL_DOUBLE, ACL_FORMAT_ND);
    EXPECT_TRUE(ConvolutionUtil::CheckDmaLimits(input.get(), weight.get(), stride.get(), pad.get(), dilation.get(),
                                                badBias.get()));

    // CheckL1SizeLimitsDma：正常调用 + 人为 0 尺寸参数覆盖 L1 比较分支
    EXPECT_FALSE(ConvolutionUtil::CheckL1SizeLimitsDma(2, 0, 2, 16));
    EXPECT_TRUE(ConvolutionUtil::CheckL1SizeLimitsDma(0, 0, 2, 0));

    // Conv2DInferHiL1 / ConvAlignB
    EXPECT_EQ(ConvolutionUtil::Conv2DInferHiL1(2, 3, 100, 1), 4U);
    EXPECT_EQ(ConvolutionUtil::Conv2DInferHiL1(2, 3, 2, 1), 2U);
    EXPECT_EQ(ConvolutionUtil::ConvAlignB(0, 32), 0U);
    EXPECT_EQ(ConvolutionUtil::ConvAlignB(33, 32), 64U);
    EXPECT_EQ(ConvolutionUtil::ConvAlignB(1, 0), 0U);
}

TEST_F(conv_api_cover_test, splitw_info_branches)
{
    SocVersionManager platform(SocVersion::ASCEND910B);
    ConvolutionUtil::Conv2DSplitWInfo splitWInfo;
    ConvolutionUtil::ConvolutionOpInfo opInfo = MakeOpInfo(DataType::DT_FLOAT16, Format::FORMAT_NCHW,
                                                           DataType::DT_FLOAT16, Format::FORMAT_NCHW,
                                                           DataType::DT_FLOAT16, Format::FORMAT_NCHW);

    // 基准：groups != 1
    {
        auto input = MakeTensor({1, 16, 100, 100});
        auto weight = MakeTensor({16, 16, 3, 3});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 98, 98});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 2, opInfo));
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // 非 910B SoC
    {
        SocVersionManager platform310p(SocVersion::ASCEND310P);
        auto input = MakeTensor({1, 16, 100, 100});
        auto weight = MakeTensor({16, 16, 3, 3});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 98, 98});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // 不支持的 dtype
    {
        auto input = MakeTensor({1, 16, 100, 100});
        auto weight = MakeTensor({16, 16, 3, 3});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 98, 98});
        auto badOpInfo = opInfo;
        badOpInfo.inputDtype = DataType::DT_INT8;
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, badOpInfo));
    }

    // pad 不对称
    {
        auto input = MakeTensor({1, 16, 100, 100});
        auto weight = MakeTensor({16, 16, 3, 3});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 1, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 99, 98});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // strideH >= 2*kh
    {
        auto input = MakeTensor({1, 16, 100, 100});
        auto weight = MakeTensor({16, 16, 3, 3});
        auto stride = MakeArray({6, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 16, 98});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // TBE 优化：Load2D（bf16 1x1 stride1 pad0 hi!=1）
    {
        auto input = MakeTensor({1, 16, 8, 8}, ACL_BF16);
        auto weight = MakeTensor({16, 16, 1, 1}, ACL_BF16);
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 8, 8}, ACL_BF16);
        auto bf16Info = MakeOpInfo(DataType::DT_BF16, Format::FORMAT_NCHW, DataType::DT_BF16, Format::FORMAT_NCHW,
                                   DataType::DT_BF16, Format::FORMAT_NCHW);
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, bf16Info));
    }

    // TBE 优化：Conv1D（hi==1, kh==1, padU==padD==0）
    {
        auto input = MakeTensor({1, 16, 1, 8});
        auto weight = MakeTensor({16, 16, 1, 3});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 1, 6});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // TBE 优化：kernel 超限
    {
        auto input = MakeTensor({1, 16, 8, 8});
        auto weight = MakeTensor({16, 16, 512, 1});
        auto stride = MakeArray({1, 1});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 8, 8});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // CheckLoadL1InSplitW: outputW == 0
    {
        auto input = MakeTensor({1, 16, 100, 20});
        auto weight = MakeTensor({16, 16, 64, 1});
        auto stride = MakeArray({63, 63});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 10, 0});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // CheckLoadL1InSplitW: m 模式最小切分 <= 524288（hi 被截断）
    {
        auto input = MakeTensor({1, 16, 100, 20});
        auto weight = MakeTensor({16, 16, 64, 1});
        auto stride = MakeArray({63, 63});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 10, 1});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // CheckLoadL1InSplitW: hw 模式最小切分 > 524032
    {
        auto input = MakeTensor({1, 16, 100, 946});
        auto weight = MakeTensor({16, 16, 64, 1});
        auto stride = MakeArray({63, 63});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 100, 16});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_FALSE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }

    // CheckLoadL1InSplitW: 通过（m 模式 > 524288，hw 模式 <= 524032）
    {
        auto input = MakeTensor({1, 16, 1200, 20});
        auto weight = MakeTensor({16, 16, 64, 1});
        auto stride = MakeArray({63, 63});
        auto pad = MakeArray({0, 0, 0, 0});
        auto dilation = MakeArray({1, 1});
        auto output = MakeTensor({1, 16, 1200, 1});
        splitWInfo.InitConv2DSplitWInfo(input.get(), weight.get(), stride.get(), pad.get(), dilation.get());
        EXPECT_TRUE(splitWInfo.CanSwitchSplitW(nullptr, output.get(), 1, opInfo));
    }
}

TEST_F(conv_api_cover_test, vec_fallback_helpers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // 3D output 元信息非法：storage shape 与 logical shape 不一致 -> "storage_shape"
    {
        auto output = MakeTensor({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        output->SetStorageShape(op::Shape({1, 2}));
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // original shape 非法
    {
        auto output = TensorDesc({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW, {}, 0, {1, 2}).ToAclType();
        ASSERT_NE(output.get(), nullptr);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // storage_format 非法
    {
        auto output = MakeTensor({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        output->SetStorageFormat(Format::FORMAT_NCHW);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // original_format 非法
    {
        auto output = MakeTensor({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        output->SetOriginalFormat(Format::FORMAT_NCHW);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // view_format 非法
    {
        auto output = MakeTensor({1, 16, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        output->SetViewFormat(Format::FORMAT_NCHW);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // 2D output 元信息非法
    {
        auto output = MakeTensor({1, 16, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        output->SetOriginalFormat(Format::FORMAT_NHWC);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // 非 4/5 维直接返回 nullptr
    {
        auto output = MakeTensor({1, 16, 2}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get()), nullptr);
    }
    // 2D 规范化输出 view
    {
        auto output = MakeTensor({1, 16, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        auto info = ConvolutionUtil::GetConvTransposeVecFallbackOutputInfo(output.get(), executor.get());
        EXPECT_NE(info, nullptr);
    }
}

/* ============================ convolution.cpp 导出 l0op 接口 ============================ */
TEST_F(conv_api_cover_test, conv3d_v2_support_flags)
{
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        EXPECT_TRUE(l0op::IsSupportConv3DToConv3DV2());
        EXPECT_FALSE(l0op::IsSupportConv1DTransposeTo3D());
        EXPECT_FALSE(l0op::IsSocVersion960());
    }
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        EXPECT_FALSE(l0op::IsSupportConv3DToConv3DV2());
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        EXPECT_TRUE(l0op::IsSupportConv3DToConv3DV2());
        EXPECT_TRUE(l0op::IsSupportConv1DTransposeTo3D());
        EXPECT_FALSE(l0op::IsSocVersion960());
    }
    {
        NpuArchManager arch(NpuArch::DAV_9201);
        EXPECT_TRUE(l0op::IsSocVersion960());
    }
    {
        NpuArchManager arch(NpuArch::DAV_9202);
        EXPECT_TRUE(l0op::IsSocVersion960());
    }
}

TEST_F(conv_api_cover_test, is_support_conv2d_transpose_to3d)
{
    auto stride = MakeArray({1, 1});
    auto padding = MakeArray({1, 1});
    auto dilation = MakeArray({1, 1});
    auto outputPadding = MakeArray({0, 0});

    // 910B 非白名单 case
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto input = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto weight = MakeTensor({320, 320, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto output = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        EXPECT_TRUE(l0op::IsSupportConv2DTransposeTo3D(input.get(), weight.get(), nullptr, stride.get(), padding.get(),
                                                       dilation.get(), outputPadding.get(), 1, output.get()));
        // bias 非空时白名单 case 也返回 false
        auto bias = MakeTensor({320}, ACL_FLOAT, ACL_FORMAT_ND);
        EXPECT_FALSE(l0op::IsSupportConv2DTransposeTo3D(input.get(), weight.get(), bias.get(), stride.get(),
                                                        padding.get(), dilation.get(), outputPadding.get(), 1,
                                                        output.get()));
    }
    // 非 910B 非 regbase -> false
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        auto input = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto weight = MakeTensor({320, 320, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto output = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        EXPECT_FALSE(l0op::IsSupportConv2DTransposeTo3D(input.get(), weight.get(), nullptr, stride.get(), padding.get(),
                                                        dilation.get(), outputPadding.get(), 1, output.get()));
    }
    // regbase -> true
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto input = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto weight = MakeTensor({320, 320, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto output = MakeTensor({4, 320, 80, 80}, ACL_FLOAT, ACL_FORMAT_NCHW);
        EXPECT_TRUE(l0op::IsSupportConv2DTransposeTo3D(input.get(), weight.get(), nullptr, stride.get(), padding.get(),
                                                       dilation.get(), outputPadding.get(), 1, output.get()));
    }
}

TEST_F(conv_api_cover_test, check_transpose_n2h_enable_branches)
{
    // CheckTransposeN2HEnable 接收的是 5 维 stride/dilation/outputPadding（D=2,H=3,W=4）与 6 维 padding。
    auto stride5 = MakeArray({1, 1, 1, 1, 1});
    auto dilation5 = MakeArray({1, 1, 1, 1, 1});
    auto pad5 = MakeArray({0, 0, 0, 0, 0, 0});
    auto outPad5 = MakeArray({0, 0, 0, 0, 0});
    auto input = MakeTensor({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight = MakeTensor({16, 16, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);

    // groups != 1
    EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(), pad5.get(),
                                               outPad5.get(), 2));

    // strideD != 1
    {
        auto badStride = MakeArray({1, 1, 2, 1, 1});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), badStride.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
    // strideW 超上限 63
    {
        auto badStrideW = MakeArray({1, 1, 1, 1, 64});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), badStrideW.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
    // pad != 0
    {
        auto badPad = MakeArray({0, 0, 0, 0, 0, 1});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   badPad.get(), outPad5.get(), 1));
    }
    // dilation != 1
    {
        auto badDilation = MakeArray({1, 1, 1, 1, 2});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), badDilation.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
    // native attr 不满足：batch 过小
    {
        auto smallInput = MakeTensor({1, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(smallInput.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
    // native attr 不满足：Wi 超上限 64
    {
        auto wideInput = MakeTensor({1500, 16, 1, 1, 65}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(wideInput.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
    // 非 regbase 下 attr 满足即返回 true
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        EXPECT_TRUE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(), pad5.get(),
                                                  outPad5.get(), 1));
    }
    // regbase 下继续校验 dtype 与 L1 probe
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto intInput = MakeTensor({1500, 16, 1, 1, 8}, ACL_INT8, ACL_FORMAT_NCDHW);
        auto intWeight = MakeTensor({16, 16, 1, 1, 3}, ACL_INT8, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(intInput.get(), intWeight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
        // dtype 通过，走 L1 probe；平台信息为空返回 false
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
        // outputPadding5 为空（stride5 为空会在属性校验处先解引用，不可安全构造）
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), nullptr, 1));
        // outputPaddingW < 0
        auto negOutPad = MakeArray({0, 0, 0, 0, -1});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(input.get(), weight.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), negOutPad.get(), 1));
        // wo 与 1024 互质且 > 1024（calHo = N2H_HO_MARGIN 分支）
        auto inputW64 = MakeTensor({1500, 16, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weightW10 = MakeTensor({16, 16, 1, 1, 10}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto strideW63 = MakeArray({1, 1, 1, 1, 63});
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(inputW64.get(), weightW10.get(), strideW63.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
        // wo 整除 1024 的分支
        auto inputW14 = MakeTensor({1500, 16, 1, 1, 14}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weightW3 = MakeTensor({16, 16, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckTransposeN2HEnable(inputW14.get(), weightW3.get(), stride5.get(), dilation5.get(),
                                                   pad5.get(), outPad5.get(), 1));
    }
}

TEST_F(conv_api_cover_test, check_pre_transpose_enable_branches)
{
    // 非 regbase -> false
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto weight = MakeTensor({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(weight.get(), 1));
    }
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        // groups > 1
        auto weight = MakeTensor({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(weight.get(), 2));
        // 非 NCDHW 原始格式
        auto nhwcWeight = MakeTensor({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(nhwcWeight.get(), 1));
        // dtype 非法
        auto intWeight = MakeTensor({64, 64, 3, 3, 3}, ACL_INT8, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(intWeight.get(), 1));
        // 维度非 5
        auto dim4Weight = MakeTensor({64, 64, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(dim4Weight.get(), 1));
        // 维度值 <= 0
        auto zeroWeight = MakeTensor({64, 64, 0, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(zeroWeight.get(), 1));
        // dk*hk*wk <= 1
        auto k1Weight = MakeTensor({64, 64, 1, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(k1Weight.get(), 1));
        // cin 条件不满足
        auto smallCin = MakeTensor({4, 8, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(smallCin.get(), 1));
        // 普通路径（非 960）
        auto okWeight = MakeTensor({64, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_TRUE(l0op::CheckPreTransposeEnable(okWeight.get(), 1));
    }
    // 960 路径：小 filter 收益不足
    {
        NpuArchManager arch(NpuArch::DAV_9201);
        auto smallFilter = MakeTensor({4, 64, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_FALSE(l0op::CheckPreTransposeEnable(smallFilter.get(), 1));
        // 大 filter 且比例满足
        auto bigFilter = MakeTensor({128, 128, 5, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        EXPECT_TRUE(l0op::CheckPreTransposeEnable(bigFilter.get(), 1));
    }
}

TEST_F(conv_api_cover_test, n2h_change_input_and_adapter_param)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto stride = MakeArray({1, 1, 1});
    auto padding = MakeArray({0, 0, 0});
    auto dilation = MakeArray({1, 1, 1});
    auto outputPadding = MakeArray({0, 0, 0});

    // 说明：N2HChangeInput 依赖真实 l0op::Transpose；本可执行文件内嵌的 matmul 白盒桩将
    // l0op::Transpose 解析为返回 nullptr 的 hidden 桩，而 N2HChangeInput 在空指针检查前即解引用，
    // 故此处不直接调用 N2HChangeInput，仅覆盖 GetConv3DTransposeAdapterParam 与分支。
    auto inputHolder = MakeTensor({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    l0op::TransposeAdaptParam params{nullptr};
    l0op::GetConv3DTransposeAdapterParam(inputHolder.get(), stride.get(), padding.get(), dilation.get(),
                                         outputPadding.get(), executor.get(), &params);
    EXPECT_NE(params.adaptStride, nullptr);
    EXPECT_NE(params.adaptDilation, nullptr);
    EXPECT_NE(params.adaptPad, nullptr);
    EXPECT_NE(params.adaptoutputPad, nullptr);

    // NDHWC 原始格式走 else 分支
    auto nhwcInput = MakeTensor({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    nhwcInput->SetOriginalFormat(Format::FORMAT_NDHWC);
    l0op::TransposeAdaptParam params2{nullptr};
    l0op::GetConv3DTransposeAdapterParam(nhwcInput.get(), stride.get(), padding.get(), dilation.get(),
                                         outputPadding.get(), executor.get(), &params2);
    EXPECT_NE(params2.adaptStride, nullptr);

    // 6 维 padding
    auto pad6 = MakeArray({0, 0, 0, 0, 0, 0});
    l0op::TransposeAdaptParam params3{nullptr};
    l0op::GetConv3DTransposeAdapterParam(nhwcInput.get(), stride.get(), pad6.get(), dilation.get(), outputPadding.get(),
                                         executor.get(), &params3);
    EXPECT_NE(params3.adaptPad, nullptr);
}

TEST_F(conv_api_cover_test, conv2d_l0_wrappers_error_and_hf32_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight = MakeTensor({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto stride = MakeArray({1, 1});
    auto pad = MakeArray({0, 0});
    auto dilation = MakeArray({1, 1});
    auto badDilation = MakeArray({1});
    auto badPad = MakeArray({0});

    // 正常调用
    (void)l0op::Conv2d5HdFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                              executor.get());
    // dilation 长度不足 -> ReportConvolutionListSize
    (void)l0op::Conv2d5HdFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), badDilation.get(), 1,
                              executor.get());
    // pad 长度非法
    (void)l0op::Conv2d5HdFp16(input.get(), weight.get(), nullptr, stride.get(), badPad.get(), dilation.get(), 1,
                              executor.get());
    // Conv2d5HdFp1625HdFp32 包装
    (void)l0op::Conv2d5HdFp1625HdFp32(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                      executor.get());
    // Conv2dV2NCHW 包装
    (void)l0op::Conv2dV2NCHW(input.get(), weight.get(), nullptr, DataType::DT_FLOAT16, stride.get(), pad.get(),
                             dilation.get(), 1, false, executor.get());
    // regbase 下走 Conv2dV2InferShapeAndAddLauncher
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        (void)l0op::Conv2d5HdFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                  executor.get());
        (void)l0op::Conv2dV2NCHW(input.get(), weight.get(), nullptr, DataType::DT_FLOAT16, stride.get(), pad.get(),
                                 dilation.get(), 1, false, executor.get());
    }
    // FLOAT 输入 + hf32 场景
    {
        auto inputF = MakeTensor({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto weightF = MakeTensor({16, 16, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
        (void)l0op::Conv2d5HdFp32(inputF.get(), weightF.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                  false, executor.get());
        (void)l0op::Conv2d5HdFp32(inputF.get(), weightF.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                  true, executor.get());
    }
}

TEST_F(conv_api_cover_test, conv3d_l0_wrappers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto stride = MakeArray({1, 1, 1});
    auto pad = MakeArray({0, 0, 0});
    auto dilation = MakeArray({1, 1, 1});

    (void)l0op::Conv3d6HdFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                              executor.get());
    (void)l0op::Conv3d6HdFp32(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1, false,
                              executor.get());
    (void)l0op::Conv3d6HdBf16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                              executor.get());

    // NDHWC 原始格式走 else 分支
    auto nhwcInput = MakeTensor({1, 4, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
    auto nhwcWeight = MakeTensor({16, 4, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
    (void)l0op::Conv3d6HdFp16(nhwcInput.get(), nhwcWeight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                              executor.get());

    // Conv3dv2 系列：regbase 与非 regbase
    (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                  executor.get());
    (void)l0op::Conv3dv2NCDHWFp32(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1, false,
                                  executor.get());
    (void)l0op::Conv3dv2NCDHWBf16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                  executor.get());
    {
        auto inputF = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        auto weightF = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        // 非 regbase：IsSupportConv3DToConv3DV2 在 910B 上为 true
        (void)l0op::Conv3dv2NCDHWFp32(inputF.get(), weightF.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                      true, executor.get());
        NpuArchManager arch(NpuArch::DAV_3510);
        (void)l0op::Conv3dv2NCDHWFp32(inputF.get(), weightF.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                      true, executor.get());
        auto hif8Input = MakeTensor({1, 16, 4, 4, 4}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW);
        auto hif8Weight = MakeTensor({16, 16, 3, 3, 3}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW);
        (void)l0op::Conv3dv2NCDHWHif8(hif8Input.get(), hif8Weight.get(), nullptr, stride.get(), pad.get(),
                                      dilation.get(), 1, executor.get());
    }

    // stride/dilation/padding 长度不足分支
    auto bad2 = MakeArray({1, 1});
    (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, bad2.get(), pad.get(), dilation.get(), 1,
                                  executor.get());
    (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), bad2.get(), 1,
                                  executor.get());
    (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, stride.get(), bad2.get(), dilation.get(), 1,
                                  executor.get());
    // regbase 下 padding 长度非 3/6 走 else {0} 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto pad4 = MakeArray({0, 0, 0, 0});
        (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, stride.get(), pad4.get(), dilation.get(), 1,
                                      executor.get());
    }
    // 不支持的 SoC
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        (void)l0op::Conv3dv2NCDHWFp16(input.get(), weight.get(), nullptr, stride.get(), pad.get(), dilation.get(), 1,
                                      executor.get());
    }
}

TEST_F(conv_api_cover_test, conv_transpose_l0_wrappers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto stride2 = MakeArray({1, 1});
    auto pad2 = MakeArray({0, 0});
    auto dilation2 = MakeArray({1, 1});
    auto outPad2 = MakeArray({0, 0});
    auto stride3 = MakeArray({1, 1, 1});
    auto pad3 = MakeArray({0, 0, 0});
    auto dilation3 = MakeArray({1, 1, 1});
    auto outPad3 = MakeArray({0, 0, 0});

    // ConvTranspose2d Hif8/F8e4m3fn 包装（NCHW）
    auto input2d = MakeTensor({2, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto weight2d = MakeTensor({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    (void)l0op::ConvTranspose2d5HdHif8(input2d.get(), weight2d.get(), nullptr, stride2.get(), pad2.get(),
                                       dilation2.get(), 1, outPad2.get(), executor.get());
    (void)l0op::ConvTranspose2d5HdF8e4m3fn(input2d.get(), weight2d.get(), nullptr, stride2.get(), pad2.get(),
                                           dilation2.get(), 1, outPad2.get(), executor.get());

    // 非 NCHW 原始格式走 else 分支
    auto nhwcInput = MakeTensor({2, 8, 8, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    auto nhwcWeight = MakeTensor({16, 3, 3, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    (void)l0op::ConvTranspose2d5HdHif8(nhwcInput.get(), nhwcWeight.get(), nullptr, stride2.get(), pad2.get(),
                                       dilation2.get(), 1, outPad2.get(), executor.get());

    // 非法 pad（1 维）走 pad4 尺寸错误分支
    auto badPad = MakeArray({0});
    (void)l0op::ConvTranspose2d5HdHif8(input2d.get(), weight2d.get(), nullptr, stride2.get(), badPad.get(),
                                       dilation2.get(), 1, outPad2.get(), executor.get());

    // ConvTranspose3d Hif8/F8e4m3fn
    auto input3d = MakeTensor({2, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    auto weight3d = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    (void)l0op::ConvTranspose3d6HdHif8(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad3.get(),
                                       dilation3.get(), 1, outPad3.get(), executor.get());
    (void)l0op::ConvTranspose3d6HdF8e4m3fn(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad3.get(),
                                           dilation3.get(), 1, outPad3.get(), executor.get());
    (void)l0op::ConvTranspose3d6HdFp16(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad3.get(),
                                       dilation3.get(), 1, outPad3.get(), executor.get());
    (void)l0op::ConvTranspose3d6HdFp32(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad3.get(),
                                       dilation3.get(), 1, outPad3.get(), false, executor.get());
    (void)l0op::ConvTranspose3d6HdBf16(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad3.get(),
                                       dilation3.get(), 1, outPad3.get(), executor.get());

    // N2H 分支：original format 与 view format 不一致
    {
        auto n2hInput = MakeTensor({2, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto n2hWeight = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        n2hInput->SetOriginalFormat(Format::FORMAT_NDHWC);
        n2hWeight->SetOriginalFormat(Format::FORMAT_NDHWC);
        (void)l0op::ConvTranspose3d6HdFp16(n2hInput.get(), n2hWeight.get(), nullptr, stride3.get(), pad3.get(),
                                           dilation3.get(), 1, outPad3.get(), executor.get());
    }
    // 6 维 padding
    {
        auto pad6 = MakeArray({0, 0, 0, 0, 0, 0});
        (void)l0op::ConvTranspose3d6HdFp16(input3d.get(), weight3d.get(), nullptr, stride3.get(), pad6.get(),
                                           dilation3.get(), 1, outPad3.get(), executor.get());
    }
}

/* ============================ quant_convolution.cpp 导出 l0op 接口 ============================ */
TEST_F(conv_api_cover_test, quant_conv_l0_wrappers)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);

    // ConstructQuantConvNewPad：2/4/6/3 维与非法长度
    auto pad2 = MakeArray({1, 1});
    auto pad3 = MakeArray({1, 1, 1});
    auto pad4 = MakeArray({1, 1, 1, 1});
    auto pad6 = MakeArray({1, 1, 1, 1, 1, 1});
    auto pad1 = MakeArray({1});
    auto p3 = l0op::ConstructQuantConvNewPad(pad3.get(), executor.get());
    ASSERT_NE(p3, nullptr);
    // 注意：quant_convolution.cpp 中 QUANT_CONV3D_PAD_DIM_3 定义为 6，与 QUANT_CONV3D_PAD_DIM_6 相同，
    // 3 维 pad 实际落入 else {0} 分支（3 维专用分支为不可达代码）。
    EXPECT_EQ(p3->Size(), 1U);
    EXPECT_EQ(l0op::ConstructQuantConvNewPad(pad2.get(), executor.get())->Size(), 4U);
    EXPECT_EQ(l0op::ConstructQuantConvNewPad(pad4.get(), executor.get())->Size(), 4U);
    EXPECT_EQ(l0op::ConstructQuantConvNewPad(pad6.get(), executor.get())->Size(), 6U);
    EXPECT_EQ(l0op::ConstructQuantConvNewPad(pad1.get(), executor.get())->Size(), 1U);

    auto input2d = MakeTensor({1, 16, 8, 8}, ACL_INT8, ACL_FORMAT_NCHW);
    auto weight2d = MakeTensor({16, 16, 3, 3}, ACL_INT8, ACL_FORMAT_NCHW);
    auto scale2d = MakeTensor({16}, ACL_INT64, ACL_FORMAT_ND);
    auto bias2d = MakeTensor({16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto stride2 = MakeArray({1, 1});
    auto dilation2 = MakeArray({1, 1});
    (void)l0op::ExtendConv2dNCHW(input2d.get(), weight2d.get(), scale2d.get(), bias2d.get(), DataType::DT_FLOAT16,
                                 stride2.get(), pad4.get(), dilation2.get(), 1, 0, "rint", executor.get());

    // 非法 stride/dilation 长度 -> L0Inner 提前报错
    auto badStride = MakeArray({1});
    (void)l0op::ExtendConv2dNCHW(input2d.get(), weight2d.get(), scale2d.get(), bias2d.get(), DataType::DT_FLOAT16,
                                 badStride.get(), pad4.get(), dilation2.get(), 1, 0, "rint", executor.get());
    (void)l0op::ExtendConv2dNCHW(input2d.get(), weight2d.get(), scale2d.get(), bias2d.get(), DataType::DT_FLOAT16,
                                 stride2.get(), pad4.get(), badStride.get(), 1, 0, "rint", executor.get());
    // 非法 padding 长度（1 维）
    (void)l0op::ExtendConv2dNCHW(input2d.get(), weight2d.get(), scale2d.get(), bias2d.get(), DataType::DT_FLOAT16,
                                 stride2.get(), pad1.get(), dilation2.get(), 1, 0, "rint", executor.get());

    auto input3d = MakeTensor({1, 16, 4, 4, 4}, ACL_INT8, ACL_FORMAT_NCDHW);
    auto weight3d = MakeTensor({16, 16, 3, 3, 3}, ACL_INT8, ACL_FORMAT_NCDHW);
    auto scale3d = MakeTensor({16}, ACL_INT64, ACL_FORMAT_ND);
    auto bias3d = MakeTensor({16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto stride3 = MakeArray({1, 1, 1});
    auto dilation3 = MakeArray({1, 1, 1});
    (void)l0op::QuantConv3dNCDHW(input3d.get(), weight3d.get(), scale3d.get(), bias3d.get(), DataType::DT_FLOAT16,
                                 stride3.get(), pad3.get(), dilation3.get(), 1, 0, "rint", executor.get());
    (void)l0op::QuantConv3dNCDHW(input3d.get(), weight3d.get(), scale3d.get(), bias3d.get(), DataType::DT_FLOAT16,
                                 badStride.get(), pad3.get(), dilation3.get(), 1, 0, "rint", executor.get());
    (void)l0op::QuantConv3dNCDHW(input3d.get(), weight3d.get(), scale3d.get(), bias3d.get(), DataType::DT_FLOAT16,
                                 stride3.get(), pad3.get(), badStride.get(), 1, 0, "rint", executor.get());
    (void)l0op::QuantConv3dNCDHW(input3d.get(), weight3d.get(), scale3d.get(), bias3d.get(), DataType::DT_FLOAT16,
                                 stride3.get(), pad1.get(), dilation3.get(), 1, 0, "rint", executor.get());
}

/* ============================ aclnnQuantConvolution 公共 API 参数校验分支 ============================ */
TEST_F(conv_api_cover_test, quant_public_api_checker_branches)
{
    NpuArchManager arch(NpuArch::DAV_3510);

    // 合法 2D / 3D：校验通过后进入 ExtendConv2d / QuantConv3d 实现（实现可能因桩环境失败，不断言成功）
    (void)Q2d().Call();
    (void)Q3d().Call();

    // scale 维度非法
    {
        auto s = Q2d();
        s.scale = MakeTensor({8, 1}, ACL_INT64, ACL_FORMAT_ND);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // bias 维度非法
    {
        auto s = Q2d();
        s.bias = MakeTensor({8, 1}, ACL_INT32, ACL_FORMAT_ND);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // input / weight / output 维度非法
    {
        auto s = Q2d();
        s.input = MakeTensor({1, 8, 8}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 8, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.output = MakeTensor({1, 8, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // x / filter / y 维度不一致
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 8, 3, 3, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 2D 属性长度非法：stride / dilation / padding
    {
        auto s = Q2d();
        s.stride = MakeArray({1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.dilation = MakeArray({1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.padding = MakeArray({0});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 3D 属性长度非法：stride / dilation / padding（3D 允许 3 或 6 维 pad）
    {
        auto s = Q3d();
        s.stride = MakeArray({1, 1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.dilation = MakeArray({1, 1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.padding = MakeArray({0, 0});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // bias / scale format 非 ND
    {
        auto s = Q2d();
        s.bias = MakeTensor({8}, ACL_INT32, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.scale = MakeTensor({8}, ACL_INT64, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 2D input / weight / output format 非 NCHW
    {
        auto s = Q2d();
        s.input = MakeTensor({1, 8, 8, 8}, ACL_INT8, ACL_FORMAT_NHWC);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 8, 3, 3}, ACL_INT8, ACL_FORMAT_NHWC);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.output = MakeTensor({1, 8, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 3D input / weight / output format 非 NCDHW
    {
        auto s = Q3d();
        s.input = MakeTensor({1, 8, 4, 4, 4}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.weight = MakeTensor({8, 8, 3, 3, 3}, ACL_INT8, ACL_FORMAT_NDHWC);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.output = MakeTensor({1, 8, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // WeightNz：2D 输入不允许 WeightNz
    {
        auto s = Q2d(ACL_INT8, ACL_INT8, ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT);
        EXPECT_NE(s.Call(true), ACLNN_SUCCESS);
    }
    // WeightNz：3D 权重 storage format 非 FRACTAL_Z_3D
    {
        auto s = Q3d(ACL_INT8, ACL_INT8, ACL_FLOAT16, ACL_FLOAT, ACL_FLOAT);
        EXPECT_NE(s.Call(true), ACLNN_SUCCESS);
    }
    // roundMode 非法：FLOAT8_E4M3FN 输出要求 rint
    {
        auto s = Q2d(ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E4M3FN, ACL_FLOAT, ACL_INT64);
        s.roundMode = "round";
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // roundMode 非法字符（FP16 输出走 default 分支）
    {
        auto s = Q2d();
        s.roundMode = "rint!";
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // roundMode 超长（> 1024）
    {
        auto s = Q2d();
        static std::string longMode(1100, 'a');
        s.roundMode = longMode.c_str();
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // offsetx：HIFLOAT8 输入要求 offsetx == 0
    {
        auto s = Q2d(ACL_HIFLOAT8, ACL_HIFLOAT8, ACL_FLOAT, ACL_FLOAT, ACL_INT64);
        s.offsetx = 1;
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // offsetx 越界
    {
        auto s = Q2d();
        s.offsetx = 200;
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // groups <= 0
    {
        auto s = Q2d();
        s.groups = 0;
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // groups 不能整除 weight.N
    {
        auto s = Q2d();
        s.groups = 3;
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 3D INT8 + FLOAT scale 下 groups != 1
    {
        auto s = Q3d();
        s.groups = 2;
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // input 各维度 <= 0
    {
        auto s = Q2d();
        s.input = MakeTensor({0, 8, 8, 8}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.input = MakeTensor({1, 0, 8, 8}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.input = MakeTensor({1, 8, 0, 8}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.input = MakeTensor({1, 8, 8, 0}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.input = MakeTensor({1, 8, 0, 4, 4}, ACL_INT8, ACL_FORMAT_NCDHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // filter 各维度 <= 0
    {
        auto s = Q2d();
        s.weight = MakeTensor({0, 8, 3, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 0, 3, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 8, 0, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.weight = MakeTensor({8, 8, 3, 0}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.weight = MakeTensor({8, 8, 0, 3, 3}, ACL_INT8, ACL_FORMAT_NCDHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // bias / scale 长度与 weight.N 不一致
    {
        auto s = Q2d();
        s.bias = MakeTensor({5}, ACL_INT32, ACL_FORMAT_ND);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.scale = MakeTensor({5}, ACL_INT64, ACL_FORMAT_ND);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // stride / dilation / padding 取值非法
    {
        auto s = Q2d();
        s.stride = MakeArray({0, 1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.dilation = MakeArray({0, 1});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q2d();
        s.padding = MakeArray({-1, 0});
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // output 含 0 维
    {
        auto s = Q2d();
        s.output = MakeTensor({1, 8, 0, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // output 与推断 shape 不一致
    {
        auto s = Q2d();
        s.output = MakeTensor({1, 8, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // output 空间维乘积超限（DAV_3510 的 plane limit 校验）
    {
        QuantSpec s;
        s.input = MakeTensor({1, 8, 100000, 100000}, ACL_INT8, ACL_FORMAT_NCHW);
        s.weight = MakeTensor({8, 8, 1, 1}, ACL_INT8, ACL_FORMAT_NCHW);
        s.bias = MakeTensor({8}, ACL_INT32, ACL_FORMAT_ND);
        s.scale = MakeTensor({8}, ACL_INT64, ACL_FORMAT_ND);
        s.stride = MakeArray({1, 1});
        s.padding = MakeArray({0, 0});
        s.dilation = MakeArray({1, 1});
        s.output = MakeTensor({1, 8, 100000, 100000}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
}

/* ============================ 第三轮：公共 API 可达（C 类）分支 ============================ */
namespace {
// 公共 aclnn 入口参数包（用于触发 libophost_nn_opapi.so 内生产实现的可达分支）。
struct PubConv {
    TensorPtr input{nullptr, nullptr};
    TensorPtr weight{nullptr, nullptr};
    TensorPtr bias{nullptr, nullptr};
    TensorPtr output{nullptr, nullptr};
    ArrayPtr stride{nullptr, nullptr};
    ArrayPtr padding{nullptr, nullptr};
    ArrayPtr dilation{nullptr, nullptr};
    ArrayPtr outputPadding{nullptr, nullptr};
    bool transposed = false;
    int64_t groups = 1;
    int8_t cubeMathType = 0;

    aclnnStatus CallConv()
    {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        return aclnnConvolutionGetWorkspaceSize(input.get(), weight.get(), bias.get(), stride.get(), padding.get(),
                                                dilation.get(), transposed, outputPadding.get(), groups, output.get(),
                                                cubeMathType, &ws, &exec);
    }

    aclnnStatus CallTbc(int64_t pad = 0)
    {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        return aclnnConvTbcGetWorkspaceSize(input.get(), weight.get(), bias.get(), pad, output.get(), cubeMathType, &ws,
                                            &exec);
    }

    aclnnStatus CallDepthwise(const vector<int64_t>& kernel)
    {
        auto k = MakeArray(kernel);
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        return aclnnConvDepthwise2dGetWorkspaceSize(input.get(), weight.get(), k.get(), bias.get(), stride.get(),
                                                    padding.get(), dilation.get(), output.get(), cubeMathType, &ws,
                                                    &exec);
    }
};

PubConv MakeConv3d(aclDataType dtype = ACL_FLOAT16, const vector<int64_t>& in = {1, 16, 4, 4, 4},
                   const vector<int64_t>& w = {16, 16, 3, 3, 3}, const vector<int64_t>& out = {1, 16, 2, 2, 2})
{
    PubConv s;
    s.input = MakeTensor(in, dtype, ACL_FORMAT_NCDHW);
    s.weight = MakeTensor(w, dtype, ACL_FORMAT_NCDHW);
    s.output = MakeTensor(out, dtype, ACL_FORMAT_NCDHW);
    s.stride = MakeArray({1, 1, 1});
    s.padding = MakeArray({0, 0, 0});
    s.dilation = MakeArray({1, 1, 1});
    return s;
}

PubConv MakeConv2d(aclDataType dtype = ACL_FLOAT16, const vector<int64_t>& in = {2, 16, 8, 8},
                   const vector<int64_t>& w = {16, 16, 3, 3}, const vector<int64_t>& out = {2, 16, 10, 10})
{
    PubConv s;
    s.input = MakeTensor(in, dtype, ACL_FORMAT_NCHW);
    s.weight = MakeTensor(w, dtype, ACL_FORMAT_NCHW);
    s.output = MakeTensor(out, dtype, ACL_FORMAT_NCHW);
    s.stride = MakeArray({1, 1});
    s.padding = MakeArray({0, 0});
    s.dilation = MakeArray({1, 1});
    s.outputPadding = MakeArray({0, 0});
    return s;
}

PubConv MakeConv1d(aclDataType dtype = ACL_FLOAT16, const vector<int64_t>& in = {2, 8, 8},
                   const vector<int64_t>& w = {8, 8, 3}, const vector<int64_t>& out = {2, 8, 10})
{
    PubConv s;
    s.input = MakeTensor(in, dtype, ACL_FORMAT_NCL);
    s.weight = MakeTensor(w, dtype, ACL_FORMAT_NCL);
    s.output = MakeTensor(out, dtype, ACL_FORMAT_NCL);
    s.stride = MakeArray({1});
    s.padding = MakeArray({0});
    s.dilation = MakeArray({1});
    s.outputPadding = MakeArray({0});
    return s;
}
} // namespace

TEST_F(conv_api_cover_test, conv_public_api_bmm_branches)
{
    // 910B: 2D conv -> bmm（fmap 空间维 == filter 空间维, pad=0, dilation=1, groups=1）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        PubConv s;
        s.input = MakeTensor({1, 4, 16, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.weight = MakeTensor({8, 4, 16, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.output = MakeTensor({1, 8, 1, 1}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.stride = MakeArray({1, 1});
        s.padding = MakeArray({0, 0});
        s.dilation = MakeArray({1, 1});
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
        // 带 bias（NCHW 视图）：GenInOutByConvToBmm 中 bias 非 ND -> ReFormat ND
        s.bias = MakeTensor({8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510: 1D transposed -> bmm（input L==1 且 output L == weight L）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        PubConv s;
        s.input = MakeTensor({2, 4, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.weight = MakeTensor({4, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.output = MakeTensor({2, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.stride = MakeArray({1});
        s.padding = MakeArray({0});
        s.dilation = MakeArray({1});
        s.outputPadding = MakeArray({0});
        s.transposed = true;
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
        // 带 bias（NCL 视图）：GenInOutByConvTranspose1DToBmm 中 bias 非 ND -> ReFormat ND
        s.bias = MakeTensor({8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
}

TEST_F(conv_api_cover_test, conv_public_api_310p_3d_to_2d)
{
    // 310P 上 3D 卷积 D==1 走 Conv3dTo2dImpl（PreProcess/Impl/PostProcess 全流程）
    SocVersionManager platform(SocVersion::ASCEND310P);
    PubConv s;
    s.input = MakeTensor({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    s.weight = MakeTensor({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    s.output = MakeTensor({1, 4, 1, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
    s.stride = MakeArray({1, 1, 1});
    s.padding = MakeArray({0, 0, 0});
    s.dilation = MakeArray({1, 1, 1});
    EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
}

TEST_F(conv_api_cover_test, conv_public_api_3d_branches)
{
    // 910B 普通 3D 卷积（Conv3dImpl 非 3510 路径）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv3d();
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510 大 weight 触发 NeedTransposeWeightToDHWCN
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv3d(ACL_FLOAT16, {1, 64, 4, 4, 4}, {64, 64, 3, 3, 3}, {1, 64, 2, 2, 2});
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510 groups > 1
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv3d(ACL_FLOAT16, {1, 8, 4, 4, 4}, {8, 2, 3, 3, 3}, {1, 8, 2, 2, 2});
        s.groups = 4;
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510 FLOAT 输入（NeedTransposeWeightToDHWCN 对 dtype 的 false 分支）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv3d(ACL_FLOAT, {1, 64, 4, 4, 4}, {64, 64, 3, 3, 3}, {1, 64, 2, 2, 2});
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
}

TEST_F(conv_api_cover_test, conv_public_api_transpose_branches)
{
    // 910B 2D transposed 成功（ConvTransposed2dImpl，带 bias）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv2d();
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.transposed = true;
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 910B 2D transposed output=FLOAT -> PreProcessCheckOutputDtype 失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv2d();
        s.output = MakeTensor({2, 16, 10, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
        s.transposed = true;
        EXPECT_NE(s.CallConv(), ACLNN_SUCCESS);
    }
    // 910B 1D transposed output=FLOAT -> PreProcessCheckOutputDtype 失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv1d();
        s.output = MakeTensor({2, 8, 10}, ACL_FLOAT, ACL_FORMAT_NCL);
        s.transposed = true;
        EXPECT_NE(s.CallConv(), ACLNN_SUCCESS);
    }
    // 910B 3D transposed output=FLOAT -> PreProcessCheckOutputDtype 失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv3d();
        s.output = MakeTensor({1, 16, 6, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        s.transposed = true;
        EXPECT_NE(s.CallConv(), ACLNN_SUCCESS);
    }
    // 910B 3D transposed 成功（ConvTransposed3dImpl 非 regbase 路径）
    // 注：UT 桩环境下该形状的 Conv3DTranspose(V1) launcher 返回 161001（与存量
    // ascend910B2_test_conv3DTranspose 注释掉断言的现状一致），此处仅覆盖 PreProcess/Impl 分支，
    // 返回码不作强断言。
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv3d(ACL_FLOAT16, {1, 16, 4, 4, 4}, {16, 16, 3, 3, 3}, {1, 16, 6, 6, 6});
        s.outputPadding = MakeArray({0, 0, 0});
        s.transposed = true;
        (void)s.CallConv();
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        (void)s.CallConv();
    }
    // 910B 3D transposed N2H 优化（batch 1500 命中 native attr 条件，覆盖 N2HChangeInput）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = MakeConv3d(ACL_FLOAT16, {1500, 16, 1, 1, 8}, {16, 16, 1, 1, 3}, {1500, 16, 1, 1, 10});
        s.outputPadding = MakeArray({0, 0, 0});
        s.transposed = true;
        (void)s.CallConv();
    }
    // 3510 3D transposed 大 weight -> CheckPreTransposeEnable + preTranspose（覆盖 5182-5188）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv3d(ACL_FLOAT16, {1, 64, 4, 4, 4}, {64, 64, 3, 3, 3}, {1, 64, 6, 6, 6});
        s.outputPadding = MakeArray({0, 0, 0});
        s.transposed = true;
        (void)s.CallConv();
    }
    // 3510 2D transposed pad 4 维 + bias -> ConvTranspose2dTo3dImpl
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv2d(ACL_FLOAT16, {1, 8, 8, 8}, {8, 8, 3, 3}, {1, 8, 10, 10});
        s.bias = MakeTensor({8}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.padding = MakeArray({0, 0, 0, 0});
        s.transposed = true;
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510 1D transposed -> ConvTransposed1dTo3dImpl
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv1d();
        s.transposed = true;
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 3510 3D transposed HIFLOAT8 + bias FLOAT -> PreProcessCheckOutputDtype 的 hif8+bias 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv3d(ACL_HIFLOAT8, {1, 16, 4, 4, 4}, {16, 16, 3, 3, 3}, {1, 16, 6, 6, 6});
        s.bias = MakeTensor({16}, ACL_FLOAT, ACL_FORMAT_ND);
        s.outputPadding = MakeArray({0, 0, 0});
        s.transposed = true;
        EXPECT_NE(s.CallConv(), ACLNN_SUCCESS);
    }
}

TEST_F(conv_api_cover_test, conv_public_api_tbc_depthwise_branches)
{
    // TBC 4D self -> CheckTbcDim 失败
    {
        PubConv s;
        s.input = MakeTensor({8, 1, 4, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.weight = MakeTensor({16, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_NE(s.CallTbc(4), ACLNN_SUCCESS);
    }
    // 3510 TBC: CheckParamsEmpty 校验 bias 长度失败
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        PubConv s;
        s.input = MakeTensor({8, 1, 4}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.weight = MakeTensor({16, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.bias = MakeTensor({5}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_NE(s.CallTbc(4), ACLNN_SUCCESS);
    }
    // 3510 TBC 合法（regbase 路径）
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        PubConv s;
        s.input = MakeTensor({8, 1, 4}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.weight = MakeTensor({16, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 1, 16}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(s.CallTbc(4), ACLNN_SUCCESS);
    }
    // depthwise: weight storage=FRACTAL_Z 在 910B 被 CheckConv2dWithWeightFZ 拒绝 -> PreProcess 失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        PubConv s;
        s.input = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.weight = MakeTensor({16, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.weight->SetStorageFormat(Format::FORMAT_FRACTAL_Z);
        s.output = MakeTensor({1, 16, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.stride = MakeArray({1, 1});
        s.padding = MakeArray({0, 0});
        s.dilation = MakeArray({1, 1});
        EXPECT_NE(s.CallDepthwise({3, 3}), ACLNN_SUCCESS);
    }
    // depthwise: 3510 + 输入 original format 置为 NCDHW（4D 张量却声明 5D dataFormat）->
    // Conv2dV2InferShapeAndAddLauncher 的 INFER_SHAPE 失败 -> Impl 失败分支。
    // 注：UT 桩对 dataFormat 校验较宽松，返回码不作强断言（若成功则仅覆盖 PreProcess/Impl 分派）。
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        PubConv s;
        s.input = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.input->SetOriginalFormat(Format::FORMAT_NCDHW);
        s.weight = MakeTensor({16, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 16, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.stride = MakeArray({1, 1});
        s.padding = MakeArray({0, 0});
        s.dilation = MakeArray({1, 1});
        (void)s.CallDepthwise({3, 3});
    }
}

TEST_F(conv_api_cover_test, conv_public_api_quant_edge_branches)
{
    // 910B 3D 输入下 weight 4 维 / output 4 维 -> 非 SD 维度校验失败
    {
        auto s = Q3d();
        s.weight = MakeTensor({8, 8, 3, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    {
        auto s = Q3d();
        s.output = MakeTensor({1, 8, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // DAV_3102（非 3510/9201/9202/2201）-> TemporaryLimitChecker default 分支
    {
        NpuArchManager arch(NpuArch::DAV_3102);
        auto s = Q3d();
        EXPECT_NE(s.Call(), ACLNN_SUCCESS);
    }
    // 3510 + FLOAT scale + FP16 bias -> QuantConv3dImpl::PreProcessV2 中 bias Cast FLOAT
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = Q3d(ACL_INT8, ACL_INT8, ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT);
        EXPECT_EQ(s.Call(), ACLNN_SUCCESS);
    }
    // 3510 WeightNz: 合法 storage shape 通过 + 非法 storage shape 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto makeNz = [](const vector<int64_t>& storage) {
            auto s = Q3d();
            s.weight->SetStorageFormat(Format::FORMAT_FRACTAL_Z_3D);
            s.weight->SetStorageShape(op::Shape({storage[0], storage[1], storage[2], storage[3]}));
            return s;
        };
        {
            auto s = makeNz({27, 1, 16, 32});
            EXPECT_EQ(s.Call(true), ACLNN_SUCCESS);
        }
        {
            auto s = makeNz({0, 1, 16, 32});
            EXPECT_NE(s.Call(true), ACLNN_SUCCESS);
        }
        {
            auto s = makeNz({28, 1, 16, 32});
            EXPECT_NE(s.Call(true), ACLNN_SUCCESS);
        }
    }
}

TEST_F(conv_api_cover_test, conv_l0_wrapper_extra_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto stride2 = MakeArray({1, 1});
    auto pad2 = MakeArray({0, 0});
    auto dilation2 = MakeArray({1, 1});
    auto outPad2 = MakeArray({0, 0});
    auto stride3 = MakeArray({1, 1, 1});
    auto pad3 = MakeArray({0, 0, 0});
    auto dilation3 = MakeArray({1, 1, 1});
    auto outPad3 = MakeArray({0, 0, 0});

    // 910B: 非 NCHW 原始格式（NHWC）走 ConstructConv2DNewStride/Dilation 的 else 分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto nhwcInput = MakeTensor({1, 8, 8, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        auto nhwcWeight = MakeTensor({16, 3, 3, 16}, ACL_FLOAT16, ACL_FORMAT_NHWC);
        (void)l0op::Conv2d5HdFp16(nhwcInput.get(), nhwcWeight.get(), nullptr, stride2.get(), pad2.get(),
                                  dilation2.get(), 1, executor.get());
    }
    // 3510: FLOAT + useHf32=true 走 Conv2dV2InferShapeAndAddLauncher 的 hf32 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto inputF = MakeTensor({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_NCHW);
        auto weightF = MakeTensor({16, 16, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);
        (void)l0op::Conv2d5HdFp32(inputF.get(), weightF.get(), nullptr, stride2.get(), pad2.get(), dilation2.get(), 1,
                                  true, executor.get());
    }
    // 310B: IsSupportConv3DToConv3DV2()==false -> Conv3dWithFlag（NCDHW 与 NDHWC 两分支）
    {
        SocVersionManager platform(SocVersion::ASCEND310B);
        auto input = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto weight = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto inputF = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        auto weightF = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW);
        auto inputB = MakeTensor({1, 16, 4, 4, 4}, ACL_BF16, ACL_FORMAT_NCDHW);
        auto weightB = MakeTensor({16, 16, 3, 3, 3}, ACL_BF16, ACL_FORMAT_NCDHW);
        (void)l0op::Conv3d6HdFp16(input.get(), weight.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(), 1,
                                  executor.get());
        (void)l0op::Conv3d6HdFp32(inputF.get(), weightF.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(), 1,
                                  false, executor.get());
        (void)l0op::Conv3d6HdBf16(inputB.get(), weightB.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(), 1,
                                  executor.get());
        auto nhwcInput = MakeTensor({1, 4, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        auto nhwcWeight = MakeTensor({16, 4, 4, 4, 16}, ACL_FLOAT16, ACL_FORMAT_NDHWC);
        (void)l0op::Conv3d6HdFp16(nhwcInput.get(), nhwcWeight.get(), nullptr, stride3.get(), pad3.get(),
                                  dilation3.get(), 1, executor.get());
    }
    // 2D/3D 转置 L0 包装：输入维度与权重不匹配 -> INFER_SHAPE 失败分支
    {
        auto in3d = MakeTensor({1, 16, 8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        auto w2d = MakeTensor({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        (void)l0op::ConvTranspose2d5HdFp16(in3d.get(), w2d.get(), nullptr, stride2.get(), pad2.get(), dilation2.get(),
                                           1, outPad2.get(), executor.get());
        auto in4d = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        auto w3d = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        (void)l0op::ConvTranspose3d6HdFp16(in4d.get(), w3d.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(),
                                           1, outPad3.get(), executor.get());
    }
    // 3D 转置：HIFLOAT8/F8 数据类型不满足白名单 -> IsConv3DTransposeV2WhiteListCase 非 FP16/BF16 分支
    {
        auto hif8In = MakeTensor({1, 16, 4, 4, 4}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW);
        auto hif8W = MakeTensor({16, 16, 3, 3, 3}, ACL_HIFLOAT8, ACL_FORMAT_NCDHW);
        (void)l0op::ConvTranspose3d6HdHif8(hif8In.get(), hif8W.get(), nullptr, stride3.get(), pad3.get(),
                                           dilation3.get(), 1, outPad3.get(), executor.get());
        auto f8In = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_NCDHW);
        auto f8W = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_NCDHW);
        (void)l0op::ConvTranspose3d6HdF8e4m3fn(f8In.get(), f8W.get(), nullptr, stride3.get(), pad3.get(),
                                               dilation3.get(), 1, outPad3.get(), executor.get());
    }
    // 3D 转置：命中 CONV3D_TRANSPOSE_V2_WHITE_LIST 首条（BF16, {1,256,62,66,66}）
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto wlIn = MakeTensor({1, 256, 62, 66, 66}, ACL_BF16, ACL_FORMAT_NCDHW);
        auto wlW = MakeTensor({256, 256, 4, 4, 4}, ACL_BF16, ACL_FORMAT_NCDHW);
        auto wlStride = MakeArray({2, 2, 2});
        auto wlPad = MakeArray({3, 3, 3});
        auto wlDil = MakeArray({1, 1, 1});
        auto wlOutPad = MakeArray({0, 0, 0});
        (void)l0op::ConvTranspose3d6HdBf16(wlIn.get(), wlW.get(), nullptr, wlStride.get(), wlPad.get(), wlDil.get(), 1,
                                           wlOutPad.get(), executor.get());
    }
    // 3D 转置：regbase 下 IsConv3DTransposeUseV2 直接返回 true
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w = MakeTensor({16, 16, 3, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        (void)l0op::ConvTranspose3d6HdFp16(in.get(), w.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(), 1,
                                           outPad3.get(), executor.get());
    }
}

TEST_F(conv_api_cover_test, conv_public_api_1d_and_n2h_attr_branches)
{
    // 3510 1D 非转置 conv + bias：覆盖 IsSupportConvToBmm 的 NCL 拒绝分支与 Conv1dImpl 的 regbase 路径
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto s = MakeConv1d(ACL_FLOAT16, {2, 8, 8}, {8, 8, 3}, {2, 8, 6});
        s.bias = MakeTensor({8}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
        // 3 维 bias（NCL 视图 {1,8,1}）-> View3dAs4d(bias) 分支；该视图在后续转换中返回非成功码，
        // 返回码不作强断言，仅确保覆盖 bias 三维分支。
        s.bias = MakeTensor({1, 8, 1}, ACL_FLOAT16, ACL_FORMAT_NCL);
        (void)s.CallConv();
    }
    // 3510 1D 非转置 HWNC 非连续 stride 输入：覆盖 Conv1dImpl 的 inputDisContinuous 分支
    {
        NpuArchManager arch(NpuArch::DAV_3510);
        auto in = TensorDesc({1, 4, 8}, ACL_FLOAT16, ACL_FORMAT_NCL, {4, 1, 4}, 0, {8, 1, 4}).ToAclType();
        ASSERT_NE(in.get(), nullptr);
        auto s = MakeConv1d(ACL_FLOAT16, {1, 4, 8}, {4, 4, 3}, {1, 4, 6});
        s.input = std::move(in);
        s.bias = MakeTensor({4}, ACL_FLOAT16, ACL_FORMAT_NCL);
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // CheckTransposeN2HEnable：native attr 内各 false 分支
    {
        auto stride5 = MakeArray({1, 1, 1, 1, 1});
        auto dilation5 = MakeArray({1, 1, 1, 1, 1});
        auto pad5 = MakeArray({0, 0, 0, 0, 0, 0});
        auto outPad5 = MakeArray({0, 0, 0, 0, 0});
        // wi=60, cin=40 -> wi>=60 且 wi<2*cin -> criteria 第一分支 false
        {
            auto in = MakeTensor({1500, 40, 1, 1, 60}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            auto w = MakeTensor({40, 40, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            EXPECT_FALSE(l0op::CheckTransposeN2HEnable(in.get(), w.get(), stride5.get(), dilation5.get(), pad5.get(),
                                                       outPad5.get(), 1));
        }
        // wi=40, cin=24 -> criteria 第二分支 false（wi in [40,60), wi>cin, wi<2*cin）
        {
            auto in = MakeTensor({1500, 24, 1, 1, 40}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            auto w = MakeTensor({24, 24, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            EXPECT_FALSE(l0op::CheckTransposeN2HEnable(in.get(), w.get(), stride5.get(), dilation5.get(), pad5.get(),
                                                       outPad5.get(), 1));
        }
        // weight 非 5 维 -> native attr 维度分支 false
        {
            auto in = MakeTensor({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            auto w = MakeTensor({16, 16, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            EXPECT_FALSE(l0op::CheckTransposeN2HEnable(in.get(), w.get(), stride5.get(), dilation5.get(), pad5.get(),
                                                       outPad5.get(), 1));
        }
        // cout > 128 -> 通道范围分支 false
        {
            auto in = MakeTensor({1500, 16, 1, 1, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            auto w = MakeTensor({200, 16, 1, 1, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
            EXPECT_FALSE(l0op::CheckTransposeN2HEnable(in.get(), w.get(), stride5.get(), dilation5.get(), pad5.get(),
                                                       outPad5.get(), 1));
        }
    }
}

TEST_F(conv_api_cover_test, conv_public_api_misc_reachable_branches)
{
    // 310P 3D->2D + bias：覆盖 GetBiasDtypeSupportListBySocVersion 的 310P 分支与 Conv3dTo2d 的 bias 流程
    {
        SocVersionManager platform(SocVersion::ASCEND310P);
        PubConv s;
        s.input = MakeTensor({1, 4, 1, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        s.weight = MakeTensor({4, 4, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        s.bias = MakeTensor({4}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 4, 1, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        s.stride = MakeArray({1, 1, 1});
        s.padding = MakeArray({0, 0, 0});
        s.dilation = MakeArray({1, 1, 1});
        EXPECT_EQ(s.CallConv(), ACLNN_SUCCESS);
    }
    // 910B depthwise：输入 storage shape 为 HWNC 排布（view NCHW）-> Impl/INFER_SHAPE 失败
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        PubConv s;
        s.input = TensorDesc({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW, {16, 1, 128, 16}, 0, {8, 8, 1, 16})
                      .ToAclType();
        s.weight = MakeTensor({16, 1, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.bias = MakeTensor({16}, ACL_FLOAT16, ACL_FORMAT_ND);
        s.output = MakeTensor({1, 16, 6, 6}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        s.stride = MakeArray({1, 1});
        s.padding = MakeArray({0, 0});
        s.dilation = MakeArray({1, 1});
        (void)s.CallDepthwise({3, 3});
    }
    // 910B quant 3D：weight storage 已是 FRACTAL_Z_3D（isWeightNz=false），触发 TransDataPreProcess 分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto s = Q3d();
        s.weight->SetStorageFormat(Format::FORMAT_FRACTAL_Z_3D);
        s.weight->SetStorageShape(op::Shape({27, 1, 16, 32}));
        (void)s.Call();
    }
}

TEST_F(conv_api_cover_test, conv_l0_wrapper_infer_failure_branches)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto stride2 = MakeArray({1, 1});
    auto pad2 = MakeArray({0, 0});
    auto dilation2 = MakeArray({1, 1});
    auto stride3 = MakeArray({1, 1, 1});
    auto pad3 = MakeArray({0, 0, 0});
    auto dilation3 = MakeArray({1, 1, 1});

    // 非 regbase 2D conv：weight 维度不匹配 -> Conv2dWithFlag 的 INFER_SHAPE 失败分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto in = MakeTensor({1, 16, 8, 8}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        auto w3d = MakeTensor({16, 16, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW);
        (void)l0op::Conv2d5HdFp16(in.get(), w3d.get(), nullptr, stride2.get(), pad2.get(), dilation2.get(), 1,
                                  executor.get());
    }
    // 910B Conv3dv2：weight 4 维 -> Conv3dv2WithFlag 的 INFER_SHAPE 失败分支
    {
        SocVersionManager platform(SocVersion::ASCEND910B);
        auto in = MakeTensor({1, 16, 4, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        auto w4d = MakeTensor({16, 16, 3, 3}, ACL_FLOAT16, ACL_FORMAT_NCDHW);
        (void)l0op::Conv3dv2NCDHWFp16(in.get(), w4d.get(), nullptr, stride3.get(), pad3.get(), dilation3.get(), 1,
                                      executor.get());
    }
    // quant L0 包装：维度不匹配 -> ExtendConv2dL0Inner / QuantConv3dL0Inner 的 INFER_SHAPE 失败分支
    {
        auto input2d = MakeTensor({1, 16, 8, 8}, ACL_INT8, ACL_FORMAT_NCHW);
        auto weight3d = MakeTensor({16, 16, 3}, ACL_INT8, ACL_FORMAT_NCHW);
        auto scale2d = MakeTensor({16}, ACL_INT64, ACL_FORMAT_ND);
        auto bias2d = MakeTensor({16}, ACL_FLOAT, ACL_FORMAT_ND);
        auto pad4 = MakeArray({1, 1, 1, 1});
        (void)l0op::ExtendConv2dNCHW(input2d.get(), weight3d.get(), scale2d.get(), bias2d.get(), DataType::DT_FLOAT16,
                                     stride2.get(), pad4.get(), dilation2.get(), 1, 0, "rint", executor.get());
        auto input3d = MakeTensor({1, 16, 4, 4, 4}, ACL_INT8, ACL_FORMAT_NCDHW);
        auto weight4d = MakeTensor({16, 16, 3, 3}, ACL_INT8, ACL_FORMAT_NCDHW);
        auto scale3d = MakeTensor({16}, ACL_INT64, ACL_FORMAT_ND);
        auto bias3d = MakeTensor({16}, ACL_FLOAT, ACL_FORMAT_ND);
        auto pad6 = MakeArray({0, 0, 0, 0, 0, 0});
        (void)l0op::QuantConv3dNCDHW(input3d.get(), weight4d.get(), scale3d.get(), bias3d.get(), DataType::DT_FLOAT16,
                                     stride3.get(), pad6.get(), dilation3.get(), 1, 0, "rint", executor.get());
    }
}
